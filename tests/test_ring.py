"""The 24-hour audio ring: per-channel Opus segments on the wall clock, retention, the flush
handshake, failure isolation, live recording before every gate, and offline window recovery."""

import json
import os
import threading
import wave
from datetime import datetime, timedelta

import numpy as np
import pytest

from hark import ring
from hark.capture import SAMPLE_RATE, Source
from hark.pause import ManualPause, PauseMonitor
from hark.ring import AudioRing, parse_duration, parse_time, prune, segments, timelines, window

T = 1_700_000_000.0


def tone(seconds, freq=440.0, amplitude=0.3):
    n = round(seconds * SAMPLE_RATE)
    return (amplitude * np.sin(2 * np.pi * freq * np.arange(n) / SAMPLE_RATE)).astype(np.float32)


def similar(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def read_wav(path):
    with wave.open(str(path)) as wav:
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768


@pytest.fixture
def clock(monkeypatch):
    now = [T]
    monkeypatch.setattr("time.time", lambda: now[0])
    return now


def extract(root, start, end, names=None, block=777):
    """Every timeline read to its end, in odd-sized blocks that straddle segment edges."""
    out = {}
    for name, timeline in timelines(root, start, end, names).items():
        parts = []
        while timeline.position < timeline.size:
            parts.append(timeline.read(block))
        timeline.close()
        out[name] = np.concatenate(parts)
    return out


def feed_chunks(r, channel, audio, wall, step=SAMPLE_RATE // 2):
    """Feed `audio` as a source whose sample 0 is at `wall` would be drained."""
    r.index[channel] = 0
    for i in range(0, audio.size, step):
        r.feed(channel, audio[i:i + step], wall)


def test_channels_rotate_and_read_back_on_the_wall_clock_across_gaps(tmp_path, clock):
    r = AudioRing(tmp_path, segment_sec=1)
    first, second = tone(3, 440), tone(1, 660)
    feed_chunks(r, "mic", first, T)
    feed_chunks(r, "system", tone(3, 300, 0.2), T)
    feed_chunks(r, "mic", second, T + 8)  # five seconds after the first run ended: a new segment
    r.close()

    mic = segments(tmp_path / "ring" / "mic")
    assert [round(s.start - T, 3) for s in mic] == [0, 1, 2, 8]
    assert [s.samples for s in mic] == [SAMPLE_RATE] * 4
    assert mic[0].path.name == f"{round(T * 1000)}-{os.getpid()}-1.ogg"
    assert oct((tmp_path / "ring").stat().st_mode & 0o777) == "0o700"
    assert len(segments(tmp_path / "ring" / "system")) == 3

    audio = extract(tmp_path / "ring", T - 1, T + 10)
    assert set(audio) == {"mic", "system"}
    mic = audio["mic"]
    assert mic.size == 11 * SAMPLE_RATE
    assert not mic[:SAMPLE_RATE].any()  # before the ring began
    assert similar(mic[SAMPLE_RATE:4 * SAMPLE_RATE], first) > 0.99
    assert not mic[4 * SAMPLE_RATE:9 * SAMPLE_RATE].any()  # the gap stays silent
    assert similar(mic[9 * SAMPLE_RATE:10 * SAMPLE_RATE], second) > 0.99
    assert similar(audio["system"][SAMPLE_RATE:4 * SAMPLE_RATE], tone(3, 300, 0.2)) > 0.99
    assert extract(tmp_path / "ring", T + 0.5, T + 1.5, {"system"}).keys() == {"system"}


def test_an_onset_lands_on_its_sample(tmp_path, clock):
    burst = np.zeros(4 * SAMPLE_RATE, np.float32)
    burst[2 * SAMPLE_RATE:2 * SAMPLE_RATE + 1600] = tone(0.1, 300, 0.5)
    r = AudioRing(tmp_path, segment_sec=1)
    feed_chunks(r, "mic", burst, T + 0.25)
    r.close()
    audio = extract(tmp_path / "ring", T, T + 5)["mic"]
    onset = int(np.argmax(np.abs(audio) > 0.05))
    assert abs(onset - round(2.25 * SAMPLE_RATE)) <= 16  # within a millisecond


def test_a_sleep_inside_a_drain_splits_the_segment_at_the_resumed_audio(tmp_path, clock):
    class Device(Source):
        def _open(self):
            pass

    src = Device("mic")
    src.pad_before_jump = True
    src.start()
    r = AudioRing(tmp_path)
    before, after = tone(1, 440), tone(1, 660)
    for k in range(10):
        clock[0] = T + (k + 1) / 10
        src._deliver(before[k * 1600:(k + 1) * 1600])
    anchor = src.anchor
    r.feed("mic", src.drain(limit=float("inf")), anchor, src.rebases)
    for k in range(10):  # the laptop slept 100 s
        clock[0] = T + 101 + (k + 1) / 10
        src._deliver(after[k * 1600:(k + 1) * 1600])
    anchor = src.anchor
    r.feed("mic", src.drain(limit=float("inf")), anchor, src.rebases)
    r.close()

    starts = [round(s.start - T, 3) for s in segments(tmp_path / "ring" / "mic")]
    assert starts == [0, 101 - 8]  # the resumed segment opens with the drain's pre-wake padding
    audio = extract(tmp_path / "ring", T, T + 103)["mic"]
    assert similar(audio[:SAMPLE_RATE], before) > 0.99
    assert similar(audio[101 * SAMPLE_RATE:102 * SAMPLE_RATE], after) > 0.99
    assert not audio[2 * SAMPLE_RATE:100 * SAMPLE_RATE].any()  # recorded padding reads back as exact zeros


def test_retention_prunes_at_startup_and_rotation_but_never_an_open_segment_or_on_stop(tmp_path, clock):
    old = AudioRing(tmp_path, segment_sec=1)
    feed_chunks(old, "mic", tone(2), T)
    old.close()
    assert len(segments(tmp_path / "ring" / "mic")) == 2

    clock[0] = T + 3600
    restarted = AudioRing(tmp_path, segment_sec=1, retention_sec=86400)
    restarted.close()
    assert len(segments(tmp_path / "ring" / "mic")) == 2  # a restart keeps the day

    clock[0] = start = T + 86400 + 1.5  # the first old segment ended a day and a half second ago
    later = AudioRing(tmp_path, segment_sec=1)
    assert [s.start for s in segments(tmp_path / "ring" / "mic")] == [T + 1]
    feed_chunks(later, "mic", tone(1), start)
    clock[0] += 1  # the second has expired too: the rotation the next chunk causes prunes it
    later.feed("mic", tone(0.5), start)
    assert [s.start for s in segments(tmp_path / "ring" / "mic")] == [start, start + 1]
    assert later.open["mic"].path.exists()
    later.close()
    assert len(segments(tmp_path / "ring" / "mic")) == 2  # stopping deletes nothing


def test_the_size_cap_drops_the_oldest_and_keeps_the_open_segment(tmp_path, clock):
    r = AudioRing(tmp_path, segment_sec=1)
    feed_chunks(r, "mic", tone(3), T)
    feed_chunks(r, "system", tone(2, 300), T)
    every = sorted((s for c in ("mic", "system") for s in segments(tmp_path / "ring" / c)), key=lambda s: s.start)
    opened = {s.path for s in r.open.values()}
    removed = prune(tmp_path / "ring", clock[0], max_bytes=1, keep=opened)
    assert {s.path for s in removed} == {s.path for s in every} - opened
    assert all(path.exists() for path in opened)
    r.close()


def test_a_flush_request_closes_open_segments_for_a_reader(tmp_path, clock):
    r = AudioRing(tmp_path)
    feed_chunks(r, "mic", tone(1.5), T)
    path = r.open["mic"].path
    (tmp_path / "ring" / ".flush").touch()
    r.poll()
    assert not r.open and not (tmp_path / "ring" / ".flush").exists()
    assert segments(path.parent)[0].samples == round(1.5 * SAMPLE_RATE)
    feed_chunks(r, "mic", tone(0.5), T + 10)
    assert r.open["mic"].path != path
    r.close()

    ring.request_flush(tmp_path / "ring", wait=0.05)  # nobody live: the request is cleaned up
    assert not (tmp_path / "ring" / ".flush").exists()


def test_a_ring_that_cannot_write_logs_once_and_never_raises(tmp_path, clock, capsys):
    (tmp_path / "ring").write_text("not a directory")
    r = AudioRing(tmp_path)
    r.feed("mic", tone(1), T)
    r.poll()
    r.close()
    assert not r.ready
    assert capsys.readouterr().err.count("ring: stopped recording") == 1

    home = tmp_path / "home"
    (home / "ring").mkdir(parents=True)
    r = AudioRing(home)
    (home / "ring").chmod(0o500)
    try:
        for _ in range(3):
            r.feed("mic", tone(0.5), T)
        r.close()
    finally:
        (home / "ring").chmod(0o700)
    assert not r.ready
    assert capsys.readouterr().err.count("ring: stopped recording") == 1


def live_voice(tmp_path, monkeypatch, mic_audio, system_audio, unwritable=False, options=()):
    """Run `hark --voice` (system audio paused) with the mic paused by hand throughout."""
    from hark import aec, cli

    clock = [100.0]
    monkeypatch.setattr("time.time", lambda: clock[0])
    fed = {"mic": [], "system": []}
    signals = []
    blocks = len(mic_audio) // 1600

    class Signals:
        def __init__(self, lifecycle, stop):
            self.lifecycle, self.stop = lifecycle, stop
            self.signal_written = threading.Event()
            self.signal_written.set()
            signals.append(self)

        def close(self):
            pass

    class Mic(Source):
        def __init__(self, *args):
            super().__init__("mic")
            self.audio, self.index = mic_audio, 0

        def _open(self):
            pass

        def drain(self, limit):
            if self.index == blocks:
                if self.name == "mic":
                    signals[0].stop.set()
                    signals[0].lifecycle.stopping()
                return np.zeros(0, np.float32)
            block = self.audio[self.index * 1600:(self.index + 1) * 1600]
            self.index += 1
            if self.name == "mic":
                clock[0] = self.anchor + self.index / 10
            return block

    class System(Mic):
        def __init__(self):
            super().__init__()
            self.name, self.audio = "system", system_audio

    class Track:
        def __init__(self, name, *args, **kwargs):
            self.name, self.processed, self.audio = name, 0, None

        def feed(self, samples, final=False):
            fed[self.name].append(samples.copy())

    class Monitor(PauseMonitor):
        def start(self):
            self.system_manual.set(self.system_paused)
            self.poll()

    class Aec:
        def __init__(self, **kwargs):
            pass

        def feed(self, mic, system, final=False):
            return np.asarray(mic, np.float32)

    ManualPause(tmp_path).set(True)
    if unwritable:
        (tmp_path / "ring").write_text("not a directory")
    monkeypatch.setattr(cli, "HOME", tmp_path)
    monkeypatch.setattr(cli, "_default_ear", lambda: "local")
    monkeypatch.setattr(cli, "_device_capture_available", lambda: True)
    monkeypatch.setattr(cli, "_system_capture_available", lambda: True)
    monkeypatch.setattr(cli, "SignalWatcher", Signals)
    monkeypatch.setattr(cli, "MicSource", Mic)
    monkeypatch.setattr(cli, "SystemSource", System)
    monkeypatch.setattr(cli, "PauseMonitor", Monitor)
    monkeypatch.setattr(cli, "load_models", lambda *_: (None, None))
    monkeypatch.setattr(cli, "flush_tracks", lambda *_, **__: [])
    monkeypatch.setattr("hark.live_voice.VoiceTrack", Track)
    monkeypatch.setattr("hark.live_voice.load_refiner", lambda **kwargs: None)
    monkeypatch.setattr(aec, "EchoCanceller", Aec)
    out = tmp_path / "voice.txt"
    cli.main(["--voice", "--ear", "local", "--launch", "test", "-o", str(out), *options])
    return out, {name: np.concatenate(parts) for name, parts in fed.items()}


def test_voice_with_system_audio_off_records_both_raw_channels_and_transcribes_neither(tmp_path, monkeypatch):
    from hark import cli

    mic, system = tone(2, 440, 0.25), tone(2, 700, 0.2)
    out, fed = live_voice(tmp_path, monkeypatch, mic, system)

    # Routing: the paused system track and the hand-paused mic reach their tracks as silence.
    assert fed["system"].size == system.size and not fed["system"].any()
    assert fed["mic"].size == mic.size and not fed["mic"].any()
    meeting = json.loads((tmp_path / "meeting.json").read_text())
    assert meeting["system_audio"] is False and meeting["ring"] is True
    assert not [line for line in out.read_text().splitlines() if not line.startswith("#")]

    # Recording: both raw channels are in the ring on the session's clock.
    for name in ("mic", "system"):
        found = segments(tmp_path / "ring" / name)
        assert [s.start for s in found] == [100.0] and found[0].samples == 2 * SAMPLE_RATE
    wavs = tmp_path / "wavs"
    iso = lambda t: datetime.fromtimestamp(t).isoformat()  # noqa: E731
    assert cli.main(["ring", "recover", "--from", iso(99.5), "--to", iso(102.5), "--export-wav", str(wavs)]) == 0
    for name, original in (("mic", mic), ("system", system)):
        audio = read_wav(wavs / f"{name}.wav")
        assert audio.size == 3 * SAMPLE_RATE
        assert not audio[:SAMPLE_RATE // 2].any() and not audio[-SAMPLE_RATE // 2:].any()
        assert similar(audio[SAMPLE_RATE // 2:SAMPLE_RATE // 2 + original.size], original) > 0.99
    assert cli.main(["ring", "recover", "--from", iso(99.5), "--to", iso(102.5), "--channels", "system",
                     "--export-wav", str(tmp_path / "only")]) == 0
    assert [p.name for p in (tmp_path / "only").iterdir()] == ["system.wav"]
    assert cli.main(["ring", "recover", "--from", iso(50), "--to", iso(60), "--export-wav", str(wavs)]) == 1


def test_a_broken_ring_leaves_live_capture_untouched(tmp_path, monkeypatch, capsys):
    mic, system = tone(1, 440, 0.25), tone(1, 700, 0.2)
    out, fed = live_voice(tmp_path, monkeypatch, mic, system, unwritable=True)
    assert fed["mic"].size == mic.size and fed["system"].size == system.size
    assert "# ended" in out.read_text()
    assert capsys.readouterr().err.count("ring: stopped recording") == 1


def test_recovery_transcribes_on_the_original_clock_with_aec_and_shared_slots(tmp_path, clock, monkeypatch, capsys):
    from hark import aec, cli, transcript
    from hark.transcript import Utterance

    monkeypatch.setattr(cli, "HOME", tmp_path)
    r = AudioRing(tmp_path)
    speech = np.zeros(4 * SAMPLE_RATE, np.float32)
    speech[SAMPLE_RATE:2 * SAMPLE_RATE] = tone(1, 440)
    call = np.zeros(4 * SAMPLE_RATE, np.float32)
    call[3 * SAMPLE_RATE:] = tone(1, 700)
    feed_chunks(r, "mic", speech, T)
    feed_chunks(r, "system", call, T)
    r.close()
    cancelled = []

    class Aec:
        def __init__(self, system_offset, **kwargs):
            assert system_offset == 0
            self.queue = []

        def feed(self, mic=(), system=(), final=False):
            cancelled.append(len(system))
            return np.asarray(mic, np.float32)

    class Track:
        def __init__(self, name, *args, **kwargs):
            self.name, self.samples, self.onset, self.done = name, 0, None, False

        def feed(self, samples, final=False):
            loud = np.flatnonzero(np.abs(samples) > 0.05)
            if self.onset is None and loud.size:
                self.onset = (self.samples + loud[0]) / SAMPLE_RATE
            self.samples += samples.size

    def flush(tracks, force=False):
        said = []
        for track in tracks:
            if force and track.onset is not None and not track.done:
                track.done = True
                said.append(Utterance(track.name, "S1", track.onset, track.onset + 1,
                                      track.t0 + timedelta(seconds=track.onset),
                                      f"words on {track.name}"))
        return said

    monkeypatch.setattr(aec, "EchoCanceller", Aec)
    monkeypatch.setattr(transcript, "Track", Track)
    monkeypatch.setattr(transcript, "load_models", lambda *_: (None, None))
    monkeypatch.setattr(transcript, "flush_tracks", flush)
    monkeypatch.setattr(cli, "_default_ear", lambda: "local")
    out = tmp_path / "call.txt"
    iso = lambda t: datetime.fromtimestamp(t).isoformat()  # noqa: E731
    assert cli.main(["ring", "recover", "--from", iso(T), "--to", iso(T + 4), "-o", str(out)]) == 0

    assert sum(cancelled) == 4 * SAMPLE_RATE
    lines = [line for line in out.read_text().splitlines() if not line.startswith("#")]
    at = lambda s: f"{datetime.fromtimestamp(T + s):%H:%M:%S}"  # noqa: E731
    assert lines == [f"{at(1)}-{at(2)} S1   words on mic", f"{at(3)}-{at(4)} S2   words on system"]
    rows = [json.loads(line) for line in out.with_suffix(".jsonl").read_text().splitlines()]
    assert datetime.fromisoformat(rows[0]["wall"]).timestamp() == pytest.approx(T + 1, abs=0.01)
    assert "words on mic" in capsys.readouterr().out
    assert not (tmp_path / "current.txt").exists() and not (tmp_path / "meeting.json").exists()


def test_durations_and_times_parse_as_written():
    assert parse_duration("90m") == 5400
    assert parse_duration("2h") == 7200
    assert parse_duration("45s") == 45
    assert parse_duration("1h30m") == 5400
    assert parse_duration("1h30m15s") == 5415
    for bad in ("", "abc", "m", "1x"):
        with pytest.raises(ValueError):
            parse_duration(bad)

    now = datetime(2026, 12, 1, 10, 30)
    assert parse_time("08:58", now) == datetime(2026, 12, 1, 8, 58)
    assert parse_time("08:58:30", now) == datetime(2026, 12, 1, 8, 58, 30)
    assert parse_time("23:30", now) == datetime(2026, 11, 30, 23, 30)  # still to come today: yesterday's
    assert parse_time("2026-11-30T22:00", now) == datetime(2026, 11, 30, 22, 0)
    assert parse_time("2026-11-30 22:00:05", now) == datetime(2026, 11, 30, 22, 0, 5)
    with pytest.raises(ValueError):
        parse_time("tomorrow", now)

    assert window(now, since="90m") == (now.timestamp() - 5400, now.timestamp())
    assert window(now, start="08:58", end="10:16") == (datetime(2026, 12, 1, 8, 58).timestamp(),
                                                       datetime(2026, 12, 1, 10, 16).timestamp())
    assert window(now, start="08:58")[1] == now.timestamp()
    after_midnight = datetime(2026, 12, 1, 0, 10)
    first, last = window(after_midnight, start="23:30", end="00:05")
    assert (first, last) == (datetime(2026, 11, 30, 23, 30).timestamp(), datetime(2026, 12, 1, 0, 5).timestamp())
    for bad in (dict(), dict(start="10:00", end="09:00"), dict(since="5m", start="10:00")):
        with pytest.raises(ValueError):
            window(now, **bad)


def test_status_reports_each_channel(tmp_path, clock, capsys, monkeypatch):
    from hark import cli

    monkeypatch.setattr(cli, "HOME", tmp_path)
    assert cli.main(["ring", "status"]) == 0
    assert "is empty" in capsys.readouterr().out
    r = AudioRing(tmp_path, segment_sec=1)
    feed_chunks(r, "mic", tone(2.5), T)
    feed_chunks(r, "system", tone(1, 300), T + 1)
    r.close()
    assert cli.main(["ring", "status", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert set(report["channels"]) == {"mic", "system"}
    mic = report["channels"]["mic"]
    assert mic["segments"] == 3 and mic["seconds"] == 2.5 and mic["bytes"] > 0
    assert datetime.fromisoformat(mic["from"]).timestamp() == T
    assert datetime.fromisoformat(mic["to"]).timestamp() == pytest.approx(T + 2.5, abs=1)
    assert report["seconds"] == 3.5
    assert report["bytes"] == mic["bytes"] + report["channels"]["system"]["bytes"]
    assert cli.main(["ring", "status"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("mic ") and "total" in text


def reference(root, start, end):
    """Each channel decoded whole and laid on the window: what streaming must reproduce exactly."""
    import soundfile as sf

    from hark.capture import on_pcm16_grid

    out = {}
    for name, timeline in timelines(root, start, end).items():
        audio = np.zeros(timeline.size, np.float32)
        for at, path, _ in timeline.pending:
            data = sf.read(str(path), dtype="float32")[0]
            skip = max(0, -at)
            piece = data[skip:skip + timeline.size - max(at, 0)]
            audio[max(at, 0):max(at, 0) + piece.size] = piece
        out[name] = on_pcm16_grid(audio)
    return out


def test_streamed_reads_match_the_whole_window_with_bounded_reads(tmp_path, clock, monkeypatch):
    import soundfile as sf

    r = AudioRing(tmp_path, segment_sec=1)
    feed_chunks(r, "mic", tone(3.3, 440), T + 0.37)
    feed_chunks(r, "mic", tone(1.2, 660), T + 6.01)
    feed_chunks(r, "system", tone(2.5, 300), T + 1)
    r.close()
    start, end = T, T + 8.5
    expected = reference(tmp_path / "ring", start, end)
    reads, real_read = [], sf.SoundFile.read

    def bounded(self, frames=-1, *args, **kwargs):
        reads.append(frames)
        return real_read(self, frames, *args, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", bounded)
    for block in (1, 777, 16000, 3 * 16000):
        reads.clear()
        got = extract(tmp_path / "ring", start, end, block=block)
        assert got.keys() == expected.keys()
        for name in got:
            assert got[name].size == round((end - start) * SAMPLE_RATE)
            assert np.array_equal(got[name], expected[name])
        assert 0 < max(reads) <= max(block, ring.BLOCK)  # never a whole segment or window


def test_export_streams_exact_private_wavs(tmp_path, clock, monkeypatch):
    from hark import cli

    monkeypatch.setattr(cli, "HOME", tmp_path)
    r = AudioRing(tmp_path, segment_sec=1)
    feed_chunks(r, "mic", tone(2.5), T + 0.5)
    feed_chunks(r, "system", tone(1, 300), T + 3)
    r.close()
    expected = reference(tmp_path / "ring", T, T + 5)
    out = tmp_path / "export"
    iso = lambda t: datetime.fromtimestamp(t).isoformat()  # noqa: E731
    assert cli.main(["ring", "recover", "--from", iso(T), "--to", iso(T + 5), "--export-wav", str(out)]) == 0
    assert oct(out.stat().st_mode & 0o777) == "0o700"
    for name in ("mic", "system"):
        path = out / f"{name}.wav"
        assert oct(path.stat().st_mode & 0o777) == "0o600"
        assert np.array_equal(read_wav(path), expected[name])


def test_recovery_streams_through_real_aec_in_bounded_blocks(tmp_path, clock, monkeypatch):
    pytest.importorskip("livekit.rtc")
    from hark import cli, transcript
    from hark.aec import LOOKAHEAD

    monkeypatch.setattr(cli, "HOME", tmp_path)
    r = AudioRing(tmp_path, segment_sec=1)
    feed_chunks(r, "mic", tone(4, 440, 0.2), T)
    feed_chunks(r, "system", tone(4, 300, 0.2), T)
    r.close()
    fed = {}

    class Track:
        def __init__(self, name, *args, **kwargs):
            self.name = name
            fed[name] = []

        def feed(self, samples, final=False):
            fed[self.name].append((samples.size, final))

    monkeypatch.setattr(transcript, "Track", Track)
    monkeypatch.setattr(transcript, "load_models", lambda *_: (None, None))
    monkeypatch.setattr(transcript, "flush_tracks", lambda *_, **__: [])
    monkeypatch.setattr(cli, "_default_ear", lambda: "local")
    iso = lambda t: datetime.fromtimestamp(t).isoformat()  # noqa: E731
    assert cli.main(["ring", "recover", "--from", iso(T), "--to", iso(T + 4), "-o", str(tmp_path / "x.txt")]) == 0
    for name in ("mic", "system"):
        assert sum(size for size, _ in fed[name]) == 4 * SAMPLE_RATE  # the whole timeline, AEC included
        assert max(size for size, final in fed[name] if not final) <= ring.BLOCK
    assert max(size for size, final in fed["mic"] if final) <= LOOKAHEAD + ring.BLOCK


def test_recovered_system_speakers_are_never_named_me(tmp_path, clock, monkeypatch):
    from hark import cli, transcript, voice

    monkeypatch.setattr(cli, "HOME", tmp_path)
    (tmp_path / "voices").mkdir()
    np.save(tmp_path / "voices" / "me.npy", np.ones(4, np.float32))
    r = AudioRing(tmp_path)
    feed_chunks(r, "system", tone(1), T)
    r.close()
    seen = []

    class Matcher:
        def __init__(self, voices, sink, name_tracks=None):
            seen.append(name_tracks)

    class Track:
        def __init__(self, name, *args, **kwargs):
            self.name = name

        def feed(self, samples, final=False):
            pass

    monkeypatch.setattr(voice, "VoiceMatcher", Matcher)
    monkeypatch.setattr(transcript, "Track", Track)
    monkeypatch.setattr(transcript, "load_models", lambda *_: (None, None))
    monkeypatch.setattr(transcript, "flush_tracks", lambda *_, **__: [])
    monkeypatch.setattr(cli, "_default_ear", lambda: "local")
    iso = lambda t: datetime.fromtimestamp(t).isoformat()  # noqa: E731
    assert cli.main(["ring", "recover", "--from", iso(T), "--to", iso(T + 1), "--channels", "system",
                     "-o", str(tmp_path / "x.txt")]) == 0
    assert seen == [{"me": {"mic"}}]


@pytest.mark.parametrize("name,value,attribute,expected", [
    ("HARK_RING_SEGMENT_SEC", "abc", "segment_sec", ring.SEGMENT_SEC),
    ("HARK_RING_SEGMENT_SEC", "0", "segment_sec", ring.SEGMENT_SEC),
    ("HARK_RING_SEGMENT_SEC", "0.2", "segment_sec", 1),
    ("HARK_RING_RETENTION_SEC", "-5", "retention_sec", ring.RETENTION_SEC),
    ("HARK_RING_RETENTION_SEC", "inf", "retention_sec", ring.RETENTION_SEC),
    ("HARK_RING_MAX_BYTES", "lots", "max_bytes", ring.MAX_BYTES),
    ("HARK_RING_MAX_BYTES", "1000", "max_bytes", 1000),
])
def test_bad_settings_warn_and_fall_back(tmp_path, clock, monkeypatch, capsys, name, value, attribute, expected):
    monkeypatch.setenv(name, value)
    r = AudioRing(tmp_path)
    assert r.ready and getattr(r, attribute) == expected
    warned = capsys.readouterr().err.count(f"ring: ignoring {name}")
    assert warned == (0 if value in {"0.2", "1000"} else 1)
    r.close()


def test_an_explicit_zero_is_not_silently_the_default(tmp_path, clock, capsys):
    r = AudioRing(tmp_path, segment_sec=0, retention_sec=0)
    assert r.segment_sec == ring.SEGMENT_SEC and r.retention_sec == ring.RETENTION_SEC
    assert capsys.readouterr().err.count("ring: ignoring") == 2


def test_ring_directories_and_segments_are_private(tmp_path, clock):
    (tmp_path / "ring" / "mic").mkdir(parents=True, mode=0o755)
    (tmp_path / "ring").chmod(0o755)
    (tmp_path / "ring" / "mic").chmod(0o755)
    os.umask(old := os.umask(0o022))
    r = AudioRing(tmp_path)
    feed_chunks(r, "mic", tone(1), T)
    r.close()
    assert oct((tmp_path / "ring").stat().st_mode & 0o777) == "0o700"
    assert oct((tmp_path / "ring" / "mic").stat().st_mode & 0o777) == "0o700"
    (segment,) = segments(tmp_path / "ring" / "mic")
    assert oct(segment.path.stat().st_mode & 0o777) == "0o600"


@pytest.mark.parametrize("off", [["--no-ring"], "env"])
def test_the_ring_can_be_turned_off(tmp_path, monkeypatch, off):
    if off == "env":
        monkeypatch.setenv("HARK_RING", "0")
    out, fed = live_voice(tmp_path, monkeypatch, tone(1), tone(1, 700), options=off if off != "env" else ())
    assert fed["mic"].size == SAMPLE_RATE
    assert not (tmp_path / "ring").exists()
    assert json.loads((tmp_path / "meeting.json").read_text())["ring"] is False


def test_a_failed_drain_writes_no_empty_segment(tmp_path, clock):
    class Device(Source):
        def _open(self):
            pass

    src = Device("mic")
    src.start()
    src.rebases = [(800, src.anchor + 50)]  # left over from an earlier drain
    src.error = RuntimeError("tap died")
    with pytest.raises(RuntimeError):
        src.drain()
    assert src.rebases == []
    r = AudioRing(tmp_path)
    r.feed("mic", np.zeros(0, np.float32), T, [(800, T + 50)])  # a stale rebase past an empty chunk
    r.close()
    assert not (tmp_path / "ring" / "mic").exists()


def test_durations_need_units_after_the_first_and_offsets_are_kept():
    with pytest.raises(ValueError):
        parse_duration("1h30")
    assert parse_duration("90") == 90
    now = datetime(2026, 12, 1, 10, 30)
    # 01:30 happened twice in New York on 2026-11-01; the offset says which.
    first = parse_time("2026-11-01T01:30-04:00", now).timestamp()
    second = parse_time("2026-11-01T01:30-05:00", now).timestamp()
    assert second - first == 3600
    assert first == datetime.fromisoformat("2026-11-01T05:30+00:00").timestamp()
    assert window(now, start="2026-11-01T01:30-04:00", end="2026-11-01T01:30-05:00") == (first, second)


def test_unknown_or_empty_channels_are_refused(tmp_path, clock, monkeypatch, capsys):
    from hark import cli

    monkeypatch.setattr(cli, "HOME", tmp_path)
    r = AudioRing(tmp_path)
    feed_chunks(r, "mic", tone(1), T)
    r.close()
    iso = lambda t: datetime.fromtimestamp(t).isoformat()  # noqa: E731
    for channels, message in (("mic,sytem", "no channel sytem in the ring (it has: mic)"),
                              ("mic,", "--channels has an empty name")):
        with pytest.raises(SystemExit) as error:
            cli.main(["ring", "recover", "--from", iso(T), "--to", iso(T + 1), "--channels", channels,
                      "--export-wav", str(tmp_path / "x")])
        assert error.value.code == 2 and message in capsys.readouterr().err


def test_a_second_recovery_gets_its_own_transcript(tmp_path, clock, monkeypatch):
    from hark import cli, transcript
    from hark.transcript import Utterance

    monkeypatch.setattr(cli, "HOME", tmp_path)
    r = AudioRing(tmp_path)
    feed_chunks(r, "mic", tone(1), T)
    r.close()

    class Track:
        def __init__(self, name, *args, **kwargs):
            self.name = name

        def feed(self, samples, final=False):
            pass

    def flush(tracks, force=False):
        return [Utterance(t.name, "S1", 0, 1, t.t0, "hello") for t in tracks] if force else []

    monkeypatch.setattr(transcript, "Track", Track)
    monkeypatch.setattr(transcript, "load_models", lambda *_: (None, None))
    monkeypatch.setattr(transcript, "flush_tracks", flush)
    monkeypatch.setattr(cli, "_default_ear", lambda: "local")
    iso = lambda t: datetime.fromtimestamp(t).isoformat()  # noqa: E731
    for _ in range(2):
        assert cli.main(["ring", "recover", "--from", iso(T), "--to", iso(T + 1)]) == 0
    stem = cli._session_path(datetime.fromtimestamp(T), "recovered")
    second = stem.with_name(f"{stem.stem}_2.txt")
    for path in (stem, second):
        assert [line for line in path.read_text().splitlines() if not line.startswith("#")][0].endswith("hello")
        assert path.read_text().count("hello") == 1
