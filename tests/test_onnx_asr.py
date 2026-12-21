"""Linux ONNX streaming ASR, local Parakeet refiner fallback, and PulseAudio mic tests."""

from types import SimpleNamespace
import numpy as np
import pytest

from hark import cli
from hark.capture import PulseMicSource, SAMPLE_RATE
from hark.live_voice import VoiceTrack
from hark.masking import MaskPolicy
from hark.onnx_asr import OnnxAsr, OnnxDiarizer, OnnxStreamingSession, ParakeetRefiner, _normalize_language
from hark.transcript import Sink, Track, flush_tracks, numbered
from hark.voice import VoiceMatcher


class FakeOnlineStream:
    def __init__(self):
        self.options = {}
        self.samples = []
        self.finished = False

    def set_option(self, key, value):
        self.options[key] = value

    def accept_waveform(self, sr, samples):
        assert sr == SAMPLE_RATE
        self.samples.append(np.array(samples, dtype=np.float32))

    def input_finished(self):
        self.finished = True


class FakeOnlineRecognizer:
    def __init__(self, script):
        self.script = list(script)
        self.stream = None
        self.tokens = []
        self.timestamps = []
        self.ready = 0

    def create_stream(self):
        self.stream = FakeOnlineStream()
        return self.stream

    def is_ready(self, stream):
        return self.ready > 0

    def decode_stream(self, stream):
        self.ready -= 1
        if self.script:
            toks, times = self.script.pop(0)
            self.tokens.extend(toks)
            self.timestamps.extend(times)

    def get_result_all(self, stream):
        return SimpleNamespace(tokens=list(self.tokens), timestamps=list(self.timestamps), start_time=0.0)


def test_onnx_streaming_session_emits_incremental_tokens_and_tracks_mel_offset():
    rec = FakeOnlineRecognizer([
        ([" Hel", "lo"], [0.2, 0.36]),
        ([" world"], [0.8]),
    ])
    asr = OnnxAsr(rec)
    session = asr.create_speaker_streaming_session(None, language="en-US")
    assert rec.stream.options == {"language": "en"}

    rec.ready = 1
    deltas = session.feed(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))
    assert session._mel_offset == 50
    assert len(deltas) == 1
    assert deltas[0].speaker == "speaker_0"
    assert [(t.text, round(t.start, 2), round(t.end, 2)) for t in deltas[0].tokens] == [
        (" Hel", 0.2, 0.36),
        ("lo", 0.36, 0.44),
    ]

    rec.ready = 1
    deltas = session.feed(np.zeros(SAMPLE_RATE // 2, dtype=np.float32), final=True)
    assert rec.stream.finished
    assert session._mel_offset == 100
    assert [(t.text, round(t.start, 2), round(t.end, 2)) for t in deltas[0].tokens] == [
        (" world", 0.8, 0.88),
    ]


def test_voice_track_works_with_onnx_asr_and_parakeet_refiner():
    rec = FakeOnlineRecognizer([([" hel", "lo"], [0.3, 0.4])])
    asr = OnnxAsr(rec)
    calls = []

    class FakeOfflineStream:
        def __init__(self):
            self.result = SimpleNamespace(text="  Hello there.  ")

        def accept_waveform(self, sr, samples):
            calls.append((sr, len(samples)))

    class FakeOfflineRecognizer:
        def create_stream(self):
            return FakeOfflineStream()

        def decode_stream(self, stream):
            pass

    refiner = ParakeetRefiner(FakeOfflineRecognizer())
    track = VoiceTrack("mic", asr, None, speaker_label=lambda s: "S1", gap=1.0, refiner=refiner)
    rec.ready = 1
    track.feed(np.full(int(0.5 * SAMPLE_RATE), 0.02, dtype=np.float32))
    track.feed(np.zeros(int(3.0 * SAMPLE_RATE), dtype=np.float32))
    out = track.flush(force=True)
    assert len(out) == 1
    assert out[0].text == "Hello there."
    assert calls and calls[0][0] == SAMPLE_RATE


def test_pulse_mic_source_builds_parec_command_without_stall_timeout():
    src = PulseMicSource()
    assert src.name == "mic"
    assert src.stall_sec is None
    assert src.command[:5] == ["parec", "--raw", "--format=s16le", f"--rate={SAMPLE_RATE}", "--channels=1"]
    assert PulseMicSource("rex_microphone").command[-1] == "--device=rex_microphone"


def test_normalize_language():
    assert _normalize_language(None) is None
    assert _normalize_language("auto") is None
    assert _normalize_language("en-US") == "en"
    assert _normalize_language("fr_FR") == "fr"


def test_load_refiner_falls_back_to_local_onnx_when_no_operator_module(tmp_path, monkeypatch):
    from hark import live_voice, onnx_asr

    monkeypatch.delenv("HARK_VOICE_EAR", raising=False)
    monkeypatch.setattr(live_voice.Path, "expanduser", lambda self: tmp_path / "missing_voice_ear.py")
    monkeypatch.setattr(onnx_asr, "load_local_refiner", lambda language=None: (lambda pcm: "local-parakeet"))
    refiner = live_voice.load_refiner(language="en-US")
    assert refiner(np.zeros(1600, dtype=np.float32)) == "local-parakeet"


def test_device_capture_available_uses_pulse_on_linux(monkeypatch):
    monkeypatch.setattr(cli.sys, "platform", "linux")
    monkeypatch.setattr(cli, "_pulse_available", lambda: True)
    assert cli._device_capture_available() is True
    monkeypatch.setattr(cli, "_pulse_available", lambda: False)
    assert cli._device_capture_available() is False


def test_long_delivery_quiet_caps_run_wait_and_trims_trailing_silence():
    rec = FakeOnlineRecognizer([([" hel", "lo"], [0.3, 0.4])])
    asr = OnnxAsr(rec)
    seen = []
    track = VoiceTrack("mic", asr, None, speaker_label=lambda _: "me", gap=15.0,
                       refiner=lambda samples: seen.append(len(samples)) or "Hello.")
    rec.ready = 1
    track.feed(np.full(int(0.5 * SAMPLE_RATE), 0.02, dtype=np.float32))
    track.feed(np.zeros(int(10.5 * SAMPLE_RATE), dtype=np.float32))
    out = track.flush()
    assert len(out) == 1 and out[0].text == "Hello."
    # Trailing silence is trimmed rather than passing 10+ s of silence to the refiner.
    assert seen and seen[0] < int(2.0 * SAMPLE_RATE)


def _sign_embedder(samples):
    mean = float(np.mean(samples))
    if mean > 0.05:
        return np.array([1.0, 0.0], dtype=np.float32)
    if mean < -0.05:
        return np.array([0.0, 1.0], dtype=np.float32)
    return np.array([0.70710677, 0.70710677], dtype=np.float32)


def test_onnx_diarizer_separates_two_speakers_without_first_word_bleed():
    # Speaker A speaks [0.0, 2.0], 0.6 s pause, Speaker B speaks [2.6, 4.6].
    rec = FakeOnlineRecognizer([
        ([" Hi", " from", " A"], [0.1, 0.5, 0.9]),
        ([" still", " A"], [1.2, 1.7]),
        ([], []),  # silent decode during the 0.6 s pause
        ([" Now", " B", " starts"], [2.6, 3.0, 3.4]),
        ([" and", " finishes"], [3.8, 4.3]),
    ])
    diar = OnnxDiarizer(embedder=_sign_embedder)
    session = OnnxAsr(rec).create_speaker_streaming_session(diar)

    emitted = []
    # 0.0..1.0 s: Speaker A first chunk buffered (< burst_target 1.5 s)
    rec.ready = 1
    assert session.feed(np.full(SAMPLE_RATE, 0.2, dtype=np.float32)) == []
    # 1.0..2.0 s: Speaker A reaches burst_target -> classified and emitted as speaker_0
    rec.ready = 1
    emitted.extend(session.feed(np.full(SAMPLE_RATE, 0.2, dtype=np.float32)))
    assert [(d.speaker, "".join(t.text for t in d.tokens)) for d in emitted] == [
        ("speaker_0", " Hi from A still A"),
    ]
    # 2.0..2.6 s: 0.6 s pause (silent decode)
    rec.ready = 1
    assert session.feed(np.zeros(int(0.6 * SAMPLE_RATE), dtype=np.float32)) == []
    # 2.6..3.6 s: Speaker B first chunk buffered (no bleed onto speaker_0!)
    rec.ready = 1
    assert session.feed(np.full(SAMPLE_RATE, -0.2, dtype=np.float32)) == []
    # 3.6..4.6 s: Speaker B reaches burst_target -> emitted as speaker_1 from its very first word
    rec.ready = 1
    emitted.extend(session.feed(np.full(SAMPLE_RATE, -0.2, dtype=np.float32)))
    assert [(d.speaker, "".join(t.text for t in d.tokens)) for d in emitted] == [
        ("speaker_0", " Hi from A still A"),
        ("speaker_1", " Now B starts and finishes"),
    ]


def test_onnx_diarizer_flushes_short_utterance_on_silence():
    # 1.0 s turn (" Yeah, right.") is >= minimum_duration (0.8 s) but < burst_target (1.5 s).
    rec = FakeOnlineRecognizer([
        ([" Yeah,", " right."], [0.1, 1.02]),
    ])
    diar = OnnxDiarizer(embedder=_sign_embedder)
    session = OnnxAsr(rec).create_speaker_streaming_session(diar)

    rec.ready = 1
    assert session.feed(np.full(int(1.2 * SAMPLE_RATE), 0.2, dtype=np.float32)) == []
    # A silent decode >= gap_split (0.4 s) past burst_end (1.10 s) flushes the short turn.
    rec.ready = 1
    deltas = session.feed(np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32))
    assert [(d.speaker, "".join(t.text for t in d.tokens)) for d in deltas] == [
        ("speaker_0", " Yeah, right."),
    ]

    # Without any decode event during silence, sustained quiet also flushes cleanly.
    rec2 = FakeOnlineRecognizer([([" Okay."], [0.1])])
    session2 = OnnxAsr(rec2).create_speaker_streaming_session(OnnxDiarizer(embedder=_sign_embedder))
    rec2.ready = 1
    assert session2.feed(np.full(int(0.3 * SAMPLE_RATE), 0.2, dtype=np.float32)) == []
    deltas2 = session2.feed(np.zeros(int(1.5 * SAMPLE_RATE), dtype=np.float32))
    assert [(d.speaker, "".join(t.text for t in d.tokens)) for d in deltas2] == [
        ("speaker_0", " Okay."),
    ]


def test_onnx_diarizer_does_not_flush_short_burst_on_active_decode_lag():
    # Active decode emits tokens with right-context lag >= gap_split (0.4 s) while speech continues.
    # It must stay buffered until the next chunk arrives rather than flushing a < minimum_duration clip.
    rec = FakeOnlineRecognizer([
        ([" first", " part"], [0.0, 0.4]),   # 0.48 s burst, stream_time=1.0 -> lag=0.52 >= 0.4
        ([" second", " part"], [0.8, 1.5]),  # gap 0.8-0.48=0.32 < 0.4 -> joins burst (1.58 s >= 1.5)
    ])
    session = OnnxAsr(rec).create_speaker_streaming_session(OnnxDiarizer(embedder=_sign_embedder))

    rec.ready = 1
    assert session.feed(np.full(SAMPLE_RATE, -0.2, dtype=np.float32)) == []
    rec.ready = 1
    deltas = session.feed(np.full(SAMPLE_RATE, -0.2, dtype=np.float32))
    assert [(d.speaker, "".join(t.text for t in d.tokens)) for d in deltas] == [
        ("speaker_0", " first part second part"),
    ]


def test_onnx_diarizer_zero_pause_handoff_separates_within_recheck_interval():
    # Continuous speech with zero pause: Speaker A [0.0, 2.0], Speaker B [2.0, 6.0].
    rec = FakeOnlineRecognizer([
        ([" one", " two", " three", " four"], [0.0, 0.5, 1.0, 1.6]),
        ([" five", " six", " seven"], [2.1, 2.7, 3.4]),
        ([" eight", " nine", " ten"], [3.8, 4.4, 5.0]),
    ])
    diar = OnnxDiarizer(embedder=_sign_embedder, burst_target=1.5, recheck_interval=2.0)
    session = OnnxAsr(rec).create_speaker_streaming_session(diar)

    all_deltas = []
    rec.ready = 1
    all_deltas.extend(session.feed(np.full(2 * SAMPLE_RATE, 0.2, dtype=np.float32)))
    rec.ready = 1
    all_deltas.extend(session.feed(np.full(2 * SAMPLE_RATE, -0.2, dtype=np.float32)))
    rec.ready = 1
    all_deltas.extend(session.feed(np.full(2 * SAMPLE_RATE, -0.2, dtype=np.float32)))

    by_speaker = {}
    for delta in all_deltas:
        by_speaker.setdefault(delta.speaker, []).extend(t.text for t in delta.tokens)
    assert "speaker_0" in by_speaker and "speaker_1" in by_speaker
    assert "".join(by_speaker["speaker_0"]).startswith(" one two three four")
    assert " eight" in by_speaker["speaker_1"]
    assert " ten" in by_speaker["speaker_1"]


def test_voice_track_with_onnx_diarizer_and_voice_matcher_labels_me_and_other(tmp_path):
    # Speaker A ("me", +0.2) speaks 6 s, 6 s silence, Speaker B (other, -0.2) speaks 6 s, 6 s silence.
    # Under VoiceTrack's idle gate (3 s tail + 0.3 s preroll), Speaker A sits at model [0.0, 6.0]
    # and Speaker B sits at model [9.3, 15.3] (mapped to mic [12.0, 18.0]).
    me_vec = np.array([1.0, 0.0], dtype=np.float32)
    voices = {"me": me_vec}
    diar = OnnxDiarizer(embedder=_sign_embedder, voices=voices)

    class TimedRecognizer:
        def __init__(self, schedule):
            self.schedule = list(schedule)  # (emit_at_sec, text, start_sec)
            self.tokens = []
            self.timestamps = []
            self.samples = 0
            self.next_chunk = 0.56

        def create_stream(self):
            rec = self

            class Stream:
                def accept_waveform(self, sr, samples):
                    rec.samples += len(samples)

                def input_finished(self):
                    pass

            return Stream()

        def is_ready(self, stream):
            return self.samples / SAMPLE_RATE >= self.next_chunk

        def decode_stream(self, stream):
            now = self.samples / SAMPLE_RATE
            while self.next_chunk <= now:
                self.next_chunk += 0.56
            while self.schedule and self.schedule[0][0] <= now:
                _, text, start = self.schedule.pop(0)
                self.tokens.append(text)
                self.timestamps.append(start)

        def get_result_all(self, stream):
            return SimpleNamespace(tokens=list(self.tokens), timestamps=list(self.timestamps), start_time=0.0)

    cail_words = [" hello", " this", " is", " cail", " speaking", " right", " now", " into",
                  " the", " mic", " for", " a", " full", " six", " second", " turn", " today", " please"]
    micha_words = [" and", " this", " is", " micha", " replying", " back", " in", " the",
                   " same", " room", " for", " a", " full", " six", " second", " turn", " right", " here"]
    rec = TimedRecognizer(
        [(0.4 + 0.3 * i + 0.2, w, 0.4 + 0.3 * i) for i, w in enumerate(cail_words)]
        + [(9.6 + 0.3 * i + 0.2, w, 9.6 + 0.3 * i) for i, w in enumerate(micha_words)]
    )
    asr = OnnxAsr(rec)

    def refiner(samples):
        if float(np.mean(samples)) > 0:
            return "Hello this is Cail speaking right now into the mic for a full six second turn today please."
        return "And this is Micha replying back in the same room for a full six second turn right here."

    track = VoiceTrack("mic", asr, diar, speaker_label=numbered, gap=4.0, refiner=refiner)
    sink = Sink(tmp_path / "session.txt", "test")
    matcher = VoiceMatcher(voices, sink, embedder=diar.embedder)

    # Cail speaks 6 s, then 6 s silence so the run closes.
    track.feed(np.full(6 * SAMPLE_RATE, 0.2, dtype=np.float32))
    track.feed(np.zeros(6 * SAMPLE_RATE, dtype=np.float32))
    out1 = flush_tracks([track])
    assert len(out1) == 1
    cli._emit(out1[0], sink, matcher, {"mic": track}, set())

    # Micha speaks 6 s, then 6 s silence so the second run closes.
    track.feed(np.full(6 * SAMPLE_RATE, -0.2, dtype=np.float32))
    track.feed(np.zeros(6 * SAMPLE_RATE, dtype=np.float32))
    out2 = flush_tracks([track])
    assert len(out2) == 1
    cli._emit(out2[0], sink, matcher, {"mic": track}, set())
    sink.close("ended")

    assert sink.names == {"S1": "me"}
    assert out1[0].speaker == "S1" and out1[0].name == "me"
    assert out2[0].speaker == "S2" and out2[0].name is None


def test_track_with_mask_and_onnx_diarizer_does_not_import_mlx(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "mlx" or name.startswith("mlx.") or name == "hark.session":
            raise AssertionError(f"unexpected MLX import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    rec = FakeOnlineRecognizer([])
    diar = OnnxDiarizer(embedder=_sign_embedder)
    track = Track("mic", OnnxAsr(rec), diar, speaker_label=numbered, mask=MaskPolicy.parse("exclusive"))
    assert isinstance(track.session, OnnxStreamingSession)


def test_cli_wires_onnx_diarizer_voices_and_reuses_embedder(monkeypatch, tmp_path):
    import wave

    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    me_vec = np.array([1.0, 0.0], dtype=np.float32)
    np.save(voices_dir / "me.npy", me_vec)

    audio = tmp_path / "in.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "none"))
        wav.writeframes(b"\0\0" * SAMPLE_RATE)

    rec = FakeOnlineRecognizer([])
    diar = OnnxDiarizer(embedder=_sign_embedder)
    seen_matchers = []

    class RecordingMatcher:
        def __init__(self, voices, sink, embedder=None, name_tracks=None):
            seen_matchers.append((voices, embedder, name_tracks))

        def finished(self, track, u):
            pass

    monkeypatch.setattr(cli, "HOME", tmp_path)
    monkeypatch.setattr(cli, "_default_ear", lambda: "local")
    monkeypatch.setattr(cli, "load_models", lambda _latency: (OnnxAsr(rec), diar))
    from hark import voice
    monkeypatch.setattr(voice, "VoiceMatcher", RecordingMatcher)

    cli.main(["--ear", "local", "--file", str(audio), "-o", str(tmp_path / "out.txt")])
    assert "me" in diar.voices
    assert np.allclose(diar.voices["me"], me_vec)
    assert len(seen_matchers) == 1
    assert seen_matchers[0][1] is diar.embedder
