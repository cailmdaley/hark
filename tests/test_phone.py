import socket
import tempfile
import time
from pathlib import Path

import numpy as np

from hark.capture import SAMPLE_RATE, PhoneSource, to_pcm16


def wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def collect(src, n):
    got = []
    wait_for(lambda: (got.append(src.drain(limit=n)) or sum(g.size for g in got) >= n))
    return np.concatenate(got)


def send(path, samples):
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(str(path))
    conn.sendall(to_pcm16(samples).tobytes())
    return conn


def test_phone_source_delivers_pcm_and_survives_a_reconnect():
    # A short directory: macOS caps a Unix socket path at 104 bytes.
    path = Path(tempfile.mkdtemp(prefix="hk-", dir="/tmp")) / "phone.sock"
    src = PhoneSource(path)
    src.live = False  # no wall-clock padding, so the test sees exactly what was sent
    src.start()
    try:
        first = (np.arange(1600, dtype=np.float32) / 32768.0)
        a = send(path, first)
        assert np.array_equal(collect(src, first.size), first)
        # an odd byte split across sends still lands on whole samples
        b = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        b.connect(str(path))  # replaces the first sender
        raw = to_pcm16(-first).tobytes()
        b.sendall(raw[:1001])
        time.sleep(0.05)
        b.sendall(raw[1001:])
        assert np.array_equal(collect(src, first.size), -first)
        assert src.last_audio is not None
        a.close()
        b.close()
    finally:
        src.stop()
    assert not path.exists()


def test_pause_mutes_a_phone_before_any_recognizer(tmp_path, monkeypatch):
    from test_cli import fake_live_capture
    from hark.pause import ManualPause

    cli, Mic = fake_live_capture(monkeypatch, tmp_path)
    gates = []

    class Phone(Mic):
        def __init__(self, path):
            super().__init__()
            self.name = "phone"

    real_gate = cli.MicGate
    monkeypatch.setattr(cli, "PhoneSource", Phone)
    monkeypatch.setattr(cli, "MicGate", lambda src, **kw: gates.append(src.name) or real_gate(src, **kw))
    stops = []

    def flush(tracks, force=False):
        ManualPause(tmp_path).set(True)
        if len(stops) == 1:
            stops.append(time.monotonic())
        elif time.monotonic() - stops[1] > .3:
            stops[0].set()
        return []

    monkeypatch.setattr(cli, "flush_tracks", flush)
    class Signals:
        def __init__(self, lifecycle, stop):
            import threading
            self.signal_written = threading.Event()
            self.signal_written.set()
            stops.append(stop)
        def close(self):
            pass
    monkeypatch.setattr(cli, "SignalWatcher", Signals)
    cli.main(["--phone", "-o", str(tmp_path / "phone")])
    assert gates == ["phone"]
    assert "# paused" in (tmp_path / "phone.txt").read_text()


def spoken_times(monkeypatch, arrivals, until, sender=None, relayed=()):
    """Drain a phone whose audio spoken at second `s` arrives at `arrivals[s]` (absent: lost).
    Returns each second's error between the time hark gives it and the time it was spoken,
    the order they came out in, and the seconds of silence hark added. A new sender takes
    over at `sender`; `relayed` seconds of silence come from the relay as each one ends."""
    t0 = 1_700_000_000.0
    clock = [t0]
    monkeypatch.setattr("time.time", lambda: clock[0])
    src = PhoneSource("/unused")
    src._open = lambda: None
    src.pad_before_jump = True
    src.start()
    walls, clocks, out = [], [(0, t0)], np.zeros(0, np.float32)
    due = sorted((at, s) for s, at in arrivals.items())
    for step in range(1, until * 20 + 1):
        clock[0] = t0 + step / 20
        if sender == step / 20:
            src._new_sender()
        if step / 20 - 1 in relayed:
            src._deliver(np.zeros(SAMPLE_RATE, np.float32))
        while due and due[0][0] <= step / 20:
            _, s = due.pop(0)
            src._deliver(np.full(SAMPLE_RATE, (s + 1) / 1024, np.float32))
        out = np.concatenate((out, src.drain(limit=SAMPLE_RATE // 2)))
        if src.take_jump():
            at, origin = src.jump_clock
            clocks = [c for c in clocks if c[0] < at] + [(at, origin)]
    errors, order = {}, []
    for s in arrivals:
        at = np.flatnonzero(out == np.float32((s + 1) / 1024))
        assert at.size == SAMPLE_RATE, f"second {s} was not delivered once"
        origin = [o for b, o in clocks if b <= at[0]][-1]
        errors[s] = origin + at[0] / SAMPLE_RATE - (t0 + s)
        order.append(at[0])
    assert order == sorted(order)
    return errors, src.stats["padded"] / SAMPLE_RATE


def test_steady_phone_audio_needs_no_silence(monkeypatch):
    errors, padded = spoken_times(monkeypatch, {s: s + 1 for s in range(20)}, 20)
    assert padded == 0 and max(map(abs, errors.values())) < 0.01


def test_a_stalled_link_that_catches_up_keeps_every_word_and_its_time(monkeypatch):
    # Seconds 5 to 14 arrive together at 15 s; the link then runs on.
    arrivals = {s: s + 1 if s < 5 or s >= 14 else 15 + (s - 5) / 20 for s in range(40)}
    arrivals = {s: max(at, max((arrivals[p] for p in range(s)), default=0)) for s, at in arrivals.items()}
    errors, padded = spoken_times(monkeypatch, arrivals, 45)
    assert padded == 0 and max(map(abs, errors.values())) < 0.01


def test_audio_lost_on_a_dropped_link_is_silence_where_it_was_lost(monkeypatch):
    arrivals = {s: s + 1 for s in range(40) if not 5 <= s < 12}
    errors, padded = spoken_times(monkeypatch, arrivals, 45)
    assert 6 <= padded <= 7 and max(map(abs, errors.values())) <= 1.01


def test_audio_later_than_the_hold_still_gets_the_time_it_was_spoken(monkeypatch):
    # 40 s offline, then its audio at ten times real time.
    arrivals = {s: s + 1 if s < 5 or s >= 49 else 45 + (s - 5) / 10 for s in range(80)}
    errors, _ = spoken_times(monkeypatch, arrivals, 85)
    assert max(abs(errors[s]) for s in (*range(5), *range(5, 80))) <= 1.1


def test_repeated_stalls_never_add_up(monkeypatch):
    arrivals = {s: s + 1 if s % 10 < 6 else (s // 10 + 1) * 10 for s in range(200)}
    errors, padded = spoken_times(monkeypatch, arrivals, 205)
    assert padded == 0 and max(map(abs, errors.values())) < 0.01


def test_silence_goes_in_promptly_once_a_phone_is_gone_for_good(monkeypatch):
    _, padded = spoken_times(monkeypatch, {s: s + 1 for s in range(5)}, 30)
    assert padded >= 23


def test_a_phone_that_connects_late_starts_on_the_clock(monkeypatch):
    errors, _ = spoken_times(monkeypatch, {s: s + 1 for s in range(8, 30)}, 35)
    assert max(map(abs, errors.values())) <= 1.01


def test_a_new_sender_brings_audio_for_time_the_old_one_filled(monkeypatch):
    # The phone drops at 5 s, quiet, and the relay sends silence for it until it is back at
    # 13 s with everything from 5 s on.
    arrivals = {s: s + 1 if s < 5 or s >= 13 else 13 + (s - 5) / 20 for s in range(40)}
    arrivals = {s: max(at, max((arrivals[p] for p in range(s)), default=0)) for s, at in arrivals.items()}
    errors, _ = spoken_times(monkeypatch, arrivals, 45, sender=13, relayed=range(5, 13))
    assert max(map(abs, errors.values())) <= .6
