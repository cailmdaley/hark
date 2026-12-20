"""PulseMicSource suspend-on-mute behavior and live-loop integration."""

import io
import os
import subprocess
import threading
import time

import numpy as np
import pytest

from hark import capture, cli
from hark.capture import SAMPLE_RATE, PulseMicSource
from hark.health import QUIET_SEC, QuietWatch
from hark.pause import ManualPause, PauseMonitor

_REAL_SLEEP = time.sleep


class FakeParec:
    """Subprocess stand-in backed by a real OS pipe so select/read/EOF run natively."""

    def __init__(self, *, ignore_terminate=False):
        self.r_fd, self.w_fd = os.pipe()
        self.stdout = os.fdopen(self.r_fd, "rb", buffering=0)
        self.stderr = io.BytesIO()
        self.code = None
        self.ignore_terminate = ignore_terminate
        self.terminated = threading.Event()
        self.killed = threading.Event()
        self._w_closed = False
        self._lock = threading.Lock()

    def push(self, samples: np.ndarray):
        pcm = np.clip(np.rint(samples * 32768.0), -32768, 32767).astype("<i2").tobytes()
        with self._lock:
            if not self._w_closed:
                os.write(self.w_fd, pcm)

    def close_write(self):
        with self._lock:
            if not self._w_closed:
                self._w_closed = True
                os.close(self.w_fd)

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated.set()
        if not self.ignore_terminate:
            if self.code is None:
                self.code = -15
            self.close_write()

    def kill(self):
        self.killed.set()
        if self.code is None:
            self.code = -9
        self.close_write()

    def wait(self, timeout=None):
        if self.code is None:
            raise subprocess.TimeoutExpired("parec", timeout)
        return self.code


def _wait_until(predicate, timeout=3.0, step=0.005):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        _REAL_SLEEP(step)
    return predicate()


def _install_fake_popen(monkeypatch):
    procs = []
    real_popen = subprocess.Popen

    def spawn(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args", ())
        if cmd and cmd[0] == "parec":
            proc = FakeParec()
            procs.append(proc)
            return proc
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(capture.subprocess, "Popen", spawn)
    return procs


def test_pause_terminates_parec_without_stopping_source_or_logging_error(monkeypatch):
    procs = _install_fake_popen(monkeypatch)
    logs = []
    monkeypatch.setattr(capture, "log", logs.append)

    src = PulseMicSource()
    src.start()
    try:
        assert _wait_until(lambda: len(procs) == 1)
        first = procs[0]
        block = np.full(1600, 0.25, dtype=np.float32)
        first.push(block)
        assert _wait_until(lambda: src.stats["device"] == 1600)
        np.testing.assert_array_equal(src.drain(), block)

        src.set_paused(True)
        assert src.suspended is True
        assert first.terminated.wait(1.0)
        assert _wait_until(lambda: first.stdout.closed and src.proc is None)
        assert src.supervisor.is_alive()
        assert src.error is None
        assert len(procs) == 1
        assert logs == []

        # While suspended, drain() advances cleanly with silence and zero error.
        src.anchor -= 2.0
        padded = src.drain()
        assert padded.size > 0
        assert not padded.any()
        assert src.error is None
        assert len(procs) == 1
    finally:
        src.stop()
        for p in procs:
            p.close_write()


def test_resume_respawns_parec_and_delivers_audio_seamlessly(monkeypatch):
    procs = _install_fake_popen(monkeypatch)
    logs = []
    monkeypatch.setattr(capture, "log", logs.append)

    src = PulseMicSource()
    src.start()
    try:
        assert _wait_until(lambda: len(procs) == 1)
        block1 = np.full(1600, 0.25, dtype=np.float32)
        procs[0].push(block1)
        assert _wait_until(lambda: src.stats["device"] == 1600)
        np.testing.assert_array_equal(src.drain(), block1)

        src.set_paused(True)
        assert _wait_until(lambda: procs[0].stdout.closed and src.proc is None)

        # Resume immediately spawns a fresh parec and delivers new audio cleanly.
        before_resume = time.time()
        src.set_paused(False)
        assert src.suspended is False
        assert src.resumed_at >= before_resume
        assert _wait_until(lambda: len(procs) == 2 and src.proc is procs[1])

        block2 = np.full(1600, -0.5, dtype=np.float32)
        procs[1].push(block2)
        assert _wait_until(lambda: src.stats["device"] == 3200)
        out = src.drain()
        np.testing.assert_array_equal(out[-1600:], block2)
        assert src.error is None
        assert logs == []
    finally:
        src.stop()
        for p in procs:
            p.close_write()


def test_stop_while_suspended_exits_cleanly_without_hanging(monkeypatch):
    procs = _install_fake_popen(monkeypatch)
    src = PulseMicSource()
    src.start()
    try:
        assert _wait_until(lambda: len(procs) == 1)
        src.set_paused(True)
        assert _wait_until(lambda: procs[0].stdout.closed and src.proc is None)

        started = time.monotonic()
        src.stop()
        assert time.monotonic() - started < 1.0
        assert not src.supervisor.is_alive()
        assert len(procs) == 1
        assert src.error is None
    finally:
        for p in procs:
            p.close_write()


def test_start_already_paused_does_not_spawn_parec_until_unpaused(monkeypatch):
    procs = _install_fake_popen(monkeypatch)
    logs = []
    monkeypatch.setattr(capture, "log", logs.append)

    src = PulseMicSource()
    src.set_paused(True)
    src.start()
    try:
        time.sleep(0.05)
        assert procs == []
        assert src.proc is None
        assert src.supervisor.is_alive()

        # Unpausing spawns parec for the first time and streams audio.
        src.set_paused(False)
        assert _wait_until(lambda: len(procs) == 1 and src.proc is procs[0])
        block = np.full(1600, 0.125, dtype=np.float32)
        procs[0].push(block)
        assert _wait_until(lambda: src.stats["device"] == 1600)
        np.testing.assert_array_equal(src.drain(), block)
        assert logs == []
    finally:
        src.stop()
        for p in procs:
            p.close_write()


def test_start_already_paused_and_stop_never_spawns_parec(monkeypatch):
    procs = _install_fake_popen(monkeypatch)
    src = PulseMicSource()
    src.set_paused(True)
    src.start()
    time.sleep(0.03)
    assert procs == []
    started = time.monotonic()
    src.stop()
    assert time.monotonic() - started < 1.0
    assert not src.supervisor.is_alive()
    assert procs == []


def test_rapid_pause_resume_does_not_log_failure_or_backoff(monkeypatch):
    """Unpausing before the old parec finishes reaping must not trigger crash backoff."""
    procs = []
    reap_gate = threading.Event()
    first_reaping = threading.Event()

    class SlowExitParec(FakeParec):
        def wait(self, timeout=None):
            if self is procs[0]:
                first_reaping.set()
                assert reap_gate.wait(3.0)
            return super().wait(timeout)

    def spawn(*args, **kwargs):
        proc = SlowExitParec()
        procs.append(proc)
        return proc

    logs = []
    monkeypatch.setattr(capture.subprocess, "Popen", spawn)
    monkeypatch.setattr(capture, "log", logs.append)

    src = PulseMicSource()
    src.start()
    try:
        assert _wait_until(lambda: len(procs) == 1 and src.proc is procs[0])
        src.set_paused(True)
        assert first_reaping.wait(2.0)

        # Resume while the first parec is still being reaped.
        src.set_paused(False)
        reap_gate.set()

        assert _wait_until(lambda: len(procs) == 2 and src.proc is procs[1])
        assert logs == []
    finally:
        reap_gate.set()
        src.stop()
        for p in procs:
            p.close_write()


def test_set_paused_is_idempotent_and_preserves_resumed_at(monkeypatch):
    procs = _install_fake_popen(monkeypatch)
    clock = [100.0]
    monkeypatch.setattr(capture.time, "time", lambda: clock[0])

    src = PulseMicSource()
    src.set_paused(True)
    src.start()
    try:
        clock[0] = 250.0
        src.set_paused(False)
        assert src.resumed_at == 250.0
        assert _wait_until(lambda: len(procs) == 1)

        # Calling set_paused(False) repeatedly must not push resumed_at forward.
        clock[0] = 350.0
        src.set_paused(False)
        assert src.resumed_at == 250.0
    finally:
        src.stop()
        for p in procs:
            p.close_write()


def test_quiet_watch_never_marks_suspended_pulse_mic_lost_and_catches_real_loss(tmp_path, monkeypatch):
    """End-to-end check of PauseMonitor + PulseMicSource + QuietWatch through cli.main."""
    procs = _install_fake_popen(monkeypatch)
    clock = [1000.0]
    monkeypatch.setattr("time.time", lambda: clock[0])
    monkeypatch.setattr(capture.time, "time", lambda: clock[0])

    # Pre-create ~/.hark/paused so --voice starts already paused.
    ManualPause(tmp_path).set(True)

    stop_ref = []
    phase = [0]

    class Signals:
        def __init__(self, lifecycle, stop):
            self.lifecycle, self.stop = lifecycle, stop
            self.signal_written = threading.Event()
            self.signal_written.set()
            stop_ref.append(self)

        def close(self):
            pass

    class FakeTrack:
        def __init__(self, name, *args, **kwargs):
            self.name, self.processed, self.audio = name, 0.0, None
            self.t0 = None

        def add_wall_gap(self, *args):
            pass

        def feed(self, samples, final=False):
            self.processed += samples.size / SAMPLE_RATE

        def flush(self, force=False):
            return []

    class SteppedMonitor(PauseMonitor):
        def start(self):
            self.poll()

    original_sleep = time.sleep
    real_sleep = time.sleep

    def step_loop(_duration):
        # Drive deterministic timeline steps on each main-loop iteration:
        # 0: started paused, jump 200 s (> QUIET_SEC) -> still no parec, no `# mic lost`
        # 1: unmute -> parec spawns, jump 1 s -> no false `# mic lost`, deliver audio
        # 2: mute mid-session -> parec terminated, jump 200 s -> no `# mic lost`
        # 3: unmute again -> fresh parec, jump 200 s with NO audio -> real `# mic lost`!
        # 4: stop cleanly
        step = phase[0]
        phase[0] += 1
        if step == 0:
            assert procs == []
            clock[0] += QUIET_SEC + 110.0
        elif step == 1:
            assert procs == []
            ManualPause(tmp_path).set(False)
            active_monitor[0].poll()
            clock[0] += 0.2
        elif step == 2:
            assert _wait_until(lambda: len(procs) == 1)
            procs[0].push(np.full(1600, 0.2, dtype=np.float32))
            assert _wait_until(lambda: active_src[0].stats["device"] >= 1600)
            clock[0] += 1.0
        elif step == 3:
            ManualPause(tmp_path).set(True)
            active_monitor[0].poll()
            clock[0] += 0.2
        elif step == 4:
            assert _wait_until(lambda: procs[0].stdout.closed and active_src[0].proc is None)
            clock[0] += QUIET_SEC + 110.0
        elif step == 5:
            # Still muted after > QUIET_SEC: transcript must not contain `# mic lost`.
            assert " lost at " not in out.read_text()
            ManualPause(tmp_path).set(False)
            active_monitor[0].poll()
            clock[0] += 0.2
        elif step == 6:
            assert _wait_until(lambda: len(procs) == 2 and active_src[0].proc is procs[1])
            # Still no `# mic lost` right after resuming!
            assert " lost at " not in out.read_text()
            # Now genuinely stall while unmuted for > QUIET_SEC: must mark `# mic lost`.
            clock[0] += QUIET_SEC + 5.0
        else:
            stop_ref[0].stop.set()
            if stop_ref[0].lifecycle:
                stop_ref[0].lifecycle.stopping()
        real_sleep(0.005)

    active_monitor = []
    active_src = []

    class TrackingMonitor(SteppedMonitor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            active_monitor.append(self)

    class TrackingPulse(PulseMicSource):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            active_src.append(self)

    monkeypatch.setattr(cli, "HOME", tmp_path)
    monkeypatch.setattr(cli, "_default_ear", lambda: "local")
    monkeypatch.setattr(cli, "_device_capture_available", lambda: True)
    monkeypatch.setattr(cli, "_system_capture_available", lambda: False)
    monkeypatch.setattr(cli, "_mic_source", lambda spec: TrackingPulse(spec))
    monkeypatch.setattr(cli, "SignalWatcher", Signals)
    monkeypatch.setattr(cli, "PauseMonitor", TrackingMonitor)
    monkeypatch.setattr(cli, "load_models", lambda *_: (None, None))
    monkeypatch.setattr("hark.live_voice.VoiceTrack", FakeTrack)
    monkeypatch.setattr("hark.live_voice.load_refiner", lambda **kwargs: None)
    monkeypatch.setattr(cli.time, "sleep", step_loop)

    out = tmp_path / "voice.txt"
    try:
        cli.main(["--voice", "--no-ring", "--pause-for", "none", "-o", str(out)])
    finally:
        monkeypatch.setattr(cli.time, "sleep", original_sleep)
        for p in procs:
            p.close_write()

    text = out.read_text()
    lost_lines = [line for line in text.splitlines() if " lost at " in line]
    assert len(lost_lines) == 1
    assert lost_lines[0].startswith("# mic lost at ")
    assert len(procs) == 2
    assert procs[0].terminated.is_set()
    assert procs[1].terminated.is_set() or procs[1].poll() is not None


def test_already_lost_mic_does_not_falsely_recover_on_pause_resume():
    """A mic already marked lost stays lost across pause/resume until real audio arrives."""
    watch = QuietWatch()
    t0 = 1000.0
    assert watch.check(t0 + QUIET_SEC, {"mic": t0})[0].state == "silent"
    assert "mic" in watch.open

    # While paused: omitted from watch_sources -> stays open, no false back event.
    assert watch.check(t0 + QUIET_SEC + 50, {}) == []
    assert "mic" in watch.open

    # On resume: because "mic" is in watch.open, resumed_at is NOT substituted for last_audio.
    assert watch.check(t0 + QUIET_SEC + 60, {"mic": t0}) == []
    assert "mic" in watch.open

    # Once real audio arrives: recovers cleanly.
    events = watch.check(t0 + QUIET_SEC + 61, {"mic": t0 + QUIET_SEC + 61})
    assert len(events) == 1 and events[0].state == "back"
