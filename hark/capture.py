"""Audio sources: 16 kHz mono float32 on the 16-bit PCM grid (k / 32768), drained by the main loop.

Every live sample is exactly representable as s16le PCM, so a track saved by `WavRecorder`
and replayed with `--file` feeds the models the same numbers they heard live.

Raw mic via PortAudio (sounddevice); system audio via `audiotee`, a Core Audio
process tap that writes s16le PCM to stdout (built by scripts/build-audiotee.sh);
a phone (or any remote mic) as s16le PCM written into a Unix socket hark listens on.

Live sources are held to the wall clock: `drain` pads with silence whatever
the device failed to deliver (a stalled tap, a vanished mic, the laptop asleep),
so transcript times stay true and pending utterances still get flushed.
`LevelMeter` publishes a source's level, the peak of each device block in dBFS,
to a JSON file a live meter can poll.

Each live source notes when the device last delivered samples (`last_audio`);
padding never counts as device delivery. `heard` pins the
newest device sample drained so far to the wall time it arrived, because a device can run
up to `LATE_OK` behind the padded timeline.
"""

import json
import os
import queue
import select
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
BLOCK = SAMPLE_RATE // 10  # 100 ms
AUDIOTEE = Path(os.environ.get("HARK_AUDIOTEE", Path(__file__).parent.parent / "bin" / "audiotee"))
STALL_SEC = 5.0
JUMP_SEC = 30.0  # a wall-clock deficit this large is a suspend or stall, not jitter: skip it
JUMP_PAD = 8.0  # silence still fed after a skip, so pending speech closes before the timeline moves
LATE_OK = 1.0  # a device may run this far behind the wall clock before we pad
LINK_HOLD = 15.0  # a silent phone link may still bring its audio this late
LINK_LOOK = 1.0  # resumed phone audio waits this long to show whether it is catching up
LINK_RESEND = 60.0  # seconds after a new sender connects in which its audio may be for earlier time
SOUND = 1e-4  # peak amplitude above digital silence


def dbfs(peak):
    """Peak amplitude in dBFS, floored at one 16-bit step (about -90.3 dBFS)."""
    return 20 * np.log10(max(peak, 1 / 32768))


class LevelMeter:
    """Writes `{"<source name>": <peak dBFS>, "t": <arrival unix seconds>}` to `path`
    each time `source` receives a new device block, until `stop` removes the file.

    Runs on its own thread, keeping file I/O out of the audio callback; a stalled
    device leaves `t` behind the wall clock rather than repeating a fresh reading."""

    def __init__(self, source, path, period=BLOCK / SAMPLE_RATE / 2):
        self.source, self.path, self.period = source, path, period
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def write(self, peak, t):
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({self.source.name: round(float(dbfs(peak)), 1), "t": t}))
        os.replace(tmp, self.path)

    def _run(self):
        written = None
        while not self.stopping.wait(self.period):
            heard, peak = self.source.last_audio, self.source.block_peak
            if peak is None or heard == written:
                continue
            try:
                self.write(peak, heard)
                written = heard
            except OSError as e:
                log(f"{self.source.name}: level not written ({e})")
                return

    def stop(self):
        self.stopping.set()
        if self.thread.is_alive():
            self.thread.join()
        self.path.unlink(missing_ok=True)


def to_pcm16(samples):
    return np.clip(np.rint(samples * 32768.0), -32768, 32767).astype("<i2")


def on_pcm16_grid(samples):
    """Round float samples to the nearest s16le value, as `WavRecorder` and `--file` see them."""
    return to_pcm16(samples).astype(np.float32) / 32768.0


_log_file = None


def log(msg, file_only=False):
    """Report on stderr and, once `log_to` has opened one, in the session log."""
    if not file_only:
        print(f"[hark] {msg}", file=sys.stderr, flush=True)
    if _log_file:
        _log_file.write(f"{datetime.now():%H:%M:%S} {msg}\n")


def log_to(path):
    """Append every later `log` line, timestamped, to `path`; None closes the file."""
    global _log_file
    previous, _log_file = _log_file, open(path, "a", buffering=1) if path else None
    if previous:
        previous.close()


def _no_stats():
    return {"device": 0, "padded": 0, "peak": 0.0}


class Source:
    live = True

    def __init__(self, name):
        self.name = name
        self.queue = queue.Queue()
        self.queue_lock = threading.Lock()
        self.queued_samples = 0
        self.sample_limit = None
        self.anchor = None  # wall-clock time of sample 0
        self.delivered = 0  # samples handed to the caller, padding included
        self.last_audio = None  # wall-clock time the device last delivered
        self.has_sound = False  # whether any device block exceeded SOUND this session
        self.heard = None  # (samples drained, wall time the last of them arrived)
        self.block_peak = None  # peak amplitude of the newest device block
        self.stats = _no_stats()
        self.error = None
        self.jump = 0.0  # seconds of wall time skipped since the last `take_jump`
        self.pad_before_jump = False  # voice places the retained sleep gap before resumed audio
        self.jump_clock = None  # (resumed sample index, wall origin) for voice
        self.jump_prefix = None  # (queued pre-sleep samples, their last arrival observation)
        self.rebases = []  # (offset in the last drain's output, anchor from there on) where it skipped

    def start(self):
        self.anchor = self.last_audio = time.time()
        self.has_sound = False
        self.heard = 0, self.anchor
        self._open()

    def _deliver(self, samples):
        """Queue samples the device delivered, noting when and whether they carry sound."""
        if not samples.size:
            return
        now = self.last_audio = time.time()
        peak = self.block_peak = float(np.abs(samples).max())
        if peak > SOUND:
            self.has_sound = True
        self.stats["device"] += samples.size
        self.stats["peak"] = max(self.stats["peak"], peak)
        with self.queue_lock:
            if self.error:
                return
            try:
                if self.sample_limit is not None and self.queued_samples + samples.size > self.sample_limit:
                    raise queue.Full
                self.queue.put_nowait((now, samples))
                self.queued_samples += samples.size
            except queue.Full:
                self.error = RuntimeError(f"{self.name}: capture backlog full; audio cannot be preserved")

    def take_stats(self):
        """Samples delivered by the device and padded by `drain`, and peak, since the last call."""
        stats, self.stats = self.stats, _no_stats()
        return stats

    def take_jump(self):
        """Seconds of wall time `drain` skipped since the last call."""
        jump, self.jump = self.jump, 0.0
        return jump

    def drain(self, limit=2 * SAMPLE_RATE):
        """Samples since the last call, up to about `limit`, padded to the wall clock."""
        self.rebases = []
        if self.error and self.queue.empty():
            raise self.error
        blocks, got = [], 0
        jumped = False
        while got < limit:
            try:
                with self.queue_lock:
                    arrived, block = self.queue.get_nowait()
                    self.queued_samples = max(0, self.queued_samples - block.size)
            except queue.Empty:
                break
            if self.pad_before_jump and arrived is not None and self.anchor is not None:
                ahead = arrived - self.anchor - (self.delivered + got + block.size) / SAMPLE_RATE
                if ahead > JUMP_SEC:
                    # Device arrival times locate sleep even with old audio still queued.
                    skipped = ahead - JUMP_PAD
                    self.jump_prefix = got, self.heard
                    padding = np.zeros(round(JUMP_PAD * SAMPLE_RATE), np.float32)
                    blocks.append(padding)
                    got += padding.size
                    self.stats["padded"] += padding.size
                    self.anchor += skipped
                    self.jump += skipped
                    jumped = True
                    self.rebases.append((self.jump_prefix[0], self.anchor))
                    self.jump_clock = (self.delivered + got,
                                       arrived - (self.delivered + got + block.size) / SAMPLE_RATE)
                    log(f"{self.name}: device clock skipped {skipped:.0f} s (system sleep?)")
            blocks.append(block)
            got += block.size
            if arrived is not None:
                self.heard = self.delivered + got, arrived
        if self.live and self.anchor is not None and not self.error and not jumped and self.queue.empty():
            padding = self._fill(got)
            if padding.size:
                blocks.append(padding)
        out = np.concatenate(blocks) if blocks else np.zeros(0, np.float32)
        self.delivered += out.size
        return out

    def _fill(self, got, queued=0):
        """Silence that brings the timeline, `got` samples past `delivered`, near the wall clock,
        leaving room for `queued` samples to follow it."""
        behind = (time.time() - self.anchor) * SAMPLE_RATE - self.delivered - got - queued
        jumped = behind > JUMP_SEC * SAMPLE_RATE
        if jumped:
            skipped = behind - JUMP_PAD * SAMPLE_RATE
            self.anchor += skipped / SAMPLE_RATE
            self.jump += skipped / SAMPLE_RATE
            self.rebases.append((got, self.anchor))
            behind -= skipped
            log(f"{self.name}: wall clock ran {skipped / SAMPLE_RATE:.0f} s ahead of the audio "
                "(system sleep?); skipping the gap")
        if behind <= LATE_OK * SAMPLE_RATE:
            return np.zeros(0, np.float32)
        padding = np.zeros(int(behind - LATE_OK * SAMPLE_RATE / 2), np.float32)
        if jumped and self.pad_before_jump:
            # No post-wake block has arrived; queued device audio is still pre-sleep.
            self.jump_prefix = got, self.heard
            end = self.delivered + got + padding.size
            self.jump_clock = end, time.time() - end / SAMPLE_RATE
        self.stats["padded"] += padding.size
        return padding

    def _open(self):
        raise NotImplementedError

    def stop(self):
        pass


class MicSource(Source):
    def __init__(self, device=None):
        super().__init__("mic")
        self.device = device
        self.stream = None
        self.stopping = threading.Event()

    def _open(self):
        self._stream()
        threading.Thread(target=self._watch, daemon=True).start()

    def _stream(self):
        import sounddevice as sd

        def callback(indata, frames, t, status):
            if status:
                log(f"mic: {status}")
            self._deliver(on_pcm16_grid(indata[:, 0]))

        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            blocksize=BLOCK, device=self.device, callback=callback,
        )
        self.stream.start()

    def _watch(self):
        """Reopen the input if it goes quiet (a headset unplugged, AirPods switched)."""
        import sounddevice as sd

        reopened = 0.0
        while not self.stopping.wait(1.0):
            if time.time() - max(self.last_audio, reopened) < STALL_SEC:
                continue
            log("mic: no input for 5 s, reopening")
            reopened = time.time()
            try:
                self._close()
                sd._terminate()
                sd._initialize()  # refresh PortAudio's device list
                self._stream()
            except Exception as e:  # noqa: BLE001 — keep trying; drain() pads the gap
                log(f"mic: reopen failed ({e})")

    def _close(self):
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None

    def stop(self):
        self.stopping.set()
        self._close()


class PCMProcessSource(Source):
    """Supervise a helper emitting mono 16 kHz s16le PCM."""

    stall_sec = STALL_SEC

    def __init__(self, name, command):
        super().__init__(name)
        self.command = command
        self.proc = None
        self.supervisor = None
        self.delivery_lock = threading.Lock()
        self.stopping = threading.Event()

    def _open(self):
        self.supervisor = threading.Thread(target=self._supervise, daemon=True)
        self.supervisor.start()

    def stop(self):
        """Fence delivery before the caller's final drain, then reap and join the helper."""
        with self.delivery_lock:
            self.stopping.set()
        proc = self.proc
        if proc:
            try:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=0.5)
            except ProcessLookupError:
                pass  # The supervisor reaped it concurrently.
            except subprocess.TimeoutExpired:
                log(f"{self.name}: helper did not exit after kill; delivery is stopped")
        if self.supervisor and self.supervisor is not threading.current_thread():
            self.supervisor.join(timeout=1.0)
            if self.supervisor.is_alive():
                log(f"{self.name}: supervisor shutdown timed out; delivery is stopped")

    def _supervise(self):
        failures = 0
        while not self.stopping.is_set():
            got_audio, code = False, None
            self.proc = None
            try:
                self.proc = subprocess.Popen(
                    self.command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    start_new_session=True,  # Ctrl-C reaches hark, not the helper
                )
                threading.Thread(target=self._stderr, args=(self.proc,), daemon=True).start()
                got_audio, why = self._pump(self.proc)
            except Exception as error:  # noqa: BLE001 — retry while drain pads the gap
                why = f"failed ({error}); capture unavailable"
            finally:
                if self.proc:
                    if self.proc.poll() is None:
                        self.proc.kill()
                    code = self.proc.wait()
                    self.proc.stdout.close()

            if self.stopping.is_set():
                break
            failures = 0 if got_audio else failures + 1
            delay = min(30.0, 2.0 ** min(failures, 5))
            log(f"{self.name}: helper {why} (exit code {code}); capture unavailable until recovery"
                + (f", keeps failing ({failures}× without audio)" if failures >= 3 else "")
                + f", restarting in {delay:.0f} s")
            self.stopping.wait(delay)

    def _pump(self, proc, stop_when=None):
        """Forward PCM until the helper exits or stalls, returning whether audio arrived and why."""
        halted = self.stopping.is_set if stop_when is None else stop_when
        fd = proc.stdout.fileno()
        pending = b""
        last = time.monotonic()
        got = False
        while not halted():
            ready, _, _ = select.select([fd], [], [], 0.5)
            if not ready:
                if self.stall_sec is not None and time.monotonic() - last > self.stall_sec:
                    return got, f"stalled ({self.stall_sec:.0f} s without data)"
                continue
            chunk = os.read(fd, 2 * BLOCK)
            if not chunk:
                return got, "hit EOF"
            last = time.monotonic()
            got = True
            pending += chunk
            n = len(pending) // 2 * 2
            samples = np.frombuffer(pending[:n], dtype="<i2").astype(np.float32) / 32768.0
            pending = pending[n:]
            if n:
                with self.delivery_lock:
                    if halted():
                        return got, "stopped"
                    self._deliver(samples)
                    self._check_silence()
        return got, "stopped"

    def _check_silence(self):
        pass

    def _stderr(self, proc):
        for line in proc.stderr:
            text = line.decode("utf-8", errors="replace").strip()
            if text:
                log(f"{self.name}: {text}")
        proc.stderr.close()


class PulseMicSource(PCMProcessSource):
    """Linux microphone capture via PulseAudio/PipeWire `parec` (including Rex Microphone).

    Records the default source unless `device` is named, so PipeWire/WirePlumber
    hot-switches cleanly onto `rex_microphone` when a remote Rex client streams
    and returns to idle silence when it stops.

    Suspends capture while muted (`set_paused(True)`) by terminating `parec` so
    remote PipeWire sources release the microphone, and respawns `parec`
    immediately on resume (`set_paused(False)`).
    """

    stall_sec = None

    def __init__(self, device=None):
        command = [
            "parec", "--raw", "--format=s16le", f"--rate={SAMPLE_RATE}",
            "--channels=1", "--latency-msec=100",
        ]
        if device is not None:
            command.append(f"--device={device}")
        super().__init__("mic", command)
        self._state_cond = threading.Condition()
        self._paused = False
        self._pause_gen = 0
        self.resumed_at = 0.0

    @property
    def suspended(self):
        return self._paused

    def set_paused(self, paused: bool):
        """Suspend `parec` while muted, or respawn it when unmuted."""
        paused = bool(paused)
        proc = None
        with self._state_cond:
            if paused == self._paused:
                return
            self._paused = paused
            if paused:
                self._pause_gen += 1
                proc = self.proc
            else:
                self.resumed_at = time.time()
            self._state_cond.notify_all()
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
            except ProcessLookupError:
                pass

    def stop(self):
        with self.delivery_lock:
            self.stopping.set()
        with self._state_cond:
            self._state_cond.notify_all()
        super().stop()

    def _supervise(self):
        failures = 0
        while not self.stopping.is_set():
            with self._state_cond:
                while self._paused and not self.stopping.is_set():
                    self._state_cond.wait()
                if self.stopping.is_set():
                    break
                gen = self._pause_gen

            got_audio, code = False, None
            proc = None
            stderr_started = False
            try:
                proc = subprocess.Popen(
                    self.command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    start_new_session=True,  # Ctrl-C reaches hark, not the helper
                )
                with self._state_cond:
                    self.proc = proc
                    aborted = self.stopping.is_set() or self._pause_gen != gen
                if not aborted:
                    threading.Thread(target=self._stderr, args=(proc, gen), daemon=True).start()
                    stderr_started = True
                    got_audio, why = self._pump(
                        proc, stop_when=lambda: self.stopping.is_set() or self._pause_gen != gen,
                    )
                else:
                    why = "paused" if self._pause_gen != gen else "stopped"
            except Exception as error:  # noqa: BLE001 — retry while drain pads the gap
                why = f"failed ({error}); capture unavailable"
            finally:
                if proc is not None:
                    code = self._reap(proc)
                    if proc.stdout is not None:
                        proc.stdout.close()
                    if not stderr_started and proc.stderr is not None:
                        proc.stderr.close()
                    with self._state_cond:
                        if self.proc is proc and not self.stopping.is_set():
                            self.proc = None

            if self.stopping.is_set():
                break
            if self._pause_gen != gen:
                failures = 0
                continue
            failures = 0 if got_audio else failures + 1
            delay = min(30.0, 2.0 ** min(failures, 5))
            log(f"{self.name}: helper {why} (exit code {code}); capture unavailable until recovery"
                + (f", keeps failing ({failures}× without audio)" if failures >= 3 else "")
                + f", restarting in {delay:.0f} s")
            with self._state_cond:
                if not self.stopping.is_set() and not self._paused:
                    self._state_cond.wait(timeout=delay)

    def _reap(self, proc):
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    return proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            return proc.wait()
        except ProcessLookupError:
            return proc.poll()

    def _stderr(self, proc, gen=None):
        for line in proc.stderr:
            if gen is not None and (self.stopping.is_set() or self._pause_gen != gen):
                continue
            text = line.decode("utf-8", errors="replace").strip()
            if text:
                log(f"{self.name}: {text}")
        proc.stderr.close()


class SystemSource(PCMProcessSource):
    """Everything the Mac plays (Zoom, Meet, a video), via a supervised audiotee."""

    def __init__(self):
        if not AUDIOTEE.exists():
            raise SystemExit(f"audiotee not found at {AUDIOTEE} — run scripts/build-audiotee.sh")
        super().__init__("system", [str(AUDIOTEE), "--sample-rate", str(SAMPLE_RATE)])
        self.warned = False

    def _check_silence(self):
        if not self.warned and not self.has_sound and time.time() - self.anchor > 20:
            log("system audio has been silent for 20 s; this is expected if nothing is playing. "
                "If playback is missing, check your terminal's permission in System Settings → "
                "Privacy & Security → Screen & System Audio Recording → "
                "'System Audio Recording Only'; after changing it, restart the terminal.")
            self.warned = True

    def _stderr(self, proc):
        for line in proc.stderr:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("message_type") == "error":
                log(f"audiotee: {rec.get('data', rec)}")
        proc.stderr.close()


class PhoneSource(Source):
    """A remote microphone streaming s16le 16 kHz mono PCM into a Unix socket.

    hark listens at `path`; whoever relays the phone (the Shuttle board's phone page)
    connects and writes raw PCM. One sender at a time: a new connection (the page
    reloaded, the phone reconnected) replaces the old one. A lost sender's gap is padded
    with silence, and a long one reaches the transcript as `# phone lost at …`.

    A mobile link stalls and then brings its audio late, and the wall time of a word is the
    time it was spoken, not the time it arrived. So `drain` leaves a stalled link's gap open
    for `LINK_HOLD`. Audio that then comes faster than real time fills the gap itself; audio
    that resumes at real time means the gap is lost, and silence goes in before it. Audio
    later than that lands after the silence that stood in for it, so the timeline moves back
    by as much, from where the late audio starts. The same holds for a new sender whose audio
    is for time the old one had already filled.
    """

    def __init__(self, path):
        super().__init__("phone")
        self.stalled = False  # a gap is open that late audio may still fill
        self.look = None  # (when, samples owed) as resumed audio was last judged
        self.catching_up = False
        self.stand_in = 0  # samples of silence that late audio may still replace
        self.late_from = 0  # where audio after the newest silence starts
        self.moved = 0.0  # when the timeline last gained silence or moved back
        self.sender = None  # (when, where) the newest sender's audio starts
        self.path = Path(path)
        self.sample_limit = 600 * SAMPLE_RATE  # Ten minutes of samples, independent of packet size.
        self.server = None
        self.conn = None
        self.lock = threading.Lock()
        self.stopping = threading.Event()

    def _open(self):
        import socket

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.unlink(missing_ok=True)
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(self.path))
        self.server.listen(2)
        self.server.settimeout(0.5)
        threading.Thread(target=self._accept, daemon=True).start()
        log(f"phone: waiting for audio at {self.path}")

    def drain(self, limit=2 * SAMPLE_RATE):
        if not self.live or self.anchor is None or self.error:
            return super().drain(limit)
        now = time.time()
        with self.queue_lock:
            queued = self.queued_samples
        owed = (now - self.anchor) * SAMPLE_RATE - self.delivered - queued
        moved_back = self._move_back(now, -owed)
        gap = np.zeros(0, np.float32)
        if owed <= LATE_OK * SAMPLE_RATE:
            self.stalled = self.catching_up = False
            self.look = None
        elif now - self.last_audio >= LATE_OK:
            self.catching_up, self.look = False, None
        elif self.stalled and np.isfinite(limit):
            if self.look is None:
                self.look = now, owed
            since, before = self.look
            if now - since >= LINK_LOOK:
                self.catching_up = before - owed >= LINK_LOOK * SAMPLE_RATE / 4
                self.look = now, owed
                if not self.catching_up:
                    self.stalled, self.look = False, None
                    gap = self._stand_in(0, queued)
            elif not self.catching_up:
                self.rebases = []
                return gap
        gap_rebases = self.rebases if gap.size else []
        self.delivered += gap.size
        out = super().drain(limit)
        self.rebases = moved_back + gap_rebases + [(at + gap.size, base) for at, base in self.rebases]
        return np.concatenate((gap, out)) if gap.size else out

    def _fill(self, got, queued=0):
        behind = (time.time() - self.anchor) * SAMPLE_RATE - self.delivered - got
        # Before the first audio nothing is late: the phone has not connected yet.
        if self.heard[0] and time.time() - self.last_audio < LINK_HOLD:
            self.stalled = self.stalled or behind > LATE_OK * SAMPLE_RATE
            return np.zeros(0, np.float32)
        return self._stand_in(got, queued)

    def _stand_in(self, got, queued):
        """Silence for audio given up on, remembered in case it arrives after all."""
        anchor = self.anchor
        padding = super()._fill(got, queued)
        if padding.size:
            self.stand_in += padding.size + round((self.anchor - anchor) * SAMPLE_RATE)
            self.late_from = self.delivered + got + padding.size
            self.moved = time.time()
        return padding

    def _move_back(self, now, ahead):
        """Undo silence whose audio came late after all; the rebases to report, if any."""
        if now - self.moved > LINK_HOLD:
            self.stand_in = 0
        if self.sender and now - self.sender[0] > LINK_RESEND:
            self.sender = None
        late_from = self.late_from
        if self.sender and ahead > self.stand_in + LATE_OK * SAMPLE_RATE / 2:
            # A new sender brings audio for time that the one it replaced had filled:
            # the relay stands in silence for a quiet phone until it knows the phone is gone.
            late_from = self.sender[1]
        else:
            ahead = min(ahead, self.stand_in)
        if ahead < LATE_OK * SAMPLE_RATE / 2 or now - self.moved < LATE_OK:
            return []
        self.stand_in = max(0, self.stand_in - ahead)
        self.anchor -= ahead / SAMPLE_RATE
        self.jump -= ahead / SAMPLE_RATE
        self.jump_prefix = 0, self.heard
        self.jump_clock = late_from, self.anchor
        self.moved = now
        log(f"phone: audio arrived {ahead / SAMPLE_RATE:.0f} s late; its times move back", file_only=True)
        return [(0, self.anchor)]

    def _new_sender(self):
        with self.queue_lock:
            self.sender = time.time(), self.delivered + self.queued_samples

    def _accept(self):
        import socket

        while not self.stopping.is_set():
            try:
                conn, _ = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self.lock:
                previous, self.conn = self.conn, conn
            if previous:
                log("phone: a new sender replaced the previous one")
                previous.close()
            threading.Thread(target=self._pump, args=(conn,), daemon=True).start()

    def _pump(self, conn):
        log("phone: connected")
        pending, first = b"", True
        try:
            while not self.stopping.is_set():
                chunk = conn.recv(4 * BLOCK)
                if not chunk:
                    break
                with self.lock:
                    if self.conn is not conn:
                        return  # replaced; the new sender owns the track
                if first:
                    self._new_sender()
                    first = False
                pending += chunk
                n = len(pending) // 2 * 2
                if n:
                    self._deliver(np.frombuffer(pending[:n], dtype="<i2").astype(np.float32) / 32768.0)
                    pending = pending[n:]
        except OSError:
            pass
        with self.lock:
            if self.conn is conn:
                self.conn = None
                if not self.stopping.is_set():
                    log("phone: disconnected; waiting for it to come back")
        conn.close()

    def stop(self):
        self.stopping.set()
        with self.lock:
            conn, self.conn = self.conn, None
        for s in (conn, self.server):
            if s:
                try:
                    s.close()
                except OSError:
                    pass
        self.path.unlink(missing_ok=True)


class WavRecorder:
    """One track's samples as 16 kHz mono 16-bit PCM WAV, appended as they are drained.

    It receives exactly the samples the track is fed, from the track's first sample on, so
    second `t` of the file is second `t` of the track: an utterance's `start`/`end` index it
    directly. Live samples sit on the 16-bit grid, so the file is lossless and `--file`
    replays it bit for bit. `wave` patches the header on every write, so the file is a valid
    WAV at any moment and complete once `close` returns. The audio is a by-product: an I/O
    error (a full disk) stops this recording, logged once, and never the meeting.
    """

    def __init__(self, path):
        import wave

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.wav = wave.open(str(self.path), "wb")
        self.wav.setnchannels(1)
        self.wav.setsampwidth(2)
        self.wav.setframerate(SAMPLE_RATE)

    def write(self, samples):
        if samples.size and self.wav:
            self._guard(self.wav.writeframes, to_pcm16(samples).tobytes())

    def close(self):
        if self.wav:
            self._guard(self.wav.close)
            self.wav = None

    def _guard(self, call, *args):
        try:
            call(*args)
        except OSError as error:
            log(f"audio: stopped saving {self.path.name}: {error}")
            self.wav = None


def load_audio(path, sr=SAMPLE_RATE):
    """Decode mono audio on the PCM grid without importing MLX."""
    import math
    import wave

    try:
        with wave.open(str(path), "rb") as wav:
            rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
            raw = wav.readframes(wav.getnframes())
        if width != 2:
            raise wave.Error("use portable decoder for this sample width")
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, channels).mean(axis=1) / 32768
    except (wave.Error, EOFError):
        import soundfile as sf

        try:
            audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
            audio = audio.mean(axis=1)
        except sf.LibsndfileError:
            # ffmpeg supplies formats libsndfile doesn't decode, e.g. m4a.
            try:
                decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le",
                                          "-ar", str(sr), "-ac", "1", "pipe:1"],
                                         check=True, capture_output=True)
            except FileNotFoundError as error:
                raise ValueError("this audio format requires ffmpeg on PATH") from error
            return np.frombuffer(decoded.stdout, dtype="<i2").astype(np.float32) / 32768
    if rate != sr:
        from scipy.signal import resample_poly

        divisor = math.gcd(rate, sr)
        audio = resample_poly(audio, sr // divisor, rate // divisor)
    return on_pcm16_grid(np.asarray(audio, dtype=np.float32))


class FileSource(Source):
    """Replays an audio file, as fast as possible or at real-time pace."""

    live = False

    def __init__(self, path, realtime=False):
        super().__init__(Path(path).stem)
        self.path = path
        self.realtime = realtime
        self.done = threading.Event()
        self.stopping = threading.Event()
        self.queue = queue.Queue(maxsize=20)

    def _open(self):
        audio = load_audio(self.path)

        def feed():
            for i in range(0, audio.size, BLOCK):
                if self.stopping.is_set():
                    break
                while not self.stopping.is_set():
                    try:
                        self.queue.put((None, audio[i : i + BLOCK]), timeout=0.1)
                        break
                    except queue.Full:
                        pass
                if self.realtime:
                    time.sleep(BLOCK / SAMPLE_RATE)
            self.done.set()

        threading.Thread(target=feed, daemon=True).start()

    def stop(self):
        """Abandon the unplayed rest of the file."""
        self.stopping.set()
        self.done.wait()
        while not self.queue.empty():
            self.queue.get_nowait()
