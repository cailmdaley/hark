"""hark — capture a conversation, append one speaker-labelled line per utterance.

    hark                 desktop meeting (including in person): mic + system audio when available
    hark --voice         continuous voice capture with a configured external voice ear
    hark --phone         mobile meeting: phone PCM into ~/.hark/phone.sock, diarized
    hark --file x.wav    transcribe a file through the same streaming path

    hark name S2 "Ada" [--session PATH]     name a diarized speaker in the live session
    hark enroll NAME [--seconds 30 | --file x.wav] [--mic DEV]   record a voiceprint
    hark mirror --resume [--follow] LOCAL HOST:PATH
                                            finish (or keep following) a mirror that didn't complete
    hark pause [--status] | hark resume     mute the live session's mic, and unmute it
    hark recover [--status] [--session PATH]
                                            transcribe the speech said while the mic was paused
    hark processes                          list CoreAudio processes and their input flags
    hark ring status [--json]               what the 24-hour audio ring holds
    hark ring recover (--since 90m | --from 08:58 [--to 10:16]) [--channels mic,system]
                      [-o OUT | --export-wav DIR]
                                            transcribe any window of the last 24 hours offline

Every live session records each source's raw audio (mic, system, phone) into its own
channel of a 24-hour ring, ~/.hark/ring/<channel>/ (16 kHz mono OGG/Opus), before any
mute or system-audio pause: those decide what is transcribed live, never what is recorded.
Stopping hark keeps the ring; --no-ring or HARK_RING=0 turns it off; see hark/ring.py.

--keep-audio also saves each track as transcribed beside the transcript as
<stem>.mic.wav and <stem>.system.wav (or <stem>.phone.wav) (16 kHz mono 16-bit PCM,
t = 0 at the track's first sample, replayable with --file). At startup, saved audio under
~/.hark/meetings and ~/.hark/sessions older than 14 days is deleted; transcripts
are kept.

The live transcript is ~/.hark/current.txt (a symlink to the transcript file);
follow it with `tail -F`. A JSONL sidecar sits beside it, and <stem>.log keeps
hark's own log, timestamped, with a heartbeat per live source each minute.
A live source missing samples for 90 s gets a `# … lost at …` line.
Digital silence is valid device audio and doesn't mark a source lost.
The mic is muted while a dictation app records (--pause-for, default aquavoice,aqua-voice).
Speech said while the mic is paused by hand is held on disk (<stem>.held/) until
`hark recover` transcribes it into the transcript or the session stops.
"""

import argparse
import json
import os
import shlex
import shutil
import signal
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

from .capture import (AUDIOTEE, SAMPLE_RATE, FileSource, LevelMeter, MicSource, PhoneSource, PulseMicSource,
                      SystemSource, WavRecorder, load_audio, log, log_to)
from .health import QuietWatch
from .held import HeldSpeech, transcribe_file
from .masking import MaskPolicy
from .mirror import TranscriptMirror
from .pause import (DEFAULT_PAUSE_FOR, CoreAudioProcesses, ManualPause, MicGate, PauseMonitor,
                    parse_patterns)
from .ring import AudioRing, enabled as ring_enabled
from .transcript import Sink, Track, flush_tracks, load_models, numbered

HOME = Path(os.environ.get("HARK_DIR", Path.home() / ".hark")).expanduser().resolve()
AUDIO_RETENTION_DAYS = 14
OWN_TRACKS = {"mic", "phone"}  # the user speaks here; system audio is everyone else


class MeetingLifecycle:
    TRANSITIONS = {
        "loading": {"live", "stopping", "failed"},
        "live": {"stopping", "failed"},
        "stopping": {"ended", "failed"},
        "ended": set(),
        "failed": set(),
    }

    def __init__(self, *, title, started, transcript, mirror, launch=None, phone=None, ear="local",
                 system_audio=False, kind="meeting", ring=False):
        self.path = HOME / "meeting.json"
        self.lock = threading.Lock()
        self.data = {
            "pid": os.getpid(), "phase": "loading", "title": title,
            "started": started, "transcript": transcript, "mirror": mirror,
            "launch": launch, "phone": phone, "error": None,
            "system_audio": system_audio, "kind": kind, "ring": ring,
            "ear": {"name": ear, "seconds": 0.0, "credits_left": None},
        }
        self._write()

    def update(self, phase=None, **values):
        with self.lock:
            changed = False
            current = self.data["phase"]
            if phase and phase in self.TRANSITIONS[current]:
                self.data["phase"] = phase
                changed = True
            for key, value in values.items():
                if self.data.get(key) != value:
                    self.data[key] = value
                    changed = True
            if changed:
                self._write()

    def stopping(self):
        self.update("stopping")

    def _write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=".meeting-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as state:
                json.dump(self.data, state, indent=2)
                state.write("\n")
            os.replace(temporary, self.path)
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


class SignalWatcher:
    """Consume live-capture signals outside the model-loading thread."""

    def __init__(self, lifecycle, stop):
        self.signals = {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}
        self.wake_signal = signal.SIGUSR1
        self.wait_signals = self.signals | {self.wake_signal}
        self.stop = stop
        self.lifecycle = lifecycle
        self.closed = threading.Event()
        self.wake = threading.Event()
        self.signal_written = threading.Event()
        self.interrupts = 0
        self.portable = sys.platform != "darwin"
        if self.portable:
            self.previous_handlers = {sig: signal.getsignal(sig) for sig in self.signals}
            for sig in self.signals:
                signal.signal(sig, self._receive)
            self.previous_mask = None
        else:
            self.previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, self.wait_signals)
        self.thread = threading.Thread(target=self._watch_portable if self.portable else self._watch,
                                       name="hark-signals", daemon=True)
        try:
            self.thread.start()
        except BaseException:
            self._restore()
            raise

    def _receive(self, number, _frame):
        if number == signal.SIGINT:
            self.interrupts += 1
            if self.interrupts > 1:
                os._exit(128 + number)
        self.stop.set()
        self.wake.set()

    def _watch_portable(self):
        self.wake.wait()
        if not self.closed.is_set() and self.stop.is_set():
            try:
                if self.lifecycle:
                    self.lifecycle.stopping()
            finally:
                self.signal_written.set()

    def _restore(self):
        if self.portable:
            for sig, handler in self.previous_handlers.items():
                signal.signal(sig, handler)
        else:
            signal.pthread_sigmask(signal.SIG_SETMASK, self.previous_mask)

    def _watch(self):
        while not self.closed.is_set():
            number = signal.sigwait(self.wait_signals)
            if number == self.wake_signal:
                continue
            if number == signal.SIGINT:
                self.interrupts += 1
                if self.interrupts > 1:
                    os._exit(128 + number)
            if not self.stop.is_set():
                self.stop.set()
                try:
                    if self.lifecycle:
                        self.lifecycle.stopping()
                finally:
                    self.signal_written.set()

    def close(self):
        self.closed.set()
        self.wake.set()
        if not self.portable:
            signal.pthread_kill(self.thread.ident, self.wake_signal)
        self.thread.join()
        self._restore()


class SpeakerSlots:
    """One session-wide namespace for independent tracks' speaker slots."""

    def __init__(self):
        self.slots = {}

    def label(self, track, speaker):
        key = (track, speaker)
        if key not in self.slots:
            self.slots[key] = f"S{len(self.slots) + 1}"
        return self.slots[key]


def own_partial(tracks):
    """The user's pending words: the mic or phone tracks, never system audio."""
    return "\n".join(text for t in tracks if t.name in OWN_TRACKS and (text := getattr(t, "partial", "")))


def _system_capture_available():
    return _device_capture_available() and AUDIOTEE.is_file() and os.access(AUDIOTEE, os.X_OK)


def _emit(u, sink, matcher, tracks_by_name, failed_slots, slots=None):
    # Allocate on the main thread, before naming or either transcript representation.
    if slots is not None:
        u.speaker = slots.label(u.track, u.speaker)
    sink.poll_names()
    slot = (u.track, u.speaker)
    if matcher and slot not in failed_slots:
        try:
            matcher.finished(tracks_by_name[u.track], u)
        except Exception as error:
            failed_slots.add(slot)
            log(f"voice: disabled matching for {u.track}/{u.speaker} after error: {error}")
    sink.write(u)
    try:
        print(u.line(), flush=True)
    except BrokenPipeError:
        sys.stdout = open(os.devnull, "w")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in {"pause", "resume"}:
        return _manual_pause(argv)
    if argv and argv[0] == "recover":
        return _recover(argv)
    if argv and argv[0] == "ring":
        from .ring import main as ring_main

        return ring_main(argv[1:], HOME)
    if argv and argv[0] == "processes":
        ap = argparse.ArgumentParser(prog="hark processes", description="List CoreAudio process objects")
        ap.parse_args(argv[1:])
        from dataclasses import asdict

        try:
            processes = CoreAudioProcesses().read()
        except OSError as error:
            ap.exit(1, f"hark processes: {error}\n")
        for process in processes:
            print(json.dumps(asdict(process), ensure_ascii=False))
        return 0
    if argv and argv[0] == "enroll":
        _enroll(argv[1:])
        return 0
    if argv and argv[0] == "name":
        ap = argparse.ArgumentParser(prog="hark name")
        ap.add_argument("speaker")
        ap.add_argument("name")
        ap.add_argument("--session", type=Path)
        args = ap.parse_args(argv[1:])
        _name_current(args.speaker, args.name, args.session)
        return 0
    if argv and argv[0] == "mirror":
        return _resume_mirror(argv[1:])
    ap = argparse.ArgumentParser(prog="hark", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--room", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--call", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--phone", action="store_true",
                      help="a phone as the mic: listen for s16le 16 kHz PCM on ~/.hark/phone.sock, diarized")
    mode.add_argument("--mic-only", action="store_true",
                      help="transcribe the mic alone while keeping system audio as the AEC reference")
    mode.add_argument("--file", help="transcribe an audio file instead of live input")
    ap.add_argument("--voice", action="store_true",
                    help="continuous voice capture with a configured external final-text ear")
    ap.add_argument("--system-audio", action="store_true",
                    help="with --voice, transcribe system audio as well as using it for echo cancellation")
    ap.add_argument("--ear", choices=["local", "gradium"],
                    help="ASR backend (default: local when MLX is importable, otherwise gradium)")
    ap.add_argument("--no-gradium-metering", dest="gradium_metering", action="store_false",
                    help="don't fetch Gradium credits at startup and shutdown")
    ap.add_argument("--realtime", action="store_true", help="with --file: replay at real-time pace")
    ap.add_argument("--mic", help="input device name or index (default: system default)")
    ap.add_argument("--pause-for", default=DEFAULT_PAUSE_FOR,
                    help="mute mic for these comma-separated bundle ID substrings "
                         "(case-insensitive; default: aquavoice,aqua-voice; none disables app detection)")
    ap.add_argument("--lang", default=None, help="ASR language, e.g. en-US, fr-FR (default: auto)")
    ap.add_argument("--latency", default=None, choices=["low", "very_low", "ultra_low"],
                    help="diarizer buffer: low=1.04 s (meeting default), very_low=0.64 s, "
                         "ultra_low=0.32 s (voice default)")
    ap.add_argument("--speaker-mask", default="exclusive", choices=["shared", "exclusive"],
                    help="who hears an 80 ms frame two speakers hold: exclusive=the more "
                         "probable speaker only (default), shared=both ASR streams")
    ap.add_argument("--gap", type=float, default=None,
                    help="seconds of silence that end a turn (meeting: 3; voice: 5); overrides --settings")
    ap.add_argument("--settings", type=Path,
                    help="voice settings JSON; reloads quiet_seconds while capturing")
    ap.add_argument("--routes", type=Path,
                    help="voice route journal; each new row closes the running speech at its time")
    ap.add_argument("--external-ear", action="store_true",
                    help="final words for every track from the configured external ear; "
                         "a missing adapter leaves the recording local")
    ap.add_argument("--title", help="appended to the session filename")
    ap.add_argument("--mirror", help="append the transcript to HOST:PATH over SSH")
    ap.add_argument("-o", "--out", type=Path, help="write the transcript here instead of ~/.hark/sessions/")
    ap.add_argument("--launch", help="launcher's id for this recording, echoed into meeting.json")
    ap.add_argument("--keep-audio", dest="save_audio", action="store_true",
                    help="keep the live tracks as <stem>.<track>.wav beside the transcript")
    ap.add_argument("--no-ring", dest="ring", action="store_false",
                    help="don't record raw audio into the 24-hour ring (also HARK_RING=0)")
    args = ap.parse_args(argv)
    if args.voice and (args.room or args.call or args.mic_only or args.file):
        ap.error("--voice can only be combined with --phone, not another capture mode")
    if args.system_audio and not args.voice:
        ap.error("--system-audio requires --voice")
    args.ear = args.ear or _default_ear()
    from .live_voice import VOICE_LATENCY, Partial, RouteCuts, RunQuiet, VoiceTrack, load_refiner

    route_cuts = RouteCuts(args.routes) if args.voice else None
    run_quiet = RunQuiet(args.settings) if (args.voice or args.external_ear) and args.gap is None else None
    run_gap = args.gap if args.gap is not None else (run_quiet.read() if run_quiet else 5.0)
    args.gap = args.gap if args.gap is not None else 3.0
    args.latency = args.latency or (VOICE_LATENCY if args.voice else "low")
    if args.voice and args.ear != "local":
        ap.error("--voice requires the local ear (MLX on Apple Silicon or sherpa-onnx on Linux)")
    if args.ear == "gradium":
        from . import gradium
    if not _device_capture_available() and not (args.phone or args.file):
        ap.error("desktop capture requires macOS audio devices or Linux PulseAudio/PipeWire (parec); use --phone or --file")
    if args.ear == "local" and _default_ear() != "local":
        ap.error("the local ear requires MLX on Apple Silicon or sherpa-onnx on Linux; use --ear gradium")
    if args.realtime and not args.file:
        ap.error("--realtime only applies to --file")
    try:
        pause_patterns = parse_patterns(args.pause_for)
    except ValueError as error:
        ap.error(str(error))

    mirror_target = None
    if args.mirror:
        host, separator, remote_path = args.mirror.partition(":")
        if not separator or not host or not remote_path:
            ap.error("--mirror must be HOST:PATH")
        mirror_target = host, remote_path

    now = datetime.now()
    out = (args.out.with_suffix(".txt").expanduser().resolve() if args.out
           else _session_path(now, args.title))
    live = not bool(args.file)
    recording = live and args.ring and ring_enabled()
    system_audio = not (args.room or args.phone or args.file) and _system_capture_available()
    system_paused = system_audio and (args.mic_only or (args.voice and not args.system_audio))
    phone_socket = HOME / "phone.sock" if args.phone else None
    if live:
        expire_audio([HOME / "meetings", HOME / "sessions"])
    lifecycle = (MeetingLifecycle(
        title=args.title, started=now.astimezone().isoformat(timespec="seconds"),
        transcript=str(out),
        mirror=f"{mirror_target[0]}:{mirror_target[1]}" if mirror_target else None,
        launch=args.launch, phone=str(phone_socket) if phone_socket else None, ear=args.ear,
        system_audio=system_audio and not system_paused, kind="voice" if args.voice else "meeting",
        ring=recording,
    ) if _owns_meeting(args, out) else None)
    stop = threading.Event()
    watcher = None

    def on_signal(*_):
        if not stop.is_set():
            stop.set()
        signal.signal(signal.SIGINT, signal.SIG_DFL)  # a second Ctrl-C quits hard

    def install_signal_handlers():
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, on_signal)

    what = ("voice: phone" if args.voice and args.phone else
            "voice: mic + system audio" if args.voice and system_audio and not system_paused else
            "voice: mic (system audio reference)" if args.voice and system_audio else
            "voice: mic only" if args.voice else
            f"file {args.file}" if args.file else
            "phone: the phone's mic diarized as S1…" if args.phone else
            "live: mic only" if args.mic_only and system_audio else
            "live: mic + system audio diarized as S1…" if system_audio else
            "room: mic diarized as S1…")
    slots = SpeakerSlots() if system_audio else None
    name_tracks = {"me": {"mic"}} if system_audio else None
    sources = []
    tracks = []
    all_tracks = []
    started_sources = []
    started_tracks = []
    sink = matcher = mirror = watch = level = None
    diar = None
    recorders = {}
    mic_gates = {}
    system_gates = {}
    aec = None
    deduper = None
    if system_audio:
        from .dedupe import EchoDeduper

        deduper = EchoDeduper(report=log)
    pause_monitor = None
    held = None
    ring = None
    partial = None
    mirror_complete = True
    tracks_by_name = {}
    failed_slots = set()
    voices = {}
    key = None
    credits = None
    capture_started = time.monotonic()
    ear_beat = capture_started
    capture_error = None
    lost_ears = set()

    deferred_jumps = {}

    def feed_sources(final=False):
        """Feed what each source holds; True while a source has more than one drain's worth.

        The loop sleeps otherwise, so a live source trickling a few samples at a time
        is fed in 50 ms batches rather than spun on.
        """
        import numpy as np

        drained, errors, backlog = {}, [], False
        for src, track in started_tracks:
            if deferred_jumps.get(src):
                track.t0 += timedelta(seconds=deferred_jumps.pop(src))
            samples = np.zeros(0, np.float32)
            run_clock = isinstance(track, VoiceTrack)
            heard = src.heard if run_clock else None
            anchor = src.anchor
            try:
                samples = src.drain(limit=float("inf") if final else SAMPLE_RATE // 2)
                backlog = backlog or samples.size >= SAMPLE_RATE // 2
            except Exception as error:
                errors.append(error)
            if ring:
                ring.feed(src.name, samples, anchor, getattr(src, "rebases", ()))  # raw: before any gate or AEC
            jump = getattr(src, "take_jump", float)()
            if jump:
                if run_clock:
                    at, origin = src.jump_clock
                    track.add_wall_gap(at / SAMPLE_RATE, origin)
                else:
                    deferred_jumps[src] = jump  # applied after this audio's speech has flushed
            if src in mic_gates:
                try:
                    held = []
                    if run_clock and jump:
                        held.append(pause_monitor.feed(mic_gates[src], np.zeros(0, np.float32),
                                                       heard[1], final=True, heard=heard))
                        prefix, old_heard = src.jump_prefix
                        held.append(pause_monitor.feed(mic_gates[src], samples[:prefix],
                                                       old_heard[1], final=True, heard=old_heard))
                        samples = samples[prefix:]
                    samples = pause_monitor.feed(mic_gates[src], samples, time.time(), final=final)
                    samples = np.concatenate((*held, samples))
                except Exception as error:
                    errors.append(error)
                    samples = np.zeros_like(samples)  # A broken mute gate must not expose speech.
            drained[src.name] = samples
        if aec:
            try:
                drained["mic"] = aec.feed(drained.get("mic", ()), drained.get("system", ()), final=final)
            except Exception as error:
                errors.append(error)
                drained["mic"] = np.zeros(0, np.float32)  # Never fall back to an uncancelled mic.
        if pause_monitor:
            for src, _track in started_tracks:
                if src.name == "system" and src in system_gates:
                    drained["system"] = pause_monitor.feed_system(
                        system_gates[src], drained["system"], time.time(), final=final or src in deferred_jumps)
        for src, track in started_tracks:
            samples = drained[src.name]
            if src in recorders:
                recorders[src].write(samples)
            try:
                if samples.size or final:
                    track.feed(samples, final=final)
            except Exception as error:
                errors.append(error)
        if errors:
            raise errors[0]
        return backlog

    def ready_utterances(utterances, final=False):
        if not deduper:
            return utterances
        # A mic line can't be told from an echo while the system's copy is being finished.
        waiting = any(getattr(t, "finishing", False) for t in all_tracks if t.name == "system")
        return deduper.feed(utterances, time.time(), final=final, waiting=waiting)

    def ear_notices():
        for track in all_tracks:
            for text in track.take_notices() if hasattr(track, "take_notices") else []:
                if text.startswith("gradium lost"):
                    first = not lost_ears
                    lost_ears.add(track.name)
                    if first and sink:
                        sink.comment(text)
                elif text.startswith("gradium back"):
                    lost_ears.discard(track.name)
                    if not lost_ears and sink:
                        sink.comment(text)
                elif sink:
                    sink.comment(text)

    def ear_state():
        return {"name": args.ear, "seconds": round(sum(t.sent_seconds for t in all_tracks), 2),
                "credits_left": credits}

    def make_matcher():
        from .voice import VoiceMatcher

        kwargs = {"name_tracks": name_tracks}
        if (embedder := getattr(diar, "embedder", None)) is not None:
            kwargs["embedder"] = embedder
        return VoiceMatcher(voices, sink, **kwargs)

    def open_sink():
        nonlocal sink, matcher, mirror, partial
        out.parent.mkdir(parents=True, exist_ok=True)
        log_to(out.with_suffix(".log"))
        if live:
            _point_current(out)
        sink = Sink(out, f"hark {now:%Y-%m-%d %H:%M} — {what}")
        if args.voice or args.external_ear:
            partial = Partial(out)
        if voices:
            matcher = make_matcher()
        log(f"transcript → {out}")
        if not (args.room or args.phone or args.file) and not system_audio:
            log("system audio unavailable; using mic only (build audiotee with scripts/build-audiotee.sh)")
        if args.ear == "gradium" and mirror_target:
            mirror = TranscriptMirror(out, *mirror_target)
            mirror.start()

    try:
        if live:
            watcher = SignalWatcher(lifecycle, stop)
        try:
            if args.ear == "gradium":
                open_sink()
                key = gradium.api_key()
                if args.gradium_metering:
                    credits = gradium.credits_left(key)
                log(f"gradium: sent 0.00 s, credits remaining: {credits}")
            if not stop.is_set():
                if args.file:
                    sources = [(FileSource(args.file, realtime=args.realtime), numbered)]
                elif args.phone:
                    sources = [(PhoneSource(phone_socket), numbered)]
                else:
                    mic = (_mic_source(args.mic))
                    sources = [(mic, numbered)]
                    if system_audio:
                        sources.append((SystemSource(), numbered))

            log("connecting Gradium…" if args.ear == "gradium" else "loading models…")
            if stop.is_set() or args.ear == "gradium":
                asr, diar = None, None
            else:
                try:
                    asr, diar = load_models(args.latency)
                except KeyboardInterrupt:
                    if live:
                        raise
                    return 130

            if not stop.is_set():
                import numpy as np

                voices = ({path.stem: np.load(path) for path in (HOME / "voices").glob("*.npy")}
                          if (HOME / "voices").exists() else {})
                if diar is not None and hasattr(diar, "voices"):
                    diar.voices = voices
                mask = MaskPolicy.parse(args.speaker_mask) if args.speaker_mask != "shared" else None
                refiner = None
                if args.voice:
                    refiner = load_refiner(language=args.lang)
                elif args.external_ear and args.ear == "local":
                    try:
                        refiner = load_refiner(language=args.lang)
                    except RuntimeError as error:
                        log(f"{error}; keeping local words")

                # One worker for every track keeps the ear's load at one run at a time.
                ear_worker = ThreadPoolExecutor(1, "hark-ear") if refiner and live else None

                def local_track(src, label):
                    if args.voice and diar is None and src.name in OWN_TRACKS:
                        label = lambda _speaker: "me"
                    shared = dict(speaker_label=label, language=args.lang, mask=mask, stop=stop)
                    if args.voice or refiner:
                        src.pad_before_jump = True
                        return VoiceTrack(src.name, asr, diar, gap=run_gap, refiner=refiner, report=log,
                                          worker=ear_worker, **shared)
                    return Track(src.name, asr, diar, gap=args.gap, **shared)

                tracks = [(src, gradium.GradiumTrack(src.name, key=key, language=args.lang,
                                             realtime=live or args.realtime, voices=voices)
                           if args.ear == "gradium" else local_track(src, label))
                          for src, label in sources]
                all_tracks = [track for _, track in tracks]
                if not voices and args.ear == "local":
                    for track in all_tracks:
                        if not isinstance(track, VoiceTrack):
                            track.audio = None
                tracks_by_name = {track.name: track for _, track in tracks}

            if sink is None:
                open_sink()
            elif voices:
                matcher = make_matcher()
            if args.ear == "gradium":
                for track in all_tracks:
                    track.start(stop=stop)
            if live and args.save_audio:
                recorders = {src: WavRecorder(out.with_suffix(f".{src.name}.wav")) for src, _ in tracks}
                for recorder in recorders.values():
                    log(f"audio → {recorder.path}")
            if not live:
                install_signal_handlers()

            if live and not stop.is_set() and any(src.name in {"mic", "phone"} for src, _ in tracks):
                pause_monitor = PauseMonitor(HOME, () if args.phone else pause_patterns,
                                             system_paused=system_paused,
                                             voice=args.voice)
                pause_monitor.start()
                _pause_events(pause_monitor, sink)
                held = HeldSpeech(out, HOME, transcribe_file(args.ear, refiner is not None, args.lang),
                                  launch=args.launch, track="phone" if args.phone else "mic")
            if recording and not stop.is_set():
                ring = AudioRing(HOME)
            capture_started = time.monotonic()
            for src, track in tracks:
                if stop.is_set():
                    break
                if pause_monitor and src.name == "mic" and hasattr(src, "set_paused"):
                    src.set_paused(pause_monitor.mic_paused)
                src.start()
                started_sources.append(src)
                log(f"{src.name}: source started")
                if live and src.name == "mic":
                    level = LevelMeter(src, HOME / "level.json").start()
                started_tracks.append((src, track))
                if pause_monitor and src.name in {"mic", "phone"}:
                    mic_gates[src] = MicGate(src, hold=held.add)
                elif pause_monitor and src.name == "system":
                    system_gates[src] = MicGate(src)
                track.t0 = (datetime.combine(now.date(), datetime.min.time()) if args.file
                            else datetime.fromtimestamp(src.anchor).astimezone() if isinstance(track, VoiceTrack)
                            else datetime.fromtimestamp(src.anchor))
            if system_audio and len(started_sources) == 2:
                from .aec import EchoCanceller

                mic, system = started_sources
                offset = round((system.anchor - mic.anchor) * SAMPLE_RATE)
                aec = EchoCanceller(system_offset=offset, report=log)
                log("aec: WebRTC AEC3 on raw mic + system reference (2 s alignment buffer)")
            if lifecycle and len(started_sources) == len(sources) and not stop.is_set():
                lifecycle.update("live")

            if mirror_target and mirror is None:
                mirror = TranscriptMirror(out, *mirror_target)
                mirror.start()
            if not stop.is_set():
                log("listening (Ctrl-C to stop)")
            watch = QuietWatch() if live else None
            said = {}  # per track: utterances this minute
            beat = time.monotonic() + 60
            while not stop.is_set():
                sink.poll_names()
                if lifecycle:
                    lifecycle.update(system_audio=(system_audio and
                                                   not pause_monitor.system_manual.read()),
                                     ring=bool(ring and ring.ready))
                if args.ear == "gradium":
                    ear_notices()
                    if lifecycle and time.monotonic() >= ear_beat:
                        lifecycle.update(ear=ear_state())
                        ear_beat = time.monotonic() + 1
                if pause_monitor:
                    _pause_events(pause_monitor, sink)
                    paused = pause_monitor.mic_paused
                    for src in started_sources:
                        if src.name == "mic" and hasattr(src, "set_paused"):
                            src.set_paused(paused)
                if held:
                    held.poll(sink)
                if ring:
                    ring.poll()
                if run_quiet:
                    gap = run_quiet.read()
                    for track in all_tracks:
                        if isinstance(track, VoiceTrack):
                            track.gap = gap
                for at in route_cuts.read() if route_cuts else ():
                    for track in all_tracks:
                        track.cut(at)
                    if held:
                        held.cut(at)
                busy = feed_sources()
                for u in ready_utterances(flush_tracks(all_tracks)):
                    _emit(u, sink, matcher, tracks_by_name, failed_slots, slots)
                    said[u.track] = said.get(u.track, 0) + 1
                if partial:
                    muted = pause_monitor and (pause_monitor.manual.read() or pause_monitor.automatic)
                    partial.write("" if muted else own_partial(all_tracks))
                if args.ear == "gradium":
                    for track in all_tracks:
                        track.check()
                if watch:
                    watch_sources = {}
                    for src in started_sources:
                        if getattr(src, "suspended", False):
                            continue
                        audio = src.last_audio
                        if src.name not in watch.open:
                            audio = max(audio, getattr(src, "resumed_at", 0.0))
                        watch_sources[src.name] = audio
                    for event in watch.check(time.time(), watch_sources):
                        sink.source(event)
                    if time.monotonic() >= beat:
                        beat += 60
                        _heartbeat(started_sources, said)
                if (args.file and sources[0][0].done.is_set() and not busy
                        and sources[0][0].queue.empty()):
                    break
                if not busy:
                    time.sleep(0.05)
        except BaseException as error:
            capture_error = error
            raise
        finally:
            try:
                if level:
                    level.stop()
                for src in started_sources:
                    src.stop()
                if pause_monitor:
                    pause_monitor.stop()
                    _pause_events(pause_monitor, sink)
                if held:
                    held.close(sink)
                finish_error = None
                try:
                    feed_sources(final=True)
                    # Surface capture errors after preserving the admitted audio.
                    for src in started_sources:
                        if getattr(src, "error", None):
                            raise src.error
                except Exception as error:
                    finish_error = error
                ear_notices()
                final_utterances = []
                for track in all_tracks:
                    try:
                        final_utterances.extend(flush_tracks([track], force=True))
                    except Exception as error:
                        finish_error = finish_error or error
                if not args.voice:
                    final_utterances.sort(key=lambda u: u.wall_span[0])
                for u in ready_utterances(final_utterances, final=True):
                    if sink:
                        _emit(u, sink, matcher, tracks_by_name, failed_slots, slots)
                if finish_error and capture_error is None:
                    capture_error = finish_error
                    raise finish_error
            finally:
                try:
                    if ring:
                        ring.close()
                    for recorder in recorders.values():
                        recorder.close()
                    if args.ear == "gradium":
                        for track in all_tracks:
                            track.close()
                        if key and args.gradium_metering:
                            credits = gradium.credits_left(key)
                        log(f"gradium: sent {ear_state()['seconds']:.2f} s, credits remaining: {credits}")
                        if lifecycle:
                            lifecycle.update(ear=ear_state())
                    if sink:
                        if args.ear == "gradium" and capture_error:
                            sink.comment("gradium " + " ".join(str(capture_error).split()))
                        for track, (since, cause) in (watch.open.items() if watch else ()):
                            log(f"{track}: still silent at the end ({cause} since "
                                f"{datetime.fromtimestamp(since):%H:%M:%S})")
                        sink.close(f"ended {datetime.now():%H:%M:%S}")
                finally:
                    if mirror:
                        mirror_complete = mirror.finish(timeout=30)

        if watcher and stop.is_set():
            watcher.signal_written.wait()
        audio = max((track.processed for _, track in tracks), default=0.0)
        wall = time.monotonic() - capture_started
        log(f"done: {audio:.0f} s of audio in {wall:.0f} s (real-time factor {wall / max(audio, 1e-9):.2f})")
        if lifecycle:
            lifecycle.update("ended", error=None if mirror_complete else (
                "mirror incomplete; resume with: "
                + shlex.join(["hark", "mirror", "--resume", str(out), lifecycle.data["mirror"]])))
    except BaseException as error:
        if watcher and stop.is_set():
            watcher.signal_written.wait()
        if lifecycle:
            lifecycle.update("failed", error=" ".join(str(error).split()) or type(error).__name__)
        if args.ear == "gradium" and isinstance(error, Exception):
            log(f"gradium: {error}")
            return 1
        raise
    finally:
        if partial:
            partial.write("")
        if held:
            held.close()
        if pause_monitor:
            pause_monitor.stop()
        if watcher:
            watcher.close()
        log_to(None)


def _manual_pause(argv):
    command = argv[0]
    ap = argparse.ArgumentParser(prog=f"hark {command}")
    ap.add_argument("--system", action="store_true", help="control system-audio capture instead of the mic")
    if command == "pause":
        ap.add_argument("--status", action="store_true", help="show whether the selected track is manually paused")
    args = ap.parse_args(argv[1:])
    state = ManualPause(HOME, "system" if args.system else "mic")
    if not getattr(args, "status", False):
        state.set(command == "pause")
    track = "system audio" if args.system else "mic"
    print(f"{track} manual pause: " + ("paused" if state.read() else "resumed"))
    return 0


def _recover(argv):
    from .held import live, registry

    ap = argparse.ArgumentParser(prog="hark recover", description=(
        "Transcribe the speech a live session holds from while its mic was paused by hand. "
        "The words join the transcript as recovered, at the times they were said."))
    ap.add_argument("--session", type=Path, help="the session's transcript (default: the current one)")
    ap.add_argument("--status", action="store_true", help="only show what the session holds")
    args = ap.parse_args(argv[1:])
    transcript = (args.session.expanduser() if args.session else HOME / "current.txt").resolve()
    for status in registry(HOME).glob("*.json"):
        try:
            held = json.loads(status.read_text())
        except (OSError, ValueError):
            continue
        if Path(held.get("transcript", "")).resolve() == transcript and live(held):
            break
    else:
        print(f"no live session holds muted speech for {transcript}")
        return 0 if args.status else 1
    request = status.with_suffix(".recover")
    busy = held.get("recovering") or request.exists()
    if not (args.status or busy):
        request.touch()
    state = "recovering" if busy else "held" if args.status else "recovery requested"
    print(f"{held.get('seconds', 0):.0f} s of muted speech: {state}")
    return 0


def _pause_events(monitor, sink):
    for event in monitor.take_events():
        state = "paused" if event.paused else "resumed"
        detail = f" ({', '.join(event.bundles)})" if event.bundles else ""
        log(f"{event.track} {state}: {event.reason}{detail} at "
            f"{datetime.fromtimestamp(event.at):%H:%M:%S}")
        sink.pause(event)


def _heartbeat(sources, said):
    """One log-file line per live source for the past minute."""
    for src in sources:
        stats = src.take_stats()
        log(f"heartbeat {src.name}: {stats['device'] / SAMPLE_RATE:.1f} s from the device, "
            f"{stats['padded'] / SAMPLE_RATE:.1f} s padded, peak {stats['peak']:.4f}, "
            f"{said.pop(src.name, 0)} utterances", file_only=True)


def expire_audio(roots, days=AUDIO_RETENTION_DAYS, now=None):
    """Delete saved track audio (*.wav) under `roots` last modified over `days` ago."""
    cutoff = (time.time() if now is None else now) - days * 86400
    removed = [path for root in roots if root.is_dir() for path in sorted(root.rglob("*.wav"))
               if path.is_file() and path.stat().st_mtime < cutoff]
    for path in removed:
        try:
            path.unlink()
            log(f"expired audio older than {days} days: {path}")
        except OSError as error:
            log(f"audio: could not expire {path}: {error}")
    return removed


def _resume_mirror(argv):
    ap = argparse.ArgumentParser(prog="hark mirror")
    ap.add_argument("--resume", action="store_true", required=True)
    ap.add_argument("local", type=Path)
    ap.add_argument("target", help="remote destination as HOST:PATH")
    ap.add_argument("--follow", action="store_true",
                    help="keep streaming a live transcript until its '# ended' footer")
    args = ap.parse_args(argv)
    host, separator, remote_path = args.target.partition(":")
    if not separator or not host or not remote_path:
        ap.error("target must be HOST:PATH")
    mirror = TranscriptMirror(args.local, host, remote_path, resume=True)
    mirror.start()
    while args.follow and mirror.failure is None and not _has_ended(args.local):
        time.sleep(1)
    return 0 if mirror.finish() else 1


def _has_ended(path):
    with open(path, "rb") as transcript:
        transcript.seek(max(0, path.stat().st_size - 4096))
        return b"# ended" in transcript.read()


def _enroll(argv):
    ap = argparse.ArgumentParser(prog="hark enroll")
    ap.add_argument("name")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--file")
    ap.add_argument("--mic")
    args = ap.parse_args(argv)
    if args.seconds <= 0:
        ap.error("--seconds must be positive")
    if not args.name or Path(args.name).name != args.name or args.name in {".", ".."}:
        ap.error("name must be a non-empty filename component")
    import numpy as np
    from .voice import Embedder

    if args.file:
        samples = load_audio(args.file)
    else:
        if not _device_capture_available():
            ap.error("microphone enrollment requires macOS; on Linux use --file")
        import sounddevice as sd

        samples = sd.rec(round(args.seconds * 16000), samplerate=16000, channels=1,
                         dtype="float32", device=_device(args.mic), blocking=True).reshape(-1)
    voice_dir = HOME / "voices"
    voice_dir.mkdir(parents=True, exist_ok=True)
    samples = samples[:round(args.seconds * 16000)]
    if samples.size < 5 * 16000:
        ap.error("enrollment audio must contain at least 5 seconds")
    vector = Embedder()(samples)
    np.save(voice_dir / f"{args.name}.npy", vector)
    import wave

    with wave.open(str(voice_dir / f"{args.name}.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    log(f"enrolled {args.name}: {len(samples) / 16000:.1f} s → {voice_dir}")


def _name_current(speaker, name, session=None):
    if not speaker.startswith("S") or not speaker[1:].isdigit():
        raise SystemExit("speaker must be a label such as S1")
    txt = session.expanduser().resolve() if session else HOME / "current.txt"
    if not txt.exists():
        raise SystemExit(f"no session at {txt}")
    txt = txt.resolve()
    if any(line.startswith("# ended") for line in txt.read_text().splitlines()):
        raise SystemExit(f"session has ended: {txt}")
    with txt.open("a") as transcript:
        transcript.write(f"# {speaker} = {name}\n")
    with txt.with_suffix(".jsonl").open("a") as records:
        record = {"wall": datetime.now().isoformat(timespec="seconds"),
                  "name": {"speaker": speaker, "as": None if name == speaker else name}}
        records.write(json.dumps(record, ensure_ascii=False) + "\n")


def _pulse_available():
    if not shutil.which("parec"):
        return False
    if os.environ.get("PULSE_SERVER"):
        return True
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return (Path(runtime) / "pulse" / "native").exists()


def _mic_source(spec):
    from . import capture

    if sys.platform == "darwin" or MicSource is not capture.MicSource:
        return MicSource(_device(spec))
    return PulseMicSource(spec)


def _device_capture_available():
    return sys.platform == "darwin" or _pulse_available()


def _owns_meeting(args, out):
    """Voice and explicit live meeting invocations own the daemon's lifecycle record."""
    return not args.file and (args.voice or args.launch is not None or (
        args.out is not None and out.is_relative_to(HOME / "meetings")))


def _default_ear():
    for module in ("mlx.core", "sherpa_onnx"):
        try:
            __import__(module)
            return "local"
        except (ImportError, OSError):
            continue
    return "gradium"


def _device(spec):
    if spec is None:
        return None
    return int(spec) if spec.isdigit() else spec


def _session_path(now, title):
    slug = f"{now:%Y-%m-%d_%H%M%S}" + (f"_{_slug(title)}" if title else "")
    return HOME / "sessions" / f"{slug}.txt"


def _slug(s):
    return "".join(c if c.isalnum() else "-" for c in s.lower()).strip("-")


def _point_current(out):
    for suffix in (".txt", ".jsonl"):
        link = HOME / f"current{suffix}"
        target = out.with_suffix(suffix)
        target.touch()
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)


if __name__ == "__main__":
    sys.exit(main())
