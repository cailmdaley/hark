"""Every live source's raw audio, recorded continuously into a 24-hour ring on disk.

While a live hark runs, each source's drained samples (`mic`, `system`, `phone`) go to
`~/.hark/ring/<channel>/` before any mute gate, echo cancellation or system-audio pause
touches them: pausing the mic or turning system audio off changes what is transcribed live,
never what is recorded. Segments are 16 kHz mono OGG/Opus files named
`<start ms>-<pid>-<seq>.ogg`, `start ms` the wall-clock time of the segment's first sample
in Unix milliseconds. A sample's wall time is its source's padded timeline
(`Source.anchor` plus its index), the clock transcript times use. A segment's length is
its frame count, so the ring keeps no index.

A segment closes after `segment_sec` (120 s), where the source's wall clock jumps (the
laptop slept), when `ring/.flush` appears (`hark ring recover` asks so it reads up to the
present), and when hark stops. Segments that ended more than `retention_sec` (24 h) ago are
deleted, and then the oldest until all channels fit in `max_bytes` (2 GB), at startup and
whenever a segment closes; a segment being written is never deleted, and stopping or
restarting hark keeps the ring. `HARK_RING_SEGMENT_SEC`, `HARK_RING_RETENTION_SEC` and
`HARK_RING_MAX_BYTES` override the three.

The ring is a by-product, like a saved WAV: an error writing it is logged once and stops
the ring for the session, never capture.

`extract` lays a wall-clock window of each channel onto one sample-aligned array, silence
where nothing was recorded; `transcribe` runs the window through hark's models offline,
mic and system echo-cancelled against each other as live, every line at its original time.
"""

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .capture import SAMPLE_RATE, log, to_pcm16

SEGMENT_SEC = 120
RETENTION_SEC = 24 * 3600
MAX_BYTES = 2 * 1024 ** 3
JUMP_TOLERANCE = 0.5  # seconds a chunk may start off its segment's end before it opens a new one
FLUSH_WAIT = 0.5
NAME = re.compile(r"(\d+)-(\d+)-(\d+)\.ogg")


def ring_dir(home):
    return Path(home) / "ring"


@dataclass
class Segment:
    path: Path
    start: float  # wall-clock time of the first sample, Unix seconds
    samples: int
    bytes: int
    modified: float

    @property
    def end(self):
        return self.start + self.samples / SAMPLE_RATE if self.samples else self.modified


def segments(channel_dir):
    """A channel's segments, oldest first; one hark cannot read (a crash mid-page) has no samples."""
    import soundfile as sf

    found = []
    for path in Path(channel_dir).glob("*.ogg"):
        if not (match := NAME.fullmatch(path.name)):
            continue
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        try:
            samples = sf.info(str(path)).frames
        except (RuntimeError, OSError):
            samples = 0
        found.append(Segment(path, int(match[1]) / 1000, samples, stat.st_size, stat.st_mtime))
    return sorted(found, key=lambda s: (s.start, s.path.name))


def channels(root):
    root = Path(root)
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")) if root.is_dir() else []


def prune(root, now, retention_sec=RETENTION_SEC, max_bytes=MAX_BYTES, keep=()):
    """Delete segments that ended before the window, then the oldest above `max_bytes`; never `keep`."""
    keep = set(keep)
    every = sorted((s for channel in channels(root) for s in segments(channel)), key=lambda s: s.start)
    removed = [s for s in every if s.end < now - retention_sec and s.path not in keep]
    left = [s for s in every if s not in removed]
    total = sum(s.bytes for s in left)
    for s in left:
        if total <= max_bytes:
            break
        if s.path not in keep:
            removed.append(s)
            total -= s.bytes
    for s in removed:
        s.path.unlink(missing_ok=True)
    return removed


class _Open:
    def __init__(self, path, start):
        import soundfile as sf

        self.path, self.start, self.samples = path, start, 0
        self.file = sf.SoundFile(str(path), mode="w", samplerate=SAMPLE_RATE, channels=1,
                                 format="OGG", subtype="OPUS")

    @property
    def end(self):
        return self.start + self.samples / SAMPLE_RATE


class AudioRing:
    """The live side: one open segment per channel, fed every drained chunk."""

    def __init__(self, home, *, segment_sec=None, retention_sec=None, max_bytes=None):
        env = os.environ.get
        self.root = ring_dir(home)
        self.segment_sec = segment_sec or float(env("HARK_RING_SEGMENT_SEC", SEGMENT_SEC))
        self.retention_sec = retention_sec or float(env("HARK_RING_RETENTION_SEC", RETENTION_SEC))
        self.max_bytes = max_bytes or int(env("HARK_RING_MAX_BYTES", MAX_BYTES))
        self.open = {}  # channel -> _Open
        self.index = {}  # channel -> samples fed, the next sample's index on its source's timeline
        self.seq = 0
        self.ready = True
        self._guard(self._start)

    def _start(self):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._prune()

    def _guard(self, call, *args):
        if not self.ready:
            return
        try:
            call(*args)
        except Exception as error:  # noqa: BLE001 — the ring never stops capture
            try:
                log(f"ring: stopped recording ({error})")
            except OSError:
                pass
            self.ready = False
            for segment in self.open.values():
                try:
                    segment.file.close()
                except Exception:  # noqa: BLE001
                    pass
            self.open = {}

    def feed(self, channel, samples, anchor, rebases=()):
        """Record a drained chunk of a source whose timeline was at `anchor` before the drain;
        `rebases` are the (offset in the chunk, new anchor) where the drain skipped wall time."""
        index = self.index.get(channel, 0)
        self.index[channel] = index + samples.size
        cuts = [(0, anchor), *rebases, (samples.size, None)]
        for (a, base), (b, _) in zip(cuts, cuts[1:]):
            if b > a:
                self._guard(self._write, channel, samples[a:b], base + (index + a) / SAMPLE_RATE)

    def _write(self, channel, samples, wall):
        segment = self.open.get(channel)
        if segment and (abs(wall - segment.end) > JUMP_TOLERANCE
                        or segment.samples >= self.segment_sec * SAMPLE_RATE):
            self._close(channel)
            self._prune()
            segment = None
        if segment is None:
            directory = self.root / channel
            directory.mkdir(mode=0o700, exist_ok=True)
            self.seq += 1
            path = directory / f"{round(wall * 1000)}-{os.getpid()}-{self.seq}.ogg"
            segment = self.open[channel] = _Open(path, wall)
        segment.file.write(samples)
        segment.samples += samples.size

    def _close(self, channel):
        self.open.pop(channel).file.close()

    def _prune(self):
        prune(self.root, time.time(), self.retention_sec, self.max_bytes,
              keep={segment.path for segment in self.open.values()})

    def _close_all(self):
        for channel in list(self.open):
            self._close(channel)

    def poll(self):
        """Close every open segment when a reader asks, so it reads up to the present."""
        flush = self.root / ".flush"
        if self.ready and flush.exists():
            self._guard(self._close_all)
            flush.unlink(missing_ok=True)

    def close(self):
        self._guard(self._close_all)


def request_flush(root, wait=FLUSH_WAIT):
    """Ask a live hark to close its open segments; a request nobody takes up is removed."""
    flush = Path(root) / ".flush"
    flush.touch()
    deadline = time.monotonic() + wait
    while flush.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    flush.unlink(missing_ok=True)


def extract(root, start, end, names=None):
    """{channel: float32 samples over [start, end)} for each channel with audio there."""
    import soundfile as sf

    size = round((end - start) * SAMPLE_RATE)
    out = {}
    for channel in channels(root):
        if names and channel.name not in names:
            continue
        audio = None
        for segment in segments(channel):
            if not segment.samples or segment.end <= start or segment.start >= end:
                continue
            try:
                data, _ = sf.read(str(segment.path), dtype="float32", always_2d=True)
            except (RuntimeError, OSError) as error:
                log(f"ring: skipped unreadable {segment.path} ({error})")
                continue
            data = data[:, 0]
            at = round((segment.start - start) * SAMPLE_RATE)
            skip = max(0, -at)
            at = max(0, at)
            count = min(data.size - skip, size - at)
            if count <= 0:
                continue
            if audio is None:
                audio = np.zeros(size, np.float32)
            audio[at:at + count] = data[skip:skip + count]
        if audio is not None:
            out[channel.name] = audio
    return out


def write_wav(path, samples):
    import wave

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(to_pcm16(samples).tobytes())


def status(root):
    """Per channel: segments, the span they cover, seconds recorded and bytes on disk."""
    report = {"root": str(root), "channels": {}, "seconds": 0.0, "bytes": 0}
    for channel in channels(root):
        found = segments(channel)
        if not found:
            continue
        seconds = sum(s.samples for s in found) / SAMPLE_RATE
        size = sum(s.bytes for s in found)
        report["channels"][channel.name] = {
            "segments": len(found),
            "from": datetime.fromtimestamp(found[0].start).astimezone().isoformat(timespec="seconds"),
            "to": datetime.fromtimestamp(max(s.end for s in found)).astimezone().isoformat(timespec="seconds"),
            "seconds": round(seconds, 1), "bytes": size}
        report["seconds"] = round(report["seconds"] + seconds, 1)
        report["bytes"] += size
    return report


def parse_duration(text):
    """Seconds in `90m`, `2h`, `45s`, `1h30m` or a bare number of seconds."""
    match = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s?)?", text.strip())
    if not text.strip() or not match or not any(match.groups()):
        raise ValueError(f"not a duration: {text!r} (e.g. 90m, 2h, 1h30m, 45s)")
    hours, minutes, seconds = (float(g or 0) for g in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def parse_time(text, now):
    """`HH:MM[:SS]` today, or yesterday when that is still to come; or ISO-8601, local unless zoned."""
    for form in ("%H:%M", "%H:%M:%S"):
        try:
            clock = datetime.strptime(text, form).time()
        except ValueError:
            continue
        at = datetime.combine(now.date(), clock)
        return at - timedelta(days=1) if at > now else at
    try:
        at = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"not a time: {text!r} (e.g. 08:58, 08:58:30, 2026-12-01T08:58)") from None
    return at.astimezone().replace(tzinfo=None) if at.tzinfo else at


def window(now, since=None, start=None, end=None):
    """(start, end) in Unix seconds from `--since`, or `--from` and `--to` (default: now)."""
    if since is not None:
        if start or end:
            raise ValueError("--since can't be combined with --from or --to")
        return now.timestamp() - parse_duration(since), now.timestamp()
    if start is None:
        raise ValueError("give --since or --from")
    first = parse_time(start, now)
    last = parse_time(end, now) if end else now
    if last <= first:
        raise ValueError(f"the window ends ({last:%Y-%m-%d %H:%M:%S}) before it starts ({first:%Y-%m-%d %H:%M:%S})")
    return first.timestamp(), last.timestamp()


def transcribe(audio, start, out, *, home, ear="local", language=None, external_ear=False, cancel_echo=True):
    """Transcribe extracted channels into `out` as hark would have live; returns the utterances."""
    import threading

    from .cli import SpeakerSlots, _emit
    from .live_voice import VoiceTrack, load_refiner
    from .masking import MaskPolicy
    from .transcript import Sink, Track, flush_tracks, load_models, numbered

    order = {"mic": 0, "phone": 1, "system": 2}
    names = sorted(audio, key=lambda name: (order.get(name, 3), name))
    size = next(iter(audio.values())).size
    call = "mic" in audio and "system" in audio
    if call and cancel_echo:
        from .aec import EchoCanceller

        aec, cleaned = EchoCanceller(system_offset=0, report=log), []
        for i in range(0, size, SAMPLE_RATE // 2):
            cleaned.append(aec.feed(audio["mic"][i:i + SAMPLE_RATE // 2], audio["system"][i:i + SAMPLE_RATE // 2]))
        cleaned.append(aec.feed(final=True))
        audio = {**audio, "mic": np.concatenate(cleaned)}
    voices_dir = Path(home) / "voices"
    voices = {path.stem: np.load(path) for path in voices_dir.glob("*.npy")} if voices_dir.is_dir() else {}
    stop = threading.Event()
    if ear == "gradium":
        from . import gradium

        key = gradium.api_key()
        tracks = [gradium.GradiumTrack(name, key=key, language=language, realtime=False, voices=voices)
                  for name in names]
        for track in tracks:
            track.start(stop=stop)
    else:
        asr, diar = load_models("low")
        refiner = load_refiner(language=language) if external_ear else None
        mask = MaskPolicy.parse("exclusive")
        shared = dict(speaker_label=numbered, language=language, mask=mask)
        tracks = [VoiceTrack(name, asr, diar, refiner=refiner, report=log, **shared) if refiner
                  else Track(name, asr, diar, gap=3.0, **shared) for name in names]
        if not voices:
            for track in tracks:
                if not isinstance(track, VoiceTrack):
                    track.audio = None
    t0 = datetime.fromtimestamp(start).astimezone()
    for track in tracks:
        track.t0 = t0
    out.parent.mkdir(parents=True, exist_ok=True)
    end = start + size / SAMPLE_RATE
    sink = Sink(out, f"hark {t0:%Y-%m-%d %H:%M} — recovered {', '.join(names)} "
                     f"{t0:%H:%M:%S}–{datetime.fromtimestamp(end):%H:%M:%S} from the ring")
    matcher = None
    if voices:
        from .voice import VoiceMatcher

        matcher = VoiceMatcher(voices, sink, name_tracks={"me": {"mic"}} if call else None)
    deduper = None
    if call:
        from .dedupe import EchoDeduper

        deduper = EchoDeduper(report=log)
    slots = SpeakerSlots() if "system" in audio else None
    by_name, failed, said = {track.name: track for track in tracks}, set(), []

    def emit(utterances, now, final=False):
        for u in deduper.feed(utterances, now, final=final) if deduper else utterances:
            _emit(u, sink, matcher, by_name, failed, slots)
            said.append(u)

    try:
        step = SAMPLE_RATE // 2
        for i in range(0, size, step):
            for track in tracks:
                track.feed(audio[track.name][i:i + step])
            emit(flush_tracks(tracks), start + min(i + step, size) / SAMPLE_RATE)
            if ear == "gradium":
                for track in tracks:
                    track.check()
        final = []
        for track in tracks:
            track.feed(np.zeros(0, np.float32), final=True)
            final.extend(flush_tracks([track], force=True))
        emit(sorted(final, key=lambda u: u.wall_span[0]), end, final=True)
    finally:
        if ear == "gradium":
            for track in tracks:
                track.close()
        sink.close(f"recovered {datetime.now():%H:%M:%S}: {len(said)} utterances")
    return said


def main(argv, home):
    import argparse

    ap = argparse.ArgumentParser(prog="hark ring", description=(
        "The 24-hour ring of every live source's raw audio: what it holds, and any window of it "
        "transcribed offline without touching a live session."))
    sub = ap.add_subparsers(dest="command", required=True)
    show = sub.add_parser("status", help="channels, the span each covers, and their size on disk")
    show.add_argument("--json", action="store_true")
    take = sub.add_parser("recover", help="transcribe (or export) a window of the ring")
    take.add_argument("--since", help="the last DURATION up to now, e.g. 90m, 2h, 1h30m")
    take.add_argument("--from", dest="start", help="HH:MM[:SS] (the last such time) or ISO-8601")
    take.add_argument("--to", dest="end", help="HH:MM[:SS] or ISO-8601 (default: now)")
    take.add_argument("--channels", help="comma-separated, e.g. mic,system (default: every channel with audio)")
    take.add_argument("-o", "--out", type=Path, help="transcript path (default: ~/.hark/sessions/<start>_recovered.txt)")
    take.add_argument("--ear", choices=["local", "gradium"], help="ASR backend (default: as live)")
    take.add_argument("--lang", default=None)
    take.add_argument("--external-ear", action="store_true", help="final words from the configured external ear")
    take.add_argument("--no-aec", dest="aec", action="store_false", help="don't cancel system audio's echo in the mic")
    take.add_argument("--export-wav", type=Path, metavar="DIR",
                      help="write DIR/<channel>.wav (16 kHz mono 16-bit) instead of transcribing")
    args = ap.parse_args(argv)
    root = ring_dir(home)
    if args.command == "status":
        report = status(root)
        if args.json:
            print(json.dumps(report, indent=2))
            return 0
        if not report["channels"]:
            print(f"the ring at {root} is empty")
            return 0
        for name, row in report["channels"].items():
            print(f"{name:<8} {row['segments']:>4} segments  {row['from'][:19].replace('T', ' ')} → "
                  f"{row['to'][:19].replace('T', ' ')}  {_hours(row['seconds'])} recorded  {row['bytes'] / 1e6:.1f} MB")
        print(f"{'total':<8} {_hours(report['seconds'])} recorded  {report['bytes'] / 1e6:.1f} MB in {root}")
        return 0
    now = datetime.now()
    try:
        start, end = window(now, args.since, args.start, args.end)
    except ValueError as error:
        ap.error(str(error))
    if root.is_dir() and end > now.timestamp() - SEGMENT_SEC:
        request_flush(root)
    names = {name.strip() for name in args.channels.split(",") if name.strip()} if args.channels else None
    audio = extract(root, start, end, names)
    span = f"{datetime.fromtimestamp(start):%Y-%m-%d %H:%M:%S}–{datetime.fromtimestamp(end):%H:%M:%S}"
    if not audio:
        print(f"no audio in the ring for {span}" + (f" on {args.channels}" if names else ""))
        return 1
    if args.export_wav:
        args.export_wav.mkdir(parents=True, exist_ok=True)
        for name, samples in audio.items():
            write_wav(args.export_wav / f"{name}.wav", samples)
            print(args.export_wav / f"{name}.wav")
        return 0
    from .cli import _default_ear, _session_path

    out = (args.out.with_suffix(".txt").expanduser().resolve() if args.out
           else _session_path(datetime.fromtimestamp(start), "recovered"))
    log(f"recovering {', '.join(audio)} {span} → {out}")
    said = transcribe(audio, start, out, home=home, ear=args.ear or _default_ear(), language=args.lang,
                      external_ear=args.external_ear, cancel_echo=args.aec)
    print(f"{len(said)} utterances → {out}")
    return 0


def _hours(seconds):
    h, rest = divmod(round(seconds), 3600)
    return f"{h}h{rest // 60:02d}m" if h else f"{rest // 60}m{rest % 60:02d}s"
