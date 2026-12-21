"""Every live source's raw audio, recorded continuously into a 24-hour ring on disk.

While a live hark runs, each source's drained samples (`mic`, `system`, `phone`) go to
`~/.hark/ring/<channel>/` before any mute gate, echo cancellation or system-audio pause
touches them: pausing the mic or turning system audio off changes what is transcribed live,
never what is recorded. Segments are 16 kHz mono OGG/Opus files named
`<start ms>-<pid>-<seq>.ogg`, `start ms` the wall-clock time of the segment's first sample
in Unix milliseconds. A sample's wall time is its source's padded timeline
(`Source.anchor` plus its index), the clock transcript times use. A segment's length is
its frame count, so the ring keeps no index. Directories are mode 0700 and segments 0600.

A segment closes after `segment_sec` (120 s), where the source's wall clock jumps (the
laptop slept), when `ring/.flush` appears (`hark ring recover` asks so it reads up to the
present), and when hark stops. Segments that ended more than `retention_sec` (24 h) ago are
deleted, and then the oldest until all channels fit in `max_bytes` (2 GB), at startup and
whenever a segment closes; a segment being written is never deleted, and stopping or
restarting hark keeps the ring. `HARK_RING_SEGMENT_SEC` (at least 1), `HARK_RING_RETENTION_SEC`
and `HARK_RING_MAX_BYTES` override the three; a value that isn't a positive number is
logged and the default kept. `HARK_RING=0` (or `hark --no-ring`) turns the ring off.

The ring is a by-product, like a saved WAV: an error writing it is logged once and stops
the ring for the session, never capture.

A `Timeline` reads one channel over a wall-clock window block by block, silence where
nothing was recorded, on the 16-bit grid live samples sit on; `transcribe` streams a window
through hark's models offline, mic and system echo-cancelled against each other as live,
every line at its original time. Memory stays bounded whatever the window's length.
"""

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .capture import SAMPLE_RATE, log, on_pcm16_grid, to_pcm16

SEGMENT_SEC = 120
RETENTION_SEC = 24 * 3600
MAX_BYTES = 2 * 1024 ** 3
JUMP_TOLERANCE = 0.5  # seconds a chunk may start off its segment's end before it opens a new one
FLUSH_WAIT = 0.5
BLOCK = SAMPLE_RATE // 2  # samples per block read back
NAME = re.compile(r"(\d+)-(\d+)-(\d+)\.ogg")


def ring_dir(home):
    return Path(home) / "ring"


def enabled():
    return os.environ.get("HARK_RING", "1").strip().lower() not in {"0", "off", "false", "no"}


def _private_dir(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)


def _setting(name, given, default, minimum=None):
    """A positive number from the constructor, else the environment, else the default."""
    raw = os.environ.get(name) if given is None else given
    if raw is None:
        return default
    try:
        value = float(raw)
        if not value > 0 or value == float("inf"):
            raise ValueError
    except (TypeError, ValueError):
        log(f"ring: ignoring {name}={raw!r}, not a positive number; using {default:g}")
        return default
    return max(value, minimum) if minimum else value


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
    gone = {s.path for s in removed}
    left = [s for s in every if s.path not in gone]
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
        path.chmod(0o600)

    @property
    def end(self):
        return self.start + self.samples / SAMPLE_RATE


class AudioRing:
    """The live side: one open segment per channel, fed every drained chunk."""

    def __init__(self, home, *, segment_sec=None, retention_sec=None, max_bytes=None):
        self.root = ring_dir(home)
        self.segment_sec = _setting("HARK_RING_SEGMENT_SEC", segment_sec, SEGMENT_SEC, minimum=1)
        self.retention_sec = _setting("HARK_RING_RETENTION_SEC", retention_sec, RETENTION_SEC)
        self.max_bytes = int(_setting("HARK_RING_MAX_BYTES", max_bytes, MAX_BYTES))
        self.open = {}  # channel -> _Open
        self.index = {}  # channel -> samples fed, the next sample's index on its source's timeline
        self.seq = 0
        self.ready = True
        self._guard(self._start)

    def _start(self):
        _private_dir(self.root)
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
        cuts = [(0, anchor), *((min(a, samples.size), base) for a, base in rebases), (samples.size, None)]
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
            _private_dir(directory)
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


class _Reader:
    """A segment decoded forward in requests of at least `BLOCK` frames: libsndfile decodes
    the last Opus packet differently when asked for only a few frames of it."""

    def __init__(self, at, path, samples):
        import soundfile as sf

        self.at, self.path, self.samples = at, path, samples
        self.file = sf.SoundFile(str(path))
        self.buffer, self.first = np.zeros(0, np.float32), 0  # decoded frames from `first` on

    def frames(self, lo, hi):
        if not self.first <= lo <= self.first + self.buffer.size:
            self.file.seek(lo)
            self.buffer, self.first = np.zeros(0, np.float32), lo
        while self.first + self.buffer.size < hi:
            more = self.file.read(max(BLOCK, hi - self.first - self.buffer.size), dtype="float32", always_2d=True)
            if not more.size:
                break
            self.buffer = np.concatenate((self.buffer, more[:, 0]))
        out = self.buffer[lo - self.first:hi - self.first]
        self.buffer, self.first = self.buffer[hi - self.first:], hi
        return out


class Timeline:
    """One channel over [start, end) at 16 kHz, read in order a block at a time: each sample
    at its wall-clock place, silence where nothing was recorded, on the 16-bit PCM grid.
    Where segments overlap, the later one's samples win. Only the segments a block touches
    are open, each holding at most a block or so of decoded audio."""

    def __init__(self, name, found, start, end):
        self.name = name
        self.size = round((end - start) * SAMPLE_RATE)
        self.position = 0
        # (window sample that the segment's frame 0 lands on, path, frames)
        self.pending = sorted((round((s.start - start) * SAMPLE_RATE), s.path, s.samples) for s in found
                              if s.samples and s.end > start and s.start < end)
        self.active = []

    def __bool__(self):
        return bool(self.pending or self.active)

    def read(self, count=BLOCK):
        count = max(0, min(count, self.size - self.position))
        out = np.zeros(count, np.float32)
        lo, hi = self.position, self.position + count
        while self.pending and self.pending[0][0] < hi:
            at, path, samples = self.pending.pop(0)
            if at + samples <= lo:
                continue
            try:
                self.active.append(_Reader(at, path, samples))
            except (RuntimeError, OSError) as error:
                log(f"ring: skipped unreadable {path} ({error})")
        for reader in list(self.active):
            a, b = max(lo, reader.at), min(hi, reader.at + reader.samples)
            done = reader.at + reader.samples <= hi
            try:
                if b > a:
                    data = reader.frames(a - reader.at, b - reader.at)
                    out[a - lo:a - lo + data.size] = data
            except (RuntimeError, OSError) as error:
                log(f"ring: stopped reading {reader.path} ({error})")
                done = True
            if done:
                reader.file.close()
                self.active.remove(reader)
        self.position = hi
        return on_pcm16_grid(out)

    def close(self):
        for reader in self.active:
            reader.file.close()
        self.active = []


def timelines(root, start, end, names=None):
    """{channel: Timeline} for each channel (of `names`, if given) with audio in [start, end)."""
    found = {}
    for channel in channels(root):
        if names and channel.name not in names:
            continue
        timeline = Timeline(channel.name, segments(channel), start, end)
        if timeline:
            found[channel.name] = timeline
    return found


def export_wavs(found, directory):
    """Write each timeline to `directory/<channel>.wav` (16 kHz mono 16-bit, mode 0600)."""
    import wave

    if not directory.exists():
        directory.mkdir(mode=0o700, parents=True)
    paths = []
    for name, timeline in found.items():
        path = directory / f"{name}.wav"
        path.touch(mode=0o600)
        path.chmod(0o600)
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            while timeline.position < timeline.size:
                wav.writeframes(to_pcm16(timeline.read(2 * BLOCK)).tobytes())
        timeline.close()
        paths.append(path)
    return paths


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
    """Seconds in `90m`, `2h`, `45s`, `1h30m`, or a bare number of seconds."""
    text = text.strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return float(text)
    match = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", text)
    if not text or not match or not any(match.groups()):
        raise ValueError(f"not a duration: {text!r} (e.g. 90m, 2h, 1h30m, 45s)")
    hours, minutes, seconds = (float(g or 0) for g in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def parse_time(text, now):
    """`HH:MM[:SS]` today, or yesterday when that is still to come; or ISO-8601, local unless
    it carries an offset, which is kept."""
    for form in ("%H:%M", "%H:%M:%S"):
        try:
            clock = datetime.strptime(text, form).time()
        except ValueError:
            continue
        at = datetime.combine(now.date(), clock)
        return at - timedelta(days=1) if at > now else at
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"not a time: {text!r} (e.g. 08:58, 08:58:30, 2026-12-01T08:58)") from None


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
    if last.timestamp() <= first.timestamp():
        raise ValueError(f"the window ends ({last:%Y-%m-%d %H:%M:%S}) before it starts ({first:%Y-%m-%d %H:%M:%S})")
    return first.timestamp(), last.timestamp()


def transcribe(found, start, out, *, home, ear="local", language=None, external_ear=False, cancel_echo=True):
    """Stream timelines through hark's models into `out` as a live session would; returns the utterances."""
    import threading

    from .cli import SpeakerSlots, _emit
    from .live_voice import VoiceTrack, load_refiner
    from .masking import MaskPolicy
    from .transcript import Sink, Track, flush_tracks, load_models, numbered

    order = {"mic": 0, "phone": 1, "system": 2}
    names = sorted(found, key=lambda name: (order.get(name, 3), name))
    size = next(iter(found.values())).size
    call = "mic" in found and "system" in found
    aec = None
    if call and cancel_echo:
        from .aec import EchoCanceller

        aec = EchoCanceller(system_offset=0, report=log)
    voices_dir = Path(home) / "voices"
    voices = {path.stem: np.load(path) for path in voices_dir.glob("*.npy")} if voices_dir.is_dir() else {}
    stop = threading.Event()
    diar = None
    if ear == "gradium":
        from . import gradium

        key = gradium.api_key()
        tracks = [gradium.GradiumTrack(name, key=key, language=language, realtime=False, voices=voices)
                  for name in names]
        for track in tracks:
            track.start(stop=stop)
    else:
        asr, diar = load_models("low")
        if diar is not None and hasattr(diar, "voices"):
            diar.voices = voices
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

        # Never name a system-audio speaker `me`, as live.
        matcher_kwargs = {"name_tracks": {"me": {"mic"}} if "system" in found else None}
        if (embedder := getattr(diar, "embedder", None)) is not None:
            matcher_kwargs["embedder"] = embedder
        matcher = VoiceMatcher(voices, sink, **matcher_kwargs)
    deduper = None
    if call:
        from .dedupe import EchoDeduper

        deduper = EchoDeduper(report=log)
    slots = SpeakerSlots() if "system" in found else None
    by_name, failed, said = {track.name: track for track in tracks}, set(), []

    def emit(utterances, now, final=False):
        for u in deduper.feed(utterances, now, final=final) if deduper else utterances:
            _emit(u, sink, matcher, by_name, failed, slots)
            said.append(u)

    try:
        position = 0
        while position < size:
            block = {name: timeline.read(BLOCK) for name, timeline in found.items()}
            if aec:
                block["mic"] = aec.feed(block["mic"], block["system"])
            position += BLOCK
            for track in tracks:
                track.feed(block[track.name])
            emit(flush_tracks(tracks), start + min(position, size) / SAMPLE_RATE)
            if ear == "gradium":
                for track in tracks:
                    track.check()
        final = []
        for track in tracks:
            rest = aec.feed(final=True) if aec and track.name == "mic" else np.zeros(0, np.float32)
            track.feed(rest, final=True)
            final.extend(flush_tracks([track], force=True))
        emit(sorted(final, key=lambda u: u.wall_span[0]), end, final=True)
    finally:
        for timeline in found.values():
            timeline.close()
        if ear == "gradium":
            for track in tracks:
                track.close()
        sink.close(f"recovered {datetime.now():%H:%M:%S}: {len(said)} utterances")
    return said


def _fresh(path):
    """`path`, or `<stem>_2`, `<stem>_3`… beside it when a transcript is already there."""
    n = 1
    candidate = path
    while candidate.exists() or candidate.with_suffix(".jsonl").exists():
        n += 1
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
    return candidate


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
    take.add_argument("-o", "--out", type=Path,
                      help="transcript path (default: a new ~/.hark/sessions/<start>_recovered.txt)")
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
    names = None
    if args.channels is not None:
        names = [name.strip() for name in args.channels.split(",")]
        known = {channel.name for channel in channels(root)}
        if not all(names):
            ap.error("--channels has an empty name")
        if unknown := [name for name in names if name not in known]:
            ap.error(f"no channel {', '.join(unknown)} in the ring (it has: {', '.join(sorted(known)) or 'none'})")
    if root.is_dir() and end > now.timestamp() - SEGMENT_SEC:
        request_flush(root)
    found = timelines(root, start, end, names)
    span = f"{datetime.fromtimestamp(start):%Y-%m-%d %H:%M:%S}–{datetime.fromtimestamp(end):%H:%M:%S}"
    if not found:
        print(f"no audio in the ring for {span}" + (f" on {args.channels}" if names else ""))
        return 1
    if args.export_wav:
        for path in export_wavs(found, args.export_wav):
            print(path)
        return 0
    from .cli import _default_ear, _session_path

    out = (args.out.with_suffix(".txt").expanduser().resolve() if args.out
           else _fresh(_session_path(datetime.fromtimestamp(start), "recovered")))
    log(f"recovering {', '.join(found)} {span} → {out}")
    said = transcribe(found, start, out, home=home, ear=args.ear or _default_ear(), language=args.lang,
                      external_ear=args.external_ear, cancel_echo=args.aec)
    print(f"{len(said)} utterances → {out}")
    return 0


def _hours(seconds):
    h, rest = divmod(round(seconds), 3600)
    return f"{h}h{rest // 60:02d}m" if h else f"{rest // 60}m{rest % 60:02d}s"
