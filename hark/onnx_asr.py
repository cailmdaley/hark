"""Local CPU streaming ASR, speaker diarization, and batch refiner via sherpa-onnx.

Streaming ASR uses Nemotron 3.5 ASR Streaming 0.6B int8 (560 ms chunks), matching
the MLX Nemotron session contract `VoiceTrack` expects (`preprocessor_config.hop_length`,
`create_speaker_streaming_session`, `_mel_offset`, `feed`). Speaker diarization
groups speech bursts via WeSpeaker ResNet34-LM ONNX embeddings (`hark.voice.OnlineCluster`).
Final utterance refinement uses Parakeet TDT 0.6B v3 int8 when no operator
`~/.hark/voice_ear.py` is configured.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tarfile
import tempfile
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np

from .capture import SAMPLE_RATE, log

HOP_LENGTH = 160  # 10 ms at 16 kHz
TOKEN_DURATION = 0.08
STREAMING_MODEL = "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11"
REFINER_MODEL = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
RELEASE_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"


def models_dir() -> Path:
    return Path(os.environ.get("HARK_MODELS_DIR", Path.home() / ".cache/hark/models")).expanduser()


def _num_threads() -> int:
    raw = os.environ.get("HARK_ONNX_THREADS")
    if raw and raw.isdigit() and int(raw) > 0:
        return int(raw)
    return 2


def _normalize_language(language: str | None) -> str | None:
    if not language:
        return None
    code = language.strip().lower()
    if not code or code == "auto":
        return None
    return code.split("-", 1)[0].split("_", 1)[0]


def ensure_model(name: str, root: Path | None = None) -> Path:
    """Return the cached model directory, downloading and extracting it if absent."""
    base = root if root is not None else models_dir()
    target = base / name
    if (target / "tokens.txt").is_file():
        return target
    base.mkdir(parents=True, exist_ok=True)
    url = f"{RELEASE_BASE}/{name}.tar.bz2"
    log(f"downloading {name}…")
    archive_fd, archive_name = tempfile.mkstemp(prefix=f".{name}-", suffix=".tar.bz2", dir=base)
    archive_path = Path(archive_name)
    extract_dir = Path(tempfile.mkdtemp(prefix=f".{name}-extract-", dir=base))
    try:
        with os.fdopen(archive_fd, "wb") as out, urlopen(url, timeout=300) as resp:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        with tarfile.open(archive_path, "r:bz2") as tar:
            tar.extractall(extract_dir, filter="data")
        extracted = extract_dir / name
        if not (extracted / "tokens.txt").is_file():
            raise RuntimeError(f"unexpected archive layout for {name}")
        if not (target / "tokens.txt").is_file():
            os.replace(extracted, target)
    finally:
        archive_path.unlink(missing_ok=True)
        shutil.rmtree(extract_dir, ignore_errors=True)
    return target


class OnnxDiarizer:
    """CPU speaker diarizer backed by WeSpeaker ResNet34-LM ONNX embeddings."""

    onnx = True

    def __init__(
        self,
        embedder=None,
        *,
        threshold: float = 0.55,
        minimum_duration: float = 0.8,
        burst_target: float = 1.5,
        gap_split: float = 0.4,
        recheck_interval: float = 2.0,
        voices: dict | None = None,
    ):
        if embedder is None:
            from .voice import Embedder

            embedder = Embedder()
        self.embedder = embedder
        self.threshold = threshold
        self.minimum_duration = minimum_duration
        self.burst_target = burst_target
        self.gap_split = gap_split
        self.recheck_interval = recheck_interval
        self.voices = dict(voices) if voices else {}


class OnnxStreamingSession:
    """Adapter presenting sherpa-onnx OnlineRecognizer as a hark streaming session."""

    def __init__(self, recognizer, *, diar: OnnxDiarizer | None = None, language: str | None = None):
        self.recognizer = recognizer
        self.stream = recognizer.create_stream()
        lang = _normalize_language(language)
        if lang and hasattr(self.stream, "set_option"):
            self.stream.set_option("language", lang)
        self._mel_offset = 0
        self._sample_rem = 0
        self._emitted = 0
        self._diar = diar
        self._audio = None
        if diar is not None:
            from .voice import AudioBuffer, OnlineCluster

            self._audio = AudioBuffer(seconds=30)
            self._stream_samples = 0
            self._cluster = OnlineCluster(
                embedder=diar.embedder,
                threshold=diar.threshold,
                minimum_duration=diar.minimum_duration,
                voices=diar.voices,
            )
            self._speaker = "speaker_0"
            self._burst: list = []
            self._burst_classified = False
            self._last_token_end: float | None = None
            self._last_classify_end = 0.0

    @staticmethod
    def _append_delta(deltas: list, speaker: str, tokens: list):
        if not tokens:
            return
        if deltas and deltas[-1].speaker == speaker:
            deltas[-1].tokens.extend(tokens)
        else:
            deltas.append(SimpleNamespace(speaker=speaker, tokens=list(tokens)))

    def _classify(self, start: float, end: float) -> str:
        clip = self._audio.slice(start, end)
        slot = self._cluster.assign(clip)
        return f"speaker_{int(slot[1:]) - 1}"

    def _flush_burst(self, deltas: list, *, ongoing: bool):
        if not self._burst:
            return
        start = self._burst[0].start
        end = self._burst[-1].end
        self._speaker = self._classify(start, min(end, start + 3.0))
        self._append_delta(deltas, self._speaker, self._burst)
        self._burst = []
        self._burst_classified = ongoing
        if ongoing:
            self._last_classify_end = end

    def feed(self, samples, final: bool = False):
        array = np.asarray(samples, dtype=np.float32).reshape(-1)
        if array.size:
            if self._audio is not None:
                self._audio.append(self._stream_samples / SAMPLE_RATE, array)
                self._stream_samples += int(array.size)
            self.stream.accept_waveform(SAMPLE_RATE, array)
            total = self._sample_rem + int(array.size)
            self._mel_offset += total // HOP_LENGTH
            self._sample_rem = total % HOP_LENGTH
        if final:
            # Flush the streaming encoder's right-context lookahead before EOF.
            self.stream.accept_waveform(SAMPLE_RATE, np.zeros(SAMPLE_RATE, dtype=np.float32))
            self.stream.input_finished()
        decoded = False
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
            decoded = True
        result = self.recognizer.get_result_all(self.stream)
        tokens = result.tokens[self._emitted:]
        times = result.timestamps[self._emitted:]
        emitted = []
        if tokens:
            self._emitted = len(result.tokens)
            base = float(getattr(result, "start_time", 0.0) or 0.0)
            for idx, text in enumerate(tokens):
                start = base + float(times[idx]) if idx < len(times) else self._mel_offset * HOP_LENGTH / SAMPLE_RATE
                end = (base + float(times[idx + 1])) if idx + 1 < len(times) else start + TOKEN_DURATION
                if end <= start:
                    end = start + TOKEN_DURATION
                emitted.append(SimpleNamespace(text=text, start=start, end=end))
        if self._diar is None:
            return [SimpleNamespace(speaker="speaker_0", tokens=emitted)] if emitted else []
        deltas: list = []
        for tok in emitted:
            if self._last_token_end is not None and tok.start - self._last_token_end >= self._diar.gap_split:
                self._flush_burst(deltas, ongoing=False)
                self._burst_classified = False
            if not self._burst_classified:
                self._burst.append(tok)
                if tok.end - self._burst[0].start >= self._diar.burst_target:
                    self._flush_burst(deltas, ongoing=True)
            else:
                if tok.end - self._last_classify_end >= self._diar.recheck_interval:
                    window = max(self._diar.recheck_interval, self._diar.minimum_duration)
                    self._speaker = self._classify(max(0.0, tok.end - window), tok.end)
                    self._last_classify_end = tok.end
                self._append_delta(deltas, self._speaker, [tok])
            self._last_token_end = tok.end if self._last_token_end is None else max(self._last_token_end, tok.end)
        stream_time = self._stream_samples / SAMPLE_RATE
        silent_decode = decoded and not emitted
        # Nemotron runs on 560 ms chunks, so between decodes stream_time can outrun
        # the latest token by ~1 s during continuous speech. Wait for a silent decode
        # past gap_split (or a full chunk + gap_split when decoding is inactive).
        if final:
            self._flush_burst(deltas, ongoing=False)
            self._burst_classified = False
        elif self._burst:
            quiet = stream_time - self._burst[-1].end
            if (silent_decode and quiet >= self._diar.gap_split) or quiet >= self._diar.gap_split + 0.8:
                self._flush_burst(deltas, ongoing=False)
        elif self._burst_classified and self._last_token_end is not None:
            quiet = stream_time - self._last_token_end
            if (silent_decode and quiet >= self._diar.gap_split) or quiet >= self._diar.gap_split + 0.8:
                self._burst_classified = False
        return deltas


class OnnxAsr:
    """Drop-in local ASR object for Track and VoiceTrack on CPU."""

    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.preprocessor_config = SimpleNamespace(hop_length=HOP_LENGTH)

    def create_speaker_streaming_session(self, diar=None, language: str | None = None):
        return OnnxStreamingSession(self.recognizer, diar=diar, language=language)


class ParakeetRefiner:
    """Offline Parakeet TDT 0.6B v3 int8 refiner for completed speech runs."""

    def __init__(self, recognizer):
        self.recognizer = recognizer

    def __call__(self, samples) -> str:
        array = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not array.size:
            return ""
        stream = self.recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, array)
        self.recognizer.decode_stream(stream)
        return stream.result.text.strip()


def load_onnx_models(root: Path | None = None):
    import sherpa_onnx

    model_dir = ensure_model(STREAMING_MODEL, root=root)
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(model_dir / "tokens.txt"),
        encoder=str(model_dir / "encoder.int8.onnx"),
        decoder=str(model_dir / "decoder.int8.onnx"),
        joiner=str(model_dir / "joiner.int8.onnx"),
        num_threads=_num_threads(),
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
    )
    diar = OnnxDiarizer()
    diar.embedder(np.zeros(SAMPLE_RATE, dtype=np.float32))
    return OnnxAsr(recognizer), diar


def load_local_refiner(language: str | None = None, root: Path | None = None):
    del language  # Parakeet v3 handles 25 European languages automatically.
    import sherpa_onnx

    model_dir = ensure_model(REFINER_MODEL, root=root)
    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        tokens=str(model_dir / "tokens.txt"),
        encoder=str(model_dir / "encoder.int8.onnx"),
        decoder=str(model_dir / "decoder.int8.onnx"),
        joiner=str(model_dir / "joiner.int8.onnx"),
        model_type="nemo_transducer",
        num_threads=_num_threads(),
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
    )
    return ParakeetRefiner(recognizer)
