"""Local CPU streaming ASR and batch refiner via sherpa-onnx (Linux/non-MLX).

Streaming uses Nemotron 3.5 ASR Streaming 0.6B int8 (560 ms chunks), matching the
MLX Nemotron session contract `VoiceTrack` expects (`preprocessor_config.hop_length`,
`create_speaker_streaming_session`, `_mel_offset`, `feed`). Final utterance
refinement uses Parakeet TDT 0.6B v3 int8 when no operator `~/.hark/voice_ear.py`
is configured.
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


class OnnxStreamingSession:
    """Adapter presenting sherpa-onnx OnlineRecognizer as a hark streaming session."""

    def __init__(self, recognizer, *, language: str | None = None):
        self.recognizer = recognizer
        self.stream = recognizer.create_stream()
        lang = _normalize_language(language)
        if lang and hasattr(self.stream, "set_option"):
            self.stream.set_option("language", lang)
        self._mel_offset = 0
        self._sample_rem = 0
        self._emitted = 0

    def feed(self, samples, final: bool = False):
        array = np.asarray(samples, dtype=np.float32).reshape(-1)
        if array.size:
            self.stream.accept_waveform(SAMPLE_RATE, array)
            total = self._sample_rem + int(array.size)
            self._mel_offset += total // HOP_LENGTH
            self._sample_rem = total % HOP_LENGTH
        if final:
            # Flush the streaming encoder's right-context lookahead before EOF.
            self.stream.accept_waveform(SAMPLE_RATE, np.zeros(SAMPLE_RATE, dtype=np.float32))
            self.stream.input_finished()
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        result = self.recognizer.get_result_all(self.stream)
        tokens = result.tokens[self._emitted:]
        times = result.timestamps[self._emitted:]
        if not tokens:
            return []
        self._emitted = len(result.tokens)
        base = float(getattr(result, "start_time", 0.0) or 0.0)
        emitted = []
        for idx, text in enumerate(tokens):
            start = base + float(times[idx]) if idx < len(times) else self._mel_offset * HOP_LENGTH / SAMPLE_RATE
            end = (base + float(times[idx + 1])) if idx + 1 < len(times) else start + TOKEN_DURATION
            if end <= start:
                end = start + TOKEN_DURATION
            emitted.append(SimpleNamespace(text=text, start=start, end=end))
        return [SimpleNamespace(speaker="speaker_0", tokens=emitted)]


class OnnxAsr:
    """Drop-in local ASR object for Track and VoiceTrack on CPU."""

    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.preprocessor_config = SimpleNamespace(hop_length=HOP_LENGTH)

    def create_speaker_streaming_session(self, _diar=None, language: str | None = None):
        return OnnxStreamingSession(self.recognizer, language=language)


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
    return OnnxAsr(recognizer), None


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
