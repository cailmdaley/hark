# hark

Live meeting and continuous-voice transcription that streams speaker-labelled lines to append-only plain-text and JSONL files. See `README.md` for overview and `docs/format.md`, `docs/how-it-works.md`, and `docs/usage.md` for contracts.

## Platform split

- **macOS (Apple Silicon):** local meeting and voice ASR/diarization runs through pinned `mlx-audio` (`Nemotron-3-Diarization` + `nemotron-3.5-asr-streaming-0.6b`), mic capture uses `sounddevice`, and desktop system audio uses the Swift Core Audio tap (`bin/audiotee`, built by `scripts/build-audiotee.sh`).
- **Linux:** local voice ASR/refinement uses `sherpa-onnx` (`hark/onnx_asr.py`: Nemotron 3.5 streaming int8 + Parakeet TDT v3 int8) with PulseAudio/PipeWire capture (`parec`); cloud meeting recognition uses the Gradium ear (`hark/gradium.py`) with CPU WeSpeaker embeddings.
- Keep `mlx_audio` and `sounddevice` imports guarded so modules and tests import cleanly on Linux, and keep `sherpa_onnx` / PulseAudio paths guarded so macOS imports stay clean.

## Audio and transcript invariants

- **Sample grid:** every live source produces 16 kHz mono `float32` quantized onto the `s16le` PCM grid (`k / 32768`), so `--keep-audio` WAVs replayed via `--file` feed identical samples.
- **Wall-clock pacing:** `drain` pads missing device samples with silence while tracking `last_audio` and `heard` separately; padding never counts as device delivery, and digital silence never marks a source lost.
- **Append-only contract:** `<stem>.txt` and `<stem>.jsonl` are strictly append-only (never rewritten in place) and terminate with `# ended`; `docs/format.md` defines all `# ` control and naming lines.
- **Speaker labels and AEC:** software WebRTC AEC uses system audio as the echo reference with 2 s mic alignment and residual-echo deduplication. An enrolled `me` voice may match a mic slot, never a system-audio slot.
- **Privacy and credentials:** meetings stay local by default; external voice ears live outside the repo (`HARK_VOICE_EAR` or `~/.hark/voice_ear.py`). Never commit private credentials, personal hostnames, or service-specific protocols.

## Verification

- Full check suite (uses an isolated temporary `HARK_DIR` and cleans it up):
  ```bash
  scripts/check.sh
  ```
- Direct pytest run (always pass a short temporary `HARK_DIR`; tests refuse to touch `~/.hark` and Gradium tests use a local websocket mock):
  ```bash
  HARK_DIR="$(mktemp -d /tmp/hk-test.XXXXXX)" uv run pytest -q -o faulthandler_timeout=60
  ```
- Targeted run during iteration:
  ```bash
  HARK_DIR="$(mktemp -d /tmp/hk-test.XXXXXX)" uv run pytest -q tests/test_<module>.py
  ```
