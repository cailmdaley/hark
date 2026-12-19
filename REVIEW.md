# Review guidelines

## Always important
- **Audio streaming and timing**: 16 kHz `s16le`-grid sample fidelity, wall-clock padding vs `last_audio`/`heard` tracking, deadlock-free capture/refiner queues, and AEC alignment/deduplication regressions.
- **Append-only transcript contract**: `<stem>.txt` and `<stem>.jsonl` must remain strictly append-only and conform to `docs/format.md` (timestamps, `# ` control lines, speaker-slot scoping, `# ended`).
- **Privacy and credential safety**: meetings remain local unless an external ear is explicitly enabled; never commit API keys, personal hostnames, private voice-ear logic, or leak secrets in logs/errors.
- **macOS vs Linux compatibility**: platform-specific dependencies (`mlx-audio`, `sounddevice`, `audiotee` on macOS; `sherpa-onnx`, PulseAudio/PipeWire on Linux) must remain properly guarded so both platforms import and pass tests.

## How to report findings
- Cite exact `file:line` evidence and state the concrete failure mode (race, audio loss, contract break, or platform breakage).
- When the same issue repeats across modules or tests, report the pattern once with all locations.
- Skip `uv.lock`, generated artifacts, and formatting-only style nits.
- Cap minor/style nits at 5 per review; prioritize correctness, audio fidelity, privacy, and cross-platform stability.
