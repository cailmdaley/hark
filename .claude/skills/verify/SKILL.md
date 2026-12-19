---
name: verify
description: >
  Verify changes in `cailmdaley/hark` before committing or pushing using
  an isolated temporary `HARK_DIR` and `uv run pytest`.
---

# Verify `hark`

1. Run the full test suite through `scripts/check.sh` (creates and cleans up a short temporary `HARK_DIR`, never touching `~/.hark`):
   ```bash
   scripts/check.sh
   ```
2. Pass extra pytest arguments to narrow during iteration, then run the full suite before committing:
   ```bash
   scripts/check.sh tests/test_<module>.py
   ```
3. Confirm platform guards hold: on Linux, `mlx_audio`/`sounddevice` remain optional; on macOS, `sherpa_onnx`/PulseAudio remain optional.
4. Report the exact command run and pass/skip/fail summary in your commit message or reply.
