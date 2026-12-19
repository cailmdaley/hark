#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TMP_HARK_DIR="$(mktemp -d /tmp/hk-test.XXXXXX)"
trap 'rm -rf "$TMP_HARK_DIR"' EXIT

HARK_DIR="$TMP_HARK_DIR" uv run pytest -q -o faulthandler_timeout=60 "$@"
