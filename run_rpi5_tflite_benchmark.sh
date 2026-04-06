#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"

cd "$SCRIPT_DIR"

if [[ -x "$PYTHON_BIN" ]]; then
	"$PYTHON_BIN" benchmark_tflite_rpi5.py "$@"
else
	/usr/bin/python3 benchmark_tflite_rpi5.py "$@"
fi