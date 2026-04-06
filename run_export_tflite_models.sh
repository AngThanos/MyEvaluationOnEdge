#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"

cd "$SCRIPT_DIR"

if [[ -x "$PYTHON_BIN" ]]; then
	"$PYTHON_BIN" export_tflite_models.py
else
	/usr/bin/python3 export_tflite_models.py
fi