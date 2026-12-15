#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
if command -v python3 >/dev/null 2>&1; then
  PY=python3
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  echo "Python 3.9+ is required." >&2
  read -r -p "Press Enter to close..."
  exit 1
fi
"$PY" -m gguf_run --gui "$@"
ERR=$?
if [ "$ERR" -ne 0 ]; then
  echo ""
  read -r -p "Exited with code $ERR. Press Enter to close..."
fi
exit "$ERR"
