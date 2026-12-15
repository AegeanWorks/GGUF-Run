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
"$PY" -m gguf_run --interactive "$@"
ERR=$?
echo ""
read -r -p "Press Enter to close..."
exit "$ERR"
