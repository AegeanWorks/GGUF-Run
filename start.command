#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m gguf_run --interactive "$@"
echo ""
read -r -p "Press Enter to close..."
