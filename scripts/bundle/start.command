#!/bin/bash
# Opens Panoscope in your browser. Close this window to stop it.
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/panoscope ] || { echo "Open Install on Mac first."; exit 1; }
export PANOSCOPE_DATA_ROOT="$PWD/data" PANOSCOPE_CONTEXT_DIR="$PWD/my_notes_and_decisions" PANOSCOPE_REFERENCE_DIR="$PWD/downloaded_lists"
exec .venv/bin/panoscope run "$@"
