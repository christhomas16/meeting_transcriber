#!/bin/bash
# Meeting Transcriber launcher.
#
#   ./run.sh            record a meeting; press Ctrl+C when it ends
#   ./run.sh --help     all options
#
# Creates the Python environment (.venv) on first run and reinstalls dependencies
# whenever requirements.txt changes, then passes your options to the app.
set -euo pipefail
cd "$(dirname "$0")"

VENV="$PWD/.venv"
REQ=requirements.txt

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "❌ This tool needs a Mac with Apple Silicon (M1 or newer)."
    exit 1
fi

PY=""
for candidate in python3.13 python3.12 python3.14; do
    if command -v "$candidate" >/dev/null 2>&1; then
        PY="$candidate"
        break
    fi
done
if [ -z "$PY" ]; then
    echo "❌ Python 3.12 or newer is needed. Install it with: brew install python@3.13"
    exit 1
fi

if [ ! -x "$VENV/bin/python" ]; then
    echo "📦 Creating the Python environment ($PY)…"
    if command -v uv >/dev/null 2>&1; then
        uv venv -q -p "$PY" "$VENV"
    else
        "$PY" -m venv "$VENV"
    fi
fi

STAMP="$VENV/.requirements.sha256"
WANT="$(shasum -a 256 "$REQ" | cut -d' ' -f1)"
if [ "$(cat "$STAMP" 2>/dev/null || true)" != "$WANT" ]; then
    echo "📦 Installing dependencies…"
    if command -v uv >/dev/null 2>&1; then
        VIRTUAL_ENV="$VENV" uv pip install -q -r "$REQ"
    else
        "$VENV/bin/python" -m pip install -q --upgrade pip
        "$VENV/bin/python" -m pip install -q -r "$REQ"
    fi
    echo "$WANT" > "$STAMP"
fi

exec "$VENV/bin/python" meeting_transcriber.py "$@"
