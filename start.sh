#!/usr/bin/env bash
# One-command start (macOS / Linux): creates a virtualenv, installs dependencies, starts the app.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  echo "Creating virtual environment..."
  "$PY" -m venv .venv
fi
. .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt
python -m pip install -q -r requirements-import.txt || echo "Optional dataset-import libraries not installed"
exec python run.py --open "$@"
