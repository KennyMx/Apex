#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  if command -v python3.12 >/dev/null; then python3.12 -m venv .venv
  else python3 -m venv .venv; fi
fi
if [ ! -f .venv/.ready ] || [ requirements.txt -nt .venv/.ready ]; then
 .venv/bin/python -m pip install -r requirements.txt
 touch .venv/.ready
fi
make sim.so
exec .venv/bin/python apex.py
