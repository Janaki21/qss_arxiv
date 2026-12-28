#!/usr/bin/env bash
set -euo pipefail
DATA="$(cd "$1" && pwd)"
cd "$(dirname "$0")"
python3 -m venv .venv && source .venv/bin/activate
pip install -q -r requirements.txt
python -m pytest -q test_qss.py
python simulate.py
python -W ignore sleep.py --data "$DATA" --out results/full
