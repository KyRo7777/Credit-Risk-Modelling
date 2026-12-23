#!/usr/bin/env bash
# Runs everything end to end: analysis, GenAI run, independent check, tests.
set -euo pipefail
cd "$(dirname "$0")"
python analysis.py | head -3
python genai_eval.py
python independent_check.py
python -m pytest -q tests
echo ALL DONE
