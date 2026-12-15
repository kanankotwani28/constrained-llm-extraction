#!/usr/bin/env bash
# Environment setup (Colab or local Linux). Usage: bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if python -c "import google.colab" 2>/dev/null; then
  echo "[setup] Colab detected: keeping Colab's preinstalled CUDA torch build, verifying version."
  python -m pip install -q -r requirements.txt --no-deps 2>/dev/null || true
  python -m pip install -q -r requirements.txt
else
  python -m pip install -q -r requirements.txt
fi
python -m pip install -q -e . --no-deps
python scripts/validate_env.py "$@"
