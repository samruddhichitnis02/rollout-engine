#!/usr/bin/env bash
# Create the project's virtual environment and install the pinned packages into it.
# Nothing is installed globally: pip is told to refuse to run outside a venv.
#
# Run from WSL2 Ubuntu:   bash scripts/setup_env.sh
# Then activate it with:  source ~/venvs/rollout-engine/bin/activate
#
# The venv lives in the Linux home folder (fast disk), not on /mnt/c (slow disk).
set -euo pipefail

VENV="${ROLLOUT_ENGINE_VENV:-$HOME/venvs/rollout-engine}"
PYTHON="${PYTHON:-python3.12}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PIP_REQUIRE_VIRTUALENV=1   # pip errors out if it is ever run outside a venv

if [ ! -d "$VENV" ]; then
    echo "Creating virtual environment at $VENV"
    "$PYTHON" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -c 'import sys; assert sys.prefix != sys.base_prefix, "not inside a virtual environment"'
echo "Using $(python --version) at $(command -v python)"

python -m pip install --upgrade "pip==26.3"
pip install -r "$REPO/requirements-lock.txt"
pip install --no-deps --no-build-isolation -e "$REPO"
pip check

python - <<'EOF'
import torch
print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | "
      f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
EOF
echo "Done. Activate with: source $VENV/bin/activate"
