#!/usr/bin/env bash
# Bootstrap a Linux GPU machine for RL-ControlBench experiments.
# Usage: bash scripts/bootstrap_linux.sh [--cpu] [--torch-index URL]
set -euo pipefail

TORCH_INDEX="https://download.pytorch.org/whl/cu124"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu)
      TORCH_INDEX="https://download.pytorch.org/whl/cpu"
      shift
      ;;
    --torch-index)
      TORCH_INDEX="${2:?--torch-index requires a URL}"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "python3 not found; install Python 3.10+ and python3-venv first." >&2
  exit 1
fi

"$PYTHON_BIN" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

echo "Installing PyTorch from: $TORCH_INDEX"
python -m pip install torch --index-url "$TORCH_INDEX"
python -m pip install -e ".[rl,mujoco,web,interactive,dev]"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
python -m pytest -q
python -m rl_controlbench --version
echo "Bootstrap complete. Activate with: source .venv/bin/activate"
