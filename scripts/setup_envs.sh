#!/usr/bin/env bash
# Create the two local envs. Neither is committed; both are reproducible:
#   .venv          specialist_sim itself, pinned by uv.lock          (uv sync)
#   .venv-lerobot  LeRobot + torch, pinned by requirements-lerobot.txt
# LeRobot pins older numpy/av/torch than the sim, so it gets its own env.
# The eval scripts borrow mujoco/warp from .venv via a path bridge, so
# .venv must exist before .venv-lerobot is used.
#
# Usage:
#   ./scripts/setup_envs.sh            # both envs
#   ./scripts/setup_envs.sh sim        # .venv only
#   ./scripts/setup_envs.sh lerobot    # .venv-lerobot only (creates .venv if needed)
set -euo pipefail

cd "$(dirname "$0")/.."

mode="${1:-all}"
case "$mode" in
  all|sim|lerobot) ;;
  *) echo "usage: $0 [all|sim|lerobot]" >&2; exit 2 ;;
esac

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Install it first: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

setup_sim() {
  echo "==> .venv (uv sync --all-extras, pinned by uv.lock)"
  uv sync --all-extras
}

setup_lerobot() {
  if [ ! -x .venv/bin/python ]; then
    echo "==> .venv missing; creating it first (lerobot eval borrows mujoco/warp from it)"
    uv sync --extra handheld
  fi
  if [ ! -x .venv-lerobot/bin/python ]; then
    echo "==> .venv-lerobot (uv venv --python .venv/bin/python)"
    uv venv .venv-lerobot --python .venv/bin/python
  fi
  echo "==> .venv-lerobot (uv pip install -r requirements-lerobot.txt)"
  uv pip install --python .venv-lerobot/bin/python -r requirements-lerobot.txt
}

case "$mode" in
  all)     setup_sim; setup_lerobot ;;
  sim)     setup_sim ;;
  lerobot) setup_lerobot ;;
esac

echo
echo "Done. Use:"
echo "  .venv/bin/python -m pytest        # sim tests (or: uv run pytest)"
echo "  PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.eval hyzac/twohandedsortv5_act_200k --task sort_to_random --view"
echo "Python: .venv is 3.14 (uv-managed; uv python install 3.14 if needed)."
