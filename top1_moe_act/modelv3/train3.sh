#!/usr/bin/env bash
# Train R3: right-only cameras (camera ablation vs R1/R2), chunk50, 30k steps,
# on the combined 385-episode right-only dataset (quat continuity fix applied
# after export, before this launch — see WORKLOG).
set -euo pipefail
cd "$(dirname "$0")/../.."
exec env PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.train \
  lerobotdata/sortpile_rightall \
  --out top1_moe_act/modelv3/runs/r3_right_w128_c50_bal \
  --steps 30000 --window-frames 128 --windows-per-step 1 --burn-in 16 \
  --chunk-size 50 --route-balance --router-state-dropout 0 --state-noise 0 \
  --save-every 2500 --val-every 1000 --num-workers 16 --seed 0
