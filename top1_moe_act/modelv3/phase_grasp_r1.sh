#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec env PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.train \
  lerobotdata/sortpile_rightov \
  --out top1_moe_act/modelv3/runs/r1g_graspw4 \
  --resume top1_moe_act/modelv3/runs/r1_rov_w128_bal/checkpoints/020000 \
  --steps 26000 --window-frames 128 --windows-per-step 1 --burn-in 16 \
  --route-balance --grasp-weight 4 --lr 3e-5 --router-state-dropout 0 --state-noise 0 \
  --save-every 2000 --val-every 1000 --num-workers 16 --seed 0
