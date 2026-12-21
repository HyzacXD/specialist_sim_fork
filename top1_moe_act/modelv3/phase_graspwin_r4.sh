#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec env PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.train \
  lerobotdata/sortpile_rightov_v2 \
  --out top1_moe_act/modelv3/runs/r4gw_graspwin \
  --resume top1_moe_act/modelv3/runs/r4_rov553_w128_c100_bal_gw2/checkpoints/035000 \
  --steps 41000 --window-frames 128 --windows-per-step 1 --burn-in 16 \
  --route-balance --grasp-weight 4 --grasp-window-prob 0.5 --lr 3e-5 \
  --router-state-dropout 0 --state-noise 0 \
  --save-every 2000 --val-every 1000 --num-workers 16 --seed 0
