#!/usr/bin/env bash
# Train R4b (parallel insurance): fresh 35k on the original 233-episode ROV
# dataset, chunk100, grasp-weight 2. Runs alongside the v2 pack (CPU/NVENC).
set -euo pipefail
cd "$(dirname "$0")/../.."
exec env PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.train \
  lerobotdata/sortpile_rightov \
  --out top1_moe_act/modelv3/runs/r4b_rov233_w128_c100_bal_gw2 \
  --steps 35000 --window-frames 128 --windows-per-step 1 --burn-in 16 \
  --chunk-size 100 --route-balance --grasp-weight 2 \
  --router-state-dropout 0 --state-noise 0 \
  --save-every 2500 --val-every 1000 --num-workers 12 --seed 0
