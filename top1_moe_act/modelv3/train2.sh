#!/usr/bin/env bash
# Train R2: like R1 but chunk_size 50 (finer action horizon for grasp
# precision; R1 diag showed 100-step ensemble blur at descend/close) and
# 25k steps cosine. Everything else identical to R1 for a clean comparison.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec env PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.train \
  lerobotdata/sortpile_rightov \
  --out top1_moe_act/modelv3/runs/r2_rov_w128_c50_bal \
  --steps 25000 --window-frames 128 --windows-per-step 1 --burn-in 16 \
  --chunk-size 50 --route-balance --router-state-dropout 0 --state-noise 0 \
  --save-every 2500 --val-every 1000 --num-workers 16 --seed 0
