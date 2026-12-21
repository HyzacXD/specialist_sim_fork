#!/usr/bin/env bash
# Phase-2 test: unfreeze last 2 DINO blocks from R2's 25k checkpoint
# (best offline pickup L1), 8k more steps, lower head LR.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec env PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.train \
  lerobotdata/sortpile_rightov \
  --out top1_moe_act/modelv3/runs/r2p2_unfreeze2 \
  --resume top1_moe_act/modelv3/runs/r2_rov_w128_c50_bal/checkpoints/025000 \
  --steps 33000 --window-frames 128 --windows-per-step 1 --burn-in 16 \
  --route-balance --router-state-dropout 0 --state-noise 0 \
  --unfreeze-last-blocks 2 --lr 5e-5 --backbone-lr 1e-5 \
  --save-every 2000 --val-every 1000 --num-workers 16 --seed 0
