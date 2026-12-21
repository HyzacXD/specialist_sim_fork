#!/usr/bin/env bash
# Primary pile training run R1: right+overview, long-window GRU router,
# balanced router CE. Launch ONLY when GPU0 is free (see WORKLOG).
#   bash top1_moe_act/modelv3/train1.sh           (from repo root)
# Horizon rationale: 20k steps x 128 frames = 2.56M window-frames, matching
# the v7 MoE peak compute (40k x 64) before its 60k+ decline. Cosine to 0
# at 20k; checkpoints every 2000 for selection.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec env PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.train \
  lerobotdata/sortpile_rightov \
  --out top1_moe_act/modelv3/runs/r1_rov_w128_bal \
  --steps 20000 --window-frames 128 --windows-per-step 1 --burn-in 16 \
  --route-balance --router-state-dropout 0 --state-noise 0 \
  --save-every 2000 --val-every 1000 --num-workers 16 --seed 0
