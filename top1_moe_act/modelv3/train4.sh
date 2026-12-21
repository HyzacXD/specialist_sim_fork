#!/usr/bin/env bash
# Train R4: combined 553-episode ROV dataset, R1 recipe (chunk100) +
# grasp-weight 2, 35k steps cosine. Launch after export_rov_v2.sh +
# quat-continuity fix + audit (see WORKLOG).
set -euo pipefail
cd "$(dirname "$0")/../.."
exec env PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.train \
  lerobotdata/sortpile_rightov_v2 \
  --out top1_moe_act/modelv3/runs/r4_rov553_w128_c100_bal_gw2 \
  --steps 35000 --window-frames 128 --windows-per-step 1 --burn-in 16 \
  --chunk-size 100 --route-balance --grasp-weight 2 \
  --router-state-dropout 0 --state-noise 0 \
  --save-every 2500 --val-every 1000 --num-workers 16 --seed 0
