#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
for step in 12000 16000; do
  ckpt="top1_moe_act/modelv3/runs/r1_rov_w128_bal/checkpoints/$(printf %06d $step)"
  echo "=== $ckpt $(date) ==="
  PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.eval "$ckpt" \
    --task sort_pile --hands right --episodes 5 --seed 0 --time-limit 180 \
    --temporal-ensemble-coeff 0.1 --switch-after 5 --device cuda:0 \
    --out "top1_moe_act/modelv3/runs/r1_${step}_ens01_s0-4.json" \
    > "top1_moe_act/modelv3/logs/eval_r1_${step}_ens01_5ep.log" 2>&1
  grep -E "^seed|success" "top1_moe_act/modelv3/logs/eval_r1_${step}_ens01_5ep.log" | tail -n 6
done
echo SCREEN_R1_DONE
