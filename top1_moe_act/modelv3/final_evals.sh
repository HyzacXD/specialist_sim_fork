#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
CKPT=top1_moe_act/modelv3/runs/r4_rov553_w128_c100_bal_gw2/checkpoints/035000
echo "=== R4 B-set ens0.1 $(date) ==="
PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.eval "$CKPT" \
  --task sort_pile --hands right --episodes 20 --seed 1000 --time-limit 180 \
  --temporal-ensemble-coeff 0.1 --switch-after 5 --device cuda:0 \
  --trace top1_moe_act/modelv3/traces/r4_035000_ens01_B \
  --out top1_moe_act/modelv3/runs/r4_035000_ens01_B.json \
  > top1_moe_act/modelv3/logs/eval_r4_B_ens01.log 2>&1
grep -E '^success' top1_moe_act/modelv3/logs/eval_r4_B_ens01.log
echo "=== R4 A-set protocol ens0.01 $(date) ==="
PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.eval "$CKPT" \
  --task sort_pile --hands right --episodes 20 --seed 0 --time-limit 180 \
  --temporal-ensemble-coeff 0.01 --switch-after 5 --device cuda:0 \
  --trace top1_moe_act/modelv3/traces/r4_035000_protocol_A \
  --out top1_moe_act/modelv3/runs/r4_035000_protocol_A.json \
  > top1_moe_act/modelv3/logs/eval_r4_A_protocol.log 2>&1
grep -E '^success' top1_moe_act/modelv3/logs/eval_r4_A_protocol.log
echo FINAL_EVALS_DONE
