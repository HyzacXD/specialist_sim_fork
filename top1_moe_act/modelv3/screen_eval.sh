#!/usr/bin/env bash
# Screen checkpoints on seeds 0-9 (10 eps) with the fixed protocol minus
# traces. Usage: screen_eval.sh TAG CKPT [CKPT ...]   (extra eval flags via
# EVAL_EXTRA env, e.g. EVAL_EXTRA="--switch-after-between-bins 30")
set -euo pipefail
cd "$(dirname "$0")/../.."
TAG=$1; shift
for ckpt in "$@"; do
  name=$(echo "$ckpt" | sed 's#.*/##; s#top1_moe_act/modelv3/##')
  out="top1_moe_act/modelv3/runs/screen_${TAG}_${name}_s0-9.json"
  echo "=== $ckpt -> $out $(date) ==="
  PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.eval "$ckpt" \
    --task sort_pile --hands right --episodes 10 --seed 0 --time-limit 180 \
    --temporal-ensemble-coeff 0.01 --switch-after 5 \
    --device cuda:0 ${EVAL_EXTRA:-} --out "$out" \
    >> "top1_moe_act/modelv3/logs/screen_${TAG}_${name}.log" 2>&1
  PYTHONPATH=src .venv-lerobot/bin/python -c \
    "import json,sys; d=json.load(open(sys.argv[1])); print(sys.argv[1], 'success', d.get('success_rate'), 'progress', d.get('progress'))" "$out"
done
echo "SCREEN_DONE $TAG"
