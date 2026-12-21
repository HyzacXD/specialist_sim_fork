#!/usr/bin/env bash
# Combined right+overview dataset v2: old 233 (existing rrd shards) + new 320
# (merged2 152 + merged3 168). Renders only the new episodes, packs all.
# Output: lerobotdata/sortpile_rightov_v2 (quat fix applied by caller after).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
REC=$ROOT/recordings/sortpile/merged_new
STATE=$ROOT/top1_moe_act/modelv3/state_rightov_new_tmp
EXP=$ROOT/top1_moe_act/modelv3/export_tmp_rightov_new
mkdir -p "$REC" "$STATE" "$EXP"
cp -n "$ROOT"/recordings/sortpile/merged2/*.npz "$REC"/ 2>/dev/null || true
cp -n "$ROOT"/recordings/sortpile/merged3/*.npz "$REC"/ 2>/dev/null || true
echo "new episodes: $(ls "$REC"/*.npz | wc -l)"

echo "== state_overview_right (new episodes) =="
.venv/bin/python -m specialist_sim.scripts.state_overview_right \
  "$REC"/*.npz --output-dir "$STATE" --supersample 2

echo "== rrd_export shards (new) =="
files=("$STATE"/*/*.rrd)
echo "rrd files: ${#files[@]}"
n=4; chunk=$(( (${#files[@]} + n - 1) / n ))
for ((i=0; i<n; i++)); do
  mkdir -p "${EXP}_s$i"
  ( .venv/bin/python -m specialist_sim.scripts.rrd_export \
      "${files[@]:$((i*chunk)):$chunk}" \
      --out "${EXP}_s$i" --recordings "$REC" --hand right \
      > "$ROOT/top1_moe_act/modelv3/logs/rrd_rovnew_s$i.log" 2>&1 ) &
done
wait

echo "== lerobot pack combined (old shards + new shards, gpu) =="
PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.lerobot_export_threads \
  "$ROOT"/top1_moe_act/modelv3/export_tmp_rightov_s0 \
  "$ROOT"/top1_moe_act/modelv3/export_tmp_rightov_s1 \
  "$ROOT"/top1_moe_act/modelv3/export_tmp_rightov_s2 \
  "$ROOT"/top1_moe_act/modelv3/export_tmp_rightov_s3 \
  "${EXP}_s0" "${EXP}_s1" "${EXP}_s2" "${EXP}_s3" \
  --out "$ROOT/lerobotdata/sortpile_rightov_v2" \
  --task "sort the pile into the matching bins" --gpu
echo "EXPORT_ROV_V2_DONE"
