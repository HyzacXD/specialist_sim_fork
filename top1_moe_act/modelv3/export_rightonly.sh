#!/usr/bin/env bash
# Right-only variant for ALL clean episodes (merged 233 + merged2 152 = 385):
# sim-state --hands right -> rrd_export (expert_id col) -> lerobot pack.
# Output: lerobotdata/sortpile_rightall (8-dim, right camera only).
# Run only when GPU0 is free (rendering). Pack uses --gpu (NVENC) to save time.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
REC=$ROOT/recordings/sortpile/merged_all
STATE=$ROOT/top1_moe_act/modelv3/state_rightall_tmp
EXP=$ROOT/top1_moe_act/modelv3/export_tmp_rightall
mkdir -p "$REC" "$STATE" "$EXP"
cp -n "$ROOT"/recordings/sortpile/merged/*.npz "$REC"/ 2>/dev/null || true
cp -n "$ROOT"/recordings/sortpile/merged2/*.npz "$REC"/ 2>/dev/null || true
echo "merged_all episodes: $(ls "$REC"/*.npz | wc -l)"

echo "== sim-state --hands right =="
.venv/bin/sim-state "$REC"/*.npz --output-dir "$STATE" --hands right --supersample 2

echo "== rrd_export shards =="
files=("$STATE"/*/*.rrd)
echo "rrd files: ${#files[@]}"
n=4; chunk=$(( (${#files[@]} + n - 1) / n ))
for ((i=0; i<n; i++)); do
  mkdir -p "${EXP}_s$i"
  ( .venv/bin/python -m specialist_sim.scripts.rrd_export \
      "${files[@]:$((i*chunk)):$chunk}" \
      --out "${EXP}_s$i" --recordings "$REC" --hand right \
      > "$ROOT/top1_moe_act/modelv3/logs/rrd_rightall_s$i.log" 2>&1 ) &
done
wait

echo "== lerobot pack (gpu NVENC) -> lerobotdata/sortpile_rightall =="
PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.lerobot_export_threads \
  "${EXP}_s0" "${EXP}_s1" "${EXP}_s2" "${EXP}_s3" \
  --out "$ROOT/lerobotdata/sortpile_rightall" --task "sort the pile into the matching bins" --gpu

PYTHONPATH=src .venv-lerobot/bin/python - "$ROOT/lerobotdata/sortpile_rightall" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
info = json.loads((root / "meta" / "info.json").read_text())
feats = info["features"]
print(root.name, "episodes", info["total_episodes"], "frames", info["total_frames"])
print(" state", feats["observation.state"]["shape"], "action", feats["action"]["shape"], "expert_id", "observation.expert_id" in feats)
print(" cameras", [k for k in feats if k.startswith("observation.images.")])
assert feats["observation.state"]["shape"] == [8]
assert feats["action"]["shape"] == [8]
assert "observation.expert_id" in feats
PY
echo "EXPORT_RIGHTONLY_DONE"
