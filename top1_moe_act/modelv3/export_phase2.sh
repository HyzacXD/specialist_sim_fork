#!/usr/bin/env bash
# Phase 2 export for sort_pile right-hand (modelv3). Run from repo root AFTER
# GPU0 is free (state rendering needs the GPU — see WORKLOG for the v10 rule).
#
# Usage: export_phase2.sh [rov|right|both]   (default: rov)
#   rov   -> lerobotdata/sortpile_rightov  (right + overview, state_overview_right)
#   right -> lerobotdata/sortpile_right    (right wrist only, sim-state --hands right)
# Both: 8-dim state/action, observation.expert_id from the recordings.
# Plain rrd_export (not _right) is used because only it writes expert_id.
# Render timings measured 2026-12-18: right-only ~15 s/ep, rov ~22 s/ep
# (while GPU-contended; faster uncontended).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
VARIANT=${1:-rov}
REC=$ROOT/recordings/sortpile/merged
STATE_R=$ROOT/top1_moe_act/modelv3/state_right_tmp
STATE_RO=$ROOT/top1_moe_act/modelv3/state_rightov_tmp
EXP_R=$ROOT/top1_moe_act/modelv3/export_tmp_right
EXP_RO=$ROOT/top1_moe_act/modelv3/export_tmp_rightov
mkdir -p "$STATE_R" "$STATE_RO" "$EXP_R" "$EXP_RO"
echo "recordings in merged: $(ls "$REC"/*.npz | wc -l)"

rrd_shard() {  # $1=state_dir $2=out_prefix $3=shards
  local src=$1 outp=$2 n=$3 i=0
  local files=("$src"/*/*.rrd)
  echo "rrd_export ${#files[@]} files -> $outp (shard $n)"
  local chunk=$(( (${#files[@]} + n - 1) / n ))
  for ((i=0; i<n; i++)); do
    mkdir -p "${outp}_s$i"
    ( .venv/bin/python -m specialist_sim.scripts.rrd_export \
        "${files[@]:$((i*chunk)):$chunk}" \
        --out "${outp}_s$i" --recordings "$REC" --hand right \
        > "$ROOT/top1_moe_act/modelv3/logs/rrd_$(basename "$outp")_s$i.log" 2>&1 ) &
  done
  wait
}

verify() {
  PYTHONPATH=src .venv-lerobot/bin/python - "$1" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
info = json.loads((root / "meta" / "info.json").read_text())
feats = info["features"]
print(root.name, "episodes", info["total_episodes"], "frames", info["total_frames"])
print(" state", feats["observation.state"]["shape"], "action", feats["action"]["shape"],
      "expert_id", "observation.expert_id" in feats)
print(" cameras", [k for k in feats if k.startswith("observation.images.")])
assert feats["observation.state"]["shape"] == [8], "state must be 8-dim"
assert feats["action"]["shape"] == [8], "action must be 8-dim"
assert "observation.expert_id" in feats, "expert_id missing"
PY
}

if [ "$VARIANT" = "rov" ] || [ "$VARIANT" = "both" ]; then
  echo "== state_overview_right (right+overview state layers) =="
  .venv/bin/python -m specialist_sim.scripts.state_overview_right \
    "$REC"/*.npz --output-dir "$STATE_RO" --supersample 2
  echo "== rrd_export right+overview =="
  rrd_shard "$STATE_RO" "$EXP_RO" 4
  echo "== lerobot export -> lerobotdata/sortpile_rightov =="
  PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.lerobot_export_threads \
    "$EXP_RO"_s0 "$EXP_RO"_s1 "$EXP_RO"_s2 "$EXP_RO"_s3 \
    --out "$ROOT/lerobotdata/sortpile_rightov" --task "sort the pile into the matching bins"
  verify "$ROOT/lerobotdata/sortpile_rightov"
fi

if [ "$VARIANT" = "right" ] || [ "$VARIANT" = "both" ]; then
  echo "== sim-state --hands right (right-only state layers) =="
  .venv/bin/sim-state "$REC"/*.npz --output-dir "$STATE_R" --hands right --supersample 2
  echo "== rrd_export right-only =="
  rrd_shard "$STATE_R" "$EXP_R" 4
  echo "== lerobot export -> lerobotdata/sortpile_right =="
  PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.lerobot_export_threads \
    "$EXP_R"_s0 "$EXP_R"_s1 "$EXP_R"_s2 "$EXP_R"_s3 \
    --out "$ROOT/lerobotdata/sortpile_right" --task "sort the pile into the matching bins"
  verify "$ROOT/lerobotdata/sortpile_right"
fi

echo "EXPORT_DONE variant=$VARIANT"
