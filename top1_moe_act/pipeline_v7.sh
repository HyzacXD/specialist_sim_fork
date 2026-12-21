#!/usr/bin/env bash
# twohandedsortv7: catch the running sim-state, then export -> audit -> train chain.
# Follows top1_moe_act/pipeline.md. --steps in top1_moe_act.train is an ABSOLUTE
# target (step is restored from the resumed checkpoint), so each stage resumes
# to the next absolute milestone:
#   stage 1: fresh                          ->  50k  runs/twohandedsortv7
#   stage 2: --state-noise 0.1 --router-state-dropout 0.5, resume stage 1 -> 100k
#            runs/twohandedsortv7_final
#   stage 3: noise/dropout off (defaults), --unfreeze-last-blocks 2,
#            resume stage 2               -> 200k  runs/twohandedsortv7_final_unfrozen
# Envs: no conda here; .venv = sim/export deps, .venv-lerobot = lerobot/train.
set -euo pipefail
cd "$(dirname "$0")/.."

log() { echo "[$(date '+%F %T')] $*"; }

TASK="pick up both red and blue cubes, then sort the red cube into the red box and the blue cube into the blue box"

# --- 1. wait for the sim-state already running in the other terminal ---------
log "waiting for sim-state on recordings/twohandedsortv7 to finish ..."
while pgrep -f 'sim-state recordings/twohandedsortv7' >/dev/null 2>&1; do
  sleep 30
done
sleep 5

npz=$(ls -1 recordings/twohandedsortv7/*.npz 2>/dev/null | wc -l)
rrd=$(ls -1 dataset/twohandedsortv7/state_s8_r100/*.rrd 2>/dev/null | wc -l)
log "sim-state finished: $rrd .rrd for $npz .npz"
if [ "$rrd" -lt "$npz" ]; then
  echo "ERROR: only $rrd .rrd for $npz .npz -- sim-state died early, aborting chain" >&2
  exit 1
fi

# --- 2. rrd -> per-episode mp4+parquet export --------------------------------
log "rrd_export -> datasets/twohandedsortv7_export"
.venv/bin/python -m specialist_sim.scripts.rrd_export \
  dataset/twohandedsortv7/state_s8_r100/*.rrd \
  --out datasets/twohandedsortv7_export \
  --recordings recordings/twohandedsortv7

# --- 3. export -> LeRobot dataset --------------------------------------------
log "lerobot_export_threads -> lerobotdata/twohandedsortv7 (gpu)"
if ! PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.lerobot_export_threads \
      datasets/twohandedsortv7_export \
      --out lerobotdata/twohandedsortv7 \
      --task "$TASK" --gpu; then
  log "gpu export failed, retrying on CPU"
  rm -rf lerobotdata/twohandedsortv7
  PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.lerobot_export_threads \
    datasets/twohandedsortv7_export \
    --out lerobotdata/twohandedsortv7 \
    --task "$TASK"
fi

# --- 4. audit (report is saved; a FAIL here warns loudly but does not --
#        silently stop an unattended overnight chain; missing expert_id
#        would still stop stage 1 in train.py itself) -------------------------
log "audit -> /tmp/audit (frames), /tmp/twohandedsortv7_audit.json (report)"
PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.audit \
  lerobotdata/twohandedsortv7 --frames /tmp/audit --json /tmp/twohandedsortv7_audit.json \
  || log "WARNING: audit exited nonzero -- see report above / /tmp/twohandedsortv7_audit.json; continuing anyway"

# --- 5. stage 1: fresh, to 50k ------------------------------------------------
log "stage 1: train -> 50000  (runs/twohandedsortv7)"
PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.train \
  lerobotdata/twohandedsortv7 \
  --out top1_moe_act/runs/twohandedsortv7 --steps 50000

# --- 6. stage 2: +50k with state noise + router state dropout, to 100k -------
log "stage 2: train 50000 -> 100000 state-noise 0.1 router-state-dropout 0.5  (runs/twohandedsortv7_final)"
PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.train \
  lerobotdata/twohandedsortv7 \
  --out top1_moe_act/runs/twohandedsortv7_final --steps 100000 \
  --resume top1_moe_act/runs/twohandedsortv7/checkpoints/last \
  --state-noise 0.1 --router-state-dropout 0.5

# --- 7. stage 3: +100k, noise/dropout off, unfreeze last 2 ViT blocks, to 200k
log "stage 3: train 100000 -> 200000 unfreeze-last-blocks 2, no state-noise/dropout  (runs/twohandedsortv7_final_unfrozen)"
PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.train \
  lerobotdata/twohandedsortv7 \
  --out top1_moe_act/runs/twohandedsortv7_final_unfrozen --steps 200000 \
  --resume top1_moe_act/runs/twohandedsortv7_final/checkpoints/last \
  --unfreeze-last-blocks 2

log "ALL DONE: stage3 checkpoint at top1_moe_act/runs/twohandedsortv7_final_unfrozen/checkpoints/last"
