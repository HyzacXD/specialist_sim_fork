#!/usr/bin/env bash
# Poll until no modelv2/v1 train/eval process AND GPU0 memory < 2 GiB, then
# touch GPU_FREE.flag. Read-only: never kills or signals anything.
# Patterns anchor on the module invocation ("-m top1_moe_act...train ") so
# unrelated processes (e.g. an image viewer over eval_compare/) don't match.
cd "$(dirname "$0")"
LOG=logs/watch_gpu.log
echo "[$(date)] watcher start" >> "$LOG"
while true; do
  if ! pgrep -f "python -m top1_moe_act.modelv2.train " > /dev/null \
     && ! pgrep -f "python -m top1_moe_act.train " > /dev/null \
     && ! pgrep -f "python -m top1_moe_act.modelv2.eval " > /dev/null \
     && ! pgrep -f "python -m top1_moe_act.eval " > /dev/null; then
    mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null | tr -d ' ')
    if [ -n "$mem" ] && [ "$mem" -lt 2048 ]; then
      echo "[$(date)] GPU0 free (mem=${mem}MiB), no v10 train/eval" >> "$LOG"
      touch GPU_FREE.flag
      exit 0
    fi
  fi
  sleep 60
done
