.venv/bin/python -m pathing.play pathing/plans/sort_to_random.json ...   # tagged plan → labeled .npz
.venv/bin/sim-state <npz> --output-dir .npz --hands both --supersample 2
.venv/bin/python -m specialist_sim.scripts.rrd_export_threads STATE/*/*.rrd --out name_export/ --recordings <npz dir>
PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.lerobot_export_threads EXPORT/ --out lerobotdata/folder/ --task "..."
PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.audit DATASET --frames /tmp/audit
PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.train DATASET --out RUN/ --steps?
PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.train DATASET --out RUN2/ --resume RUN/ --unfreeze-last-blocks 2   # phase 2
PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.eval RUN --episodes 20   # --view for the browser