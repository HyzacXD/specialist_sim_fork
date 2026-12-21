"""Final-checkpoint sweep of every other two-handed-sort model, same protocol as sweep.py.

Models (final checkpoint only, except MoE twohandedsortv10_v1cos which uses its
selected 90k checkpoint per user instruction; hub duplicates of local finals were
deduped by weight hash, see overall_manifest.json notes):
  ACT (temporal ensemble 0.01, except v2/v2_contd/v3 which run native 50-action
    chunks, their best-known stepping): twohandedsortv2@20k, twohandedsortv2_contd,
    twohandedsortv3 (= hub twohandedsortfine_act), twohandedsortv4, twohandedsortv5@200k
  Top1MoEACT (ensemble 0.01, switch-after 5): v7_final_unfrozen@200k,
    v8_final@200k, v9_final@180k, v9_final_long@240k, v10_v1cos@90k (selected,
    not final). (v7@50k and v7_final@100k
    finals are already in results/ from sweep.py and are reused by the plot script.)

Seed sets identical to sweep.py (fixed_0_19, random20 from manifest.json), so the
reference rows (MoE v7@40k, ACT v5@100k) are paired against these.

Workers claim (model, seed-set) tasks via mkdir locks in results_overall/claims/
and append per-episode rows to results_overall/worker_<kind>_<idx>.jsonl:
  PYTHONPATH=src .venv-lerobot/bin/python top1_moe_act/eval_compare/overall_sweep.py \
      --kind moe --worker 0 --workers 2
"""

import argparse
import gc
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from sweep import ENSEMBLE, ActTask, MoeTask, seed_sets  # noqa: E402

RESULTS = HERE / "results_overall"
CLAIMS = RESULTS / "claims"
ACT_ROOT = Path("/home/student/portable-train/outputs/train/act")
HUB = Path("/home/student/.cache/huggingface/hub")
MOE_RUNS = ROOT / "top1_moe_act" / "runs"


def smolvla_path() -> str:
    snaps = sorted((HUB / "models--kavin734--twohandedsort_smolvla" / "snapshots").glob("*"))
    complete = [s for s in snaps if (s / "config.json").exists() and (s / "model.safetensors").exists()]
    if not complete:
        raise SystemExit("no complete SmolVLA snapshot in the HF cache")
    return str(complete[0].resolve())


def models() -> list[dict]:
    act = lambda mid, label, rel, step, dataset, note="": {  # noqa: E731
        "id": mid, "label": label, "kind": "act", "step": step,
        "path": str(ACT_ROOT / rel), "dataset": dataset, "note": note,
    }
    moe = lambda mid, label, run, step, dataset, note="", checkpoint="last", curve_only=False: {  # noqa: E731
        "id": mid, "label": label, "kind": "moe", "step": step,
        "path": str(MOE_RUNS / run / "checkpoints" / checkpoint), "dataset": dataset, "note": note,
        "curve_only": curve_only,
    }
    out = [
        act("act_v2", "ACT twohandedsortv2", "twohandedsortv2/020000/pretrained_model", 20000, "twohandedsortv2"),
        act("act_v2_contd", "ACT twohandedsortv2_contd", "twohandedsortv2_contd/checkpoints/last/pretrained_model",
            20000, "twohandedsortv2", "continued from v2; identical weights to hub kavin734/twohandedsortv2_act"),
        moe("moe_v7_unfrozen", "MoE v7_final_unfrozen (phase 2)", "twohandedsortv7_final_unfrozen",
            200000, "twohandedsortv7", "from v7_final@100k, unfreeze-last-blocks 2, router-state-dropout 0"),
        act("act_v3", "ACT twohandedsortv3", "twohandedsortv3/checkpoints/last/pretrained_model",
            20000, "twohandedsortv3", "identical weights to hub kavin734/twohandedsortfine_act"),
        moe("moe_v8", "MoE twohandedsortv8_final", "twohandedsortv8_final", 200000, "twohandedsortv8",
            "from v7_final@100k on v8 data, router-state-dropout 0.5 + state-noise 0.1"),
        act("act_v4", "ACT twohandedsortv4", "twohandedsortv4/checkpoints/last/pretrained_model",
            30000, "twohandedsortv4", "cameras stored as camera1/camera2 (left/right)"),
        moe("moe_v9", "MoE twohandedsortv9_final", "twohandedsortv9_final", 180000, "twohandedsortv9",
            "from v8_final@140k on v9 data"),
        act("act_v5_200k", "ACT twohandedsortv5 (final)", "twohandedsortv5/checkpoints/last/pretrained_model",
            200000, "twohandedsortv5", "identical weights to hub kavin734/twohandedsortv5_act"),
        moe("moe_v9_long", "MoE twohandedsortv9_final_long", "twohandedsortv9_final_long", 240000,
            "twohandedsortv9", "from v9_final@180k, longer continuation"),
        moe("moe_v10_v1cos_90k", "MoE twohandedsortv10_v1cos @90k", "twohandedsortv10_v1cos", 90000,
            "twohandedsortv10", "selected 90k checkpoint per user (best performer); final 100k ignored; "
            "cosine LR, router-state-dropout 0", checkpoint="090000"),
        # Full v10_v1cos curve for the standard MoE-vs-ACT-v5 graphs (plot_v10_vs_actv5.py);
        # curve_only entries are excluded from overall.md's ranked table (which keeps @90k).
        moe("moe_v10_v1cos_10k", "MoE twohandedsortv10_v1cos @10k", "twohandedsortv10_v1cos", 10000,
            "twohandedsortv10", "v10_v1cos curve checkpoint", checkpoint="010000", curve_only=True),
        moe("moe_v10_v1cos_20k", "MoE twohandedsortv10_v1cos @20k", "twohandedsortv10_v1cos", 20000,
            "twohandedsortv10", "v10_v1cos curve checkpoint", checkpoint="020000", curve_only=True),
        moe("moe_v10_v1cos_30k", "MoE twohandedsortv10_v1cos @30k", "twohandedsortv10_v1cos", 30000,
            "twohandedsortv10", "v10_v1cos curve checkpoint", checkpoint="030000", curve_only=True),
        moe("moe_v10_v1cos_40k", "MoE twohandedsortv10_v1cos @40k", "twohandedsortv10_v1cos", 40000,
            "twohandedsortv10", "v10_v1cos curve checkpoint", checkpoint="040000", curve_only=True),
        moe("moe_v10_v1cos_50k", "MoE twohandedsortv10_v1cos @50k", "twohandedsortv10_v1cos", 50000,
            "twohandedsortv10", "v10_v1cos curve checkpoint", checkpoint="050000", curve_only=True),
        moe("moe_v10_v1cos_60k", "MoE twohandedsortv10_v1cos @60k", "twohandedsortv10_v1cos", 60000,
            "twohandedsortv10", "v10_v1cos curve checkpoint", checkpoint="060000", curve_only=True),
        moe("moe_v10_v1cos_70k", "MoE twohandedsortv10_v1cos @70k", "twohandedsortv10_v1cos", 70000,
            "twohandedsortv10", "v10_v1cos curve checkpoint", checkpoint="070000", curve_only=True),
        moe("moe_v10_v1cos_80k", "MoE twohandedsortv10_v1cos @80k", "twohandedsortv10_v1cos", 80000,
            "twohandedsortv10", "v10_v1cos curve checkpoint", checkpoint="080000", curve_only=True),
        moe("moe_v10_v1cos_100k", "MoE twohandedsortv10_v1cos @100k", "twohandedsortv10_v1cos", 100000,
            "twohandedsortv10", "v10_v1cos curve checkpoint (final)", checkpoint="100000", curve_only=True),
        # SmolVLA twohandedsort (hub) deliberately excluded per request.
        # MoE twohandedsortv6 deliberately skipped per request.
    ]
    for spec in out:  # v2-v3: native 50-action chunks are their best-known stepping
        if spec["id"] in ("act_v2", "act_v2_contd", "act_v3"):
            spec["native_steps"] = 50
    return out


def write_manifest() -> dict:
    path = HERE / "overall_manifest.json"
    if path.exists():
        return json.loads(path.read_text())
    manifest = {
        "protocol": {
            "task": "sort_to_random", "embodiment": "floating", "hands": "both",
            "time_limit_s": 45.0, "fps": 30.0, "temporal_ensemble_coeff": ENSEMBLE,
            "moe_switch_after": 5, "moe_flush_on_switch": True, "supersample": 2,
            "camera_latency": 0.0, "device": "cuda:0 (launch with CUDA_VISIBLE_DEVICES=0)",
            "note": "render size follows each checkpoint's first camera (360 for all included models); "
                    "act v2/v2_contd/v3 run native 50-action chunks per user instruction (their best-known "
                    "stepping), every other model runs temporal ensemble 0.01",
        },
        "seed_sets": seed_sets(),
        "models": models(),
        "references_from_sweep_py": [
            {"id": "act_v5_100k", "label": "ACT twohandedsortv5 @100k (reference)", "kind": "act", "step": 100000},
            {"id": "moe_v7_40k", "label": "MoE twohandedsortv7 @40k (reference)", "kind": "moe", "step": 40000},
            {"id": "moe_v7_50k", "label": "MoE twohandedsortv7 @50k (v7 final)", "kind": "moe", "step": 50000},
            {"id": "moe_v7final_100k", "label": "MoE twohandedsortv7_final @100k (final)", "kind": "moe", "step": 100000},
        ],
        "excluded": "twohandedsortv2_overview (overview-camera variant, per request); "
                    "twohandedsort_smolvla (per request); twohandedsortv6 MoE (skipped per request); "
                    "twohandedsortv10_v1cos final 100k (selected 90k checkpoint evaluated per user instruction)",
        "created": datetime.now(timezone.utc).isoformat(),
    }
    tmp = path.with_suffix(f".json.tmp{os.getpid()}")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, path)
    return manifest


def done_keys() -> set[tuple]:
    keys = set()
    for shard in sorted(RESULTS.glob("worker_*.jsonl")):
        for line in shard.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            keys.add((row["model"], row["seed_set"], row["seed"]))
    return keys


def claim(name: str) -> bool:
    CLAIMS.mkdir(parents=True, exist_ok=True)
    try:
        (CLAIMS / name).mkdir()
        return True
    except FileExistsError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("act", "moe"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--only", default=None, help="substring filter on model id (smoke tests)")
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()

    import torch

    try:
        torch.set_num_threads(args.threads)
    except Exception:
        pass

    RESULTS.mkdir(parents=True, exist_ok=True)
    manifest = write_manifest()
    sets = manifest["seed_sets"]
    done = done_keys()
    shard = RESULTS / f"worker_{args.kind}_{args.worker}.jsonl"
    handle = shard.open("a")
    tag = f"overall-{args.kind} w{args.worker}/{args.workers}"

    tasks = []
    for spec in [m for m in manifest["models"] if m["kind"] == args.kind]:
        for set_name in ("fixed_0_19", "random20"):
            tasks.append((spec, set_name))

    loaded_path = None
    task_obj = None
    ran = 0
    for spec, set_name in tasks:
        task_name = f"{spec['id']}_{set_name}"
        if args.only and args.only not in spec["id"]:
            continue
        pending = [s for s in sets[set_name] if (spec["id"], set_name, s) not in done]
        if not pending:
            continue
        if args.max_episodes is None and not claim(task_name):
            print(f"[{tag}] skip claimed {task_name}", flush=True)
            continue
        if spec["path"] != loaded_path:
            if task_obj is not None:
                task_obj.close()
                del task_obj
                gc.collect()
                torch.cuda.empty_cache()
            print(f"[{tag}] loading {spec['path']}", flush=True)
            task_obj = (
                MoeTask(spec["path"], args.device)
                if args.kind == "moe"
                else ActTask(spec["path"], args.device, native_steps=spec.get("native_steps"))
            )
            loaded_path = spec["path"]
        for seed in pending:
            started = time.perf_counter()
            row = {
                "kind": spec["kind"],
                "model": spec["id"],
                "label": spec["label"],
                "step": spec["step"],
                "checkpoint": spec["path"],
                "dataset": spec["dataset"],
                "seed_set": set_name,
                "seed": seed,
                "protocol_tag": task_obj.protocol_tag,
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            try:
                row.update(task_obj.run(seed))
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            row["wall_s"] = round(time.perf_counter() - started, 2)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            done.add((spec["id"], set_name, seed))
            ran += 1
            if "error" in row:
                print(f"[{tag}] {task_name} seed {seed} ERROR {row['error']}", flush=True)
            else:
                print(
                    f"[{tag}] {task_name} seed {seed} success {int(row['success'])} "
                    f"progress {row['progress']:.2f} sim {row['sim_time_s']:.1f}s wall {row['wall_s']:.1f}s",
                    flush=True,
                )
            if args.max_episodes is not None and ran >= args.max_episodes:
                print(f"[{tag}] max-episodes reached, exiting", flush=True)
                handle.close()
                return
        print(f"[{tag}] DONE {task_name}", flush=True)
    print(f"[{tag}] all claimed/available tasks finished", flush=True)
    handle.close()


if __name__ == "__main__":
    main()
