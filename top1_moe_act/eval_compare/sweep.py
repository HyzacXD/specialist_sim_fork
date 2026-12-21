"""Checkpoint sweep: ACT v5 (10k-100k) vs Top1MoEACT v7 (10k-50k) + v7_final (60k-100k).

Protocol (same for every checkpoint):
  task sort_to_random, floating grippers, time limit 45s, fps 30,
  temporal ensemble coeff 0.01 for both policy families,
  MoE router switch-after 5 with flush on switch (the v8 gate-eval protocol).

Seed sets (identical for every checkpoint, so comparisons are paired):
  fixed_0_19 : seeds 0..19
  random20   : 20 unique seeds sampled from [1000, 100000) with
               numpy default_rng(20261217), sorted. See manifest.json.

Each worker claims (checkpoint, seed-set) tasks via atomic mkdir locks in
results/claims/, so workers can be added/restarted freely. Per-episode rows
are appended to results/worker_<kind>_<idx>.jsonl and flushed immediately;
a restart skips (model, step, seed-set, seed) rows already present in any
shard. Run one kind per process (the two eval stacks are kept apart):

  PYTHONPATH=src .venv-lerobot/bin/python top1_moe_act/eval_compare/sweep.py \
      --kind moe --worker 0 --workers 3

If a worker dies mid-task its claim dir stays in results/claims/; delete
that dir to let a later worker redo the unfinished episodes.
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

# MuJoCo lives in the repo .venv, not .venv-lerobot (same bridge as
# specialist_sim.scripts.eval): append so this env's torch still loads first.
try:
    import mujoco  # noqa: F401
except ModuleNotFoundError:
    sys.path.append(str(ROOT / ".venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"))

RESULTS = HERE / "results"
CLAIMS = RESULTS / "claims"
RNG_SEED = 20261217
TIME_LIMIT = 45.0
FPS = 30.0
ENSEMBLE = 0.01
SWITCH_AFTER = 5
IMAGE_SIZE = 360
SUPERSAMPLE = 2

ACT_ROOT = Path("/home/student/portable-train/outputs/train/act/twohandedsortv5/checkpoints")
MOE_RUNS = ROOT / "top1_moe_act" / "runs"


def seed_sets() -> dict[str, list[int]]:
    import numpy as np

    rng = np.random.default_rng(RNG_SEED)
    random20 = sorted(int(s) for s in rng.choice(np.arange(1000, 100000), size=20, replace=False))
    return {"fixed_0_19": list(range(20)), "random20": random20}


def checkpoints() -> list[dict]:
    out = []
    for step in range(10_000, 100_001, 10_000):
        out.append(
            {
                "kind": "act",
                "model": "act_v5",
                "step": step,
                "path": str(ACT_ROOT / f"{step:06d}" / "pretrained_model"),
            }
        )
        moe_run = "twohandedsortv7" if step <= 50_000 else "twohandedsortv7_final"
        out.append(
            {
                "kind": "moe",
                "model": moe_run,
                "step": step,
                "path": str(MOE_RUNS / moe_run / "checkpoints" / f"{step:06d}"),
            }
        )
    return out


def write_manifest() -> dict:
    manifest_path = HERE / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    manifest = {
        "protocol": {
            "task": "sort_to_random",
            "embodiment": "floating",
            "hands": "both",
            "time_limit_s": TIME_LIMIT,
            "fps": FPS,
            "temporal_ensemble_coeff": ENSEMBLE,
            "moe_switch_after": SWITCH_AFTER,
            "moe_flush_on_switch": True,
            "image_size": IMAGE_SIZE,
            "supersample": SUPERSAMPLE,
            "camera_latency": 0.0,
            "device": "cuda:0 (launch with CUDA_VISIBLE_DEVICES=0)",
        },
        "seed_sets": seed_sets(),
        "random_seed_rng_seed": RNG_SEED,
        "checkpoints": checkpoints(),
        "created": datetime.now(timezone.utc).isoformat(),
    }
    tmp = manifest_path.with_suffix(f".json.tmp{os.getpid()}")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, manifest_path)  # same content from every worker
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
            keys.add((row["model"], row["step"], row["seed_set"], row["seed"]))
    return keys


def claim(name: str) -> bool:
    CLAIMS.mkdir(parents=True, exist_ok=True)
    try:
        (CLAIMS / name).mkdir()
        return True
    except FileExistsError:
        return False


def make_env(image_hands, image_size=IMAGE_SIZE, n_actions=1):
    from specialist_sim.env import Cfg, Env
    from specialist_sim.embodiment import Floating
    from specialist_sim.gripper import HANDS
    from specialist_sim.scripts.eval import _build_task, _clock

    return Env(
        _build_task("sort_to_random", None, None),
        Cfg(
            clock=_clock(FPS, n_actions),
            embodiment=Floating,
            driven=HANDS,
            image_hands=tuple(image_hands) or ("right",),
            image_size=image_size,
            supersample=SUPERSAMPLE,
            camera_latency=0.0,
            autoreset=False,
        ),
        num_envs=1,
    )


class MoeTask:
    """One loaded MoE checkpoint plus the shared env, mirroring top1_moe_act.eval."""

    def __init__(self, path: str, device: str):
        from specialist_sim.gripper import HANDS
        from specialist_sim.scripts.eval import HAND
        from top1_moe_act.eval import MoEPolicy
        from top1_moe_act.runner import MoERunner, load
        from top1_moe_act.trace import PhaseOracle

        model = load(Path(path), device)
        if model.cfg.state_dim != 16 or model.cfg.action_dim != 16:
            raise SystemExit(f"{path}: state/action dim {model.cfg.state_dim} != both hands")
        self.env = make_env(("left", "right"))
        runner = MoERunner(
            model,
            None,
            flush_on_switch=True,
            bf16=True,
            ensemble_coeff=ENSEMBLE,
            switch_after=SWITCH_AFTER,
        )
        self.protocol_tag = f"ensemble{ENSEMBLE:g}"
        self.policy = MoEPolicy(runner, model.cfg.camera_keys, IMAGE_SIZE)
        self.policy.oracle = PhaseOracle(self.env)
        self._model = model

    def run(self, seed: int) -> dict:
        from specialist_sim.eval import eval_policy
        from top1_moe_act.trace import RouteTrace

        outcome = eval_policy(self.env, self.policy, [seed], TIME_LIMIT)[0]
        trace = self.policy.traces.get(outcome.seed, RouteTrace())
        return {
            "success": outcome.success,
            "progress": outcome.progress,
            "sim_time_s": outcome.time,
            "unstable": outcome.unstable,
            "tracking_error_m": outcome.tracking_error,
            "labels": dict(outcome.labels),
            "oracle_agreement": trace.agreement(),
            "experts": trace.experts(),
            "flips": trace.flips(),
            "flushes": int(sum(trace.flushed)),
        }

    def close(self):
        self.policy = None
        self._model = None


class ActTask:
    """One loaded LeRobot ACT checkpoint plus the shared env, mirroring scripts.eval headless."""

    def __init__(self, path: str, device: str, native_steps: int | None = None):
        import torch
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from specialist_sim.gripper import HANDS
        from specialist_sim.scripts.eval import (
            _allow_config_types,
            _cameras,
            _load_policy_config,
            _Overview,
            _parse_cameras,
            _Policy,
            _rename_map,
            _vector_dim,
            _vector_hands,
        )

        _allow_config_types()
        cfg = _load_policy_config(path)
        cfg.device = device
        chunk_size = int(getattr(cfg, "chunk_size", 1) or 1)
        model = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        pre, post = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=str(path),
            preprocessor_overrides={"device_processor": {"device": device}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        cameras, image_hands, state_lens = _cameras(cfg, _parse_cameras(None, None), _rename_map(pre))
        driven = HANDS
        state_dim = _vector_dim(
            pre,
            "observation.state",
            int(cfg.robot_state_feature.shape[0]) if cfg.robot_state_feature is not None else 8,
        )
        action_dim = _vector_dim(
            post,
            "action",
            int(cfg.action_feature.shape[0]) if cfg.action_feature is not None else 8,
        )
        state_hands = _vector_hands(state_dim, driven, "state")
        action_hands = _vector_hands(action_dim, driven, "action")
        height, width0 = cameras[0].size
        render = height if height == width0 else max(height, width0)
        if native_steps is not None:  # open-loop chunks, no ensemble (caller-chosen stepping)
            ensemble, n_actions, ens_chunk = None, int(native_steps), None
        elif cfg.type == "act":
            ensemble, n_actions, ens_chunk = ENSEMBLE, 1, chunk_size
        else:  # e.g. SmolVLA: scripts.eval only ensembles ACT; run its own chunk stepping
            ensemble, n_actions, ens_chunk = None, int(getattr(cfg, "n_action_steps", 1)), None
        self.env = make_env(image_hands, render, n_actions)
        overview = (
            _Overview(render, SUPERSAMPLE)
            if any(c.name == "overview" and not c.blank for c in cameras)
            else None
        )
        self.protocol_tag = f"ensemble{ENSEMBLE:g}" if ensemble is not None else f"native{n_actions}"
        self.policy = _Policy(
            model,
            pre,
            post,
            self.env,
            cameras,
            state_lens,
            overview,
            driven,
            state_hands,
            action_hands,
            "pick up the red block",
            n_actions,
            ensemble_coeff=ensemble,
            chunk_size=ens_chunk,
        )
        self._model = model
        _ = torch

    def run(self, seed: int) -> dict:
        from specialist_sim.eval import eval_policy

        outcome = eval_policy(self.env, self.policy, [seed], TIME_LIMIT)[0]
        return {
            "success": outcome.success,
            "progress": outcome.progress,
            "sim_time_s": outcome.time,
            "unstable": outcome.unstable,
            "tracking_error_m": outcome.tracking_error,
            "labels": dict(outcome.labels),
            "oracle_agreement": None,
            "experts": None,
            "flips": None,
            "flushes": None,
        }

    def close(self):
        self.policy = None
        self._model = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("act", "moe"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="only used in log labels; claims do the split")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--only", default=None, help="substring filter on model/step/seed-set task name (smoke tests)")
    parser.add_argument("--max-episodes", type=int, default=None, help="stop after N episodes in this process (smoke tests)")
    args = parser.parse_args()

    import torch

    try:
        torch.set_num_threads(args.threads)
    except Exception:
        pass

    RESULTS.mkdir(parents=True, exist_ok=True)
    sets = write_manifest()["seed_sets"]
    done = done_keys()
    shard = RESULTS / f"worker_{args.kind}_{args.worker}.jsonl"
    handle = shard.open("a")
    tag = f"{args.kind} w{args.worker}/{args.workers}"

    tasks = []
    for spec in [c for c in checkpoints() if c["kind"] == args.kind]:
        for set_name in ("fixed_0_19", "random20"):
            tasks.append((spec, set_name))

    loaded_path = None
    task_obj = None
    ran = 0
    for spec, set_name in tasks:
        task_name = f"{spec['model']}_{spec['step']:06d}_{set_name}"
        if args.only and args.only not in task_name:
            continue
        pending = [s for s in sets[set_name] if (spec["model"], spec["step"], set_name, s) not in done]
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
            task_obj = MoeTask(spec["path"], args.device) if args.kind == "moe" else ActTask(spec["path"], args.device)
            loaded_path = spec["path"]
        for seed in pending:
            started = time.perf_counter()
            row = {
                "kind": spec["kind"],
                "model": spec["model"],
                "step": spec["step"],
                "checkpoint": spec["path"],
                "seed_set": set_name,
                "seed": seed,
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            try:
                row.update(task_obj.run(seed))
            except Exception as exc:  # keep the sweep moving; plot script ignores error rows
                row["error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            row["wall_s"] = round(time.perf_counter() - started, 2)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            done.add((spec["model"], spec["step"], set_name, seed))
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
