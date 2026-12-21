"""Search the grasp residual so the pads sit closer to the brick.

The ACT weights stay frozen. The policy is queried every step and its chunks
are blended with a temporal ensemble, the same way eval runs
``--temporal-ensemble-coeff``. This checkpoint was chosen at 0.02, and that is
the blend the search trains. Each generation tries mirrored perturbations of
the residual, rolls them out in MuJoCo, and keeps the ones that shrink the
jaw-frame error at the close relative to that frozen ensemble. The seeds of a
generation run together, one process each, because the room is rebuilt per
seed.

  PYTHONPATH=src .venv-lerobot/bin/python -m grasp_residual.train

Watch the generations in a browser while that runs:

  PYTHONPATH=src .venv-lerobot/bin/python -m grasp_residual.watch

The checkpoint defaults to the local twohandedsortv4 run. Each generation draws
new seeds. ``--seeds`` pins a list instead. ``--generations 0`` only prints the
frozen policy's error, and still saves that rollout for the viewer.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from grasp_residual import bridge

bridge()

import numpy as np
import torch
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from grasp_residual.model import (
  GraspResidual,
  assign_parameters,
  flat_parameters,
  noise_scale,
)
from grasp_residual.parallel import SeedPool, zip_seeds
from grasp_residual.score import GraspScore, GraspScorer
from grasp_residual.wrap import CorrectedPolicy
from specialist_sim.embodiment import Floating
from specialist_sim.env import Cfg, Env
from specialist_sim.gripper import HANDS
from specialist_sim.scripts.eval import (
  _allow_config_types,
  _build_task,
  _cameras,
  _clock,
  _load_policy_config,
  _parse_cameras,
  _rename_map,
  _vector_dim,
  _vector_hands,
)
from specialist_sim.ur5 import UR5, UR5Left, UR5Pair

DEFAULT_POLICY = Path(
  "~/portable-train/outputs/train/act/twohandedsortv4/checkpoints/last/pretrained_model"
)

# One worker's policy, room, and residual. The parent keeps its own residual.
_WORKER: dict[str, Any] = {}


def _parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
  parser.add_argument("--task", default="sort_to_random")
  parser.add_argument("--hands", choices=("right", "left", "both"), default="both")
  parser.add_argument("--floating", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument(
    "--temporal-ensemble-coeff",
    type=float,
    default=0.02,
    help="ACT's rolling blend. 0.02 is the coefficient this checkpoint was chosen with",
  )
  parser.add_argument("--fps", type=float, default=30.0)
  parser.add_argument("--time-limit", type=float, default=20.0)
  parser.add_argument(
    "--seeds",
    default=None,
    help="comma-separated seeds to replay every generation. omit to draw new ones",
  )
  parser.add_argument(
    "--seed-count",
    type=int,
    default=4,
    help="how many seeds to draw each generation when --seeds is omitted",
  )
  parser.add_argument("--generations", type=int, default=20)
  parser.add_argument("--population", type=int, default=8)
  parser.add_argument("--sigma", type=float, default=0.1)
  parser.add_argument("--lr", type=float, default=1.0)
  parser.add_argument("--hidden", type=int, default=128)
  parser.add_argument(
    "--limit", type=float, default=0.02, help="max |Δx| and |Δy|, meters"
  )
  parser.add_argument(
    "--limit-z", type=float, default=0.04, help="max |Δz| along the jaw, meters"
  )
  parser.add_argument(
    "--limit-yaw",
    type=float,
    default=float(np.pi / 2),
    help="max |yaw| about the jaw, radians. pi/2 reaches the brick's long axis",
  )
  parser.add_argument("--es-seed", type=int, default=0)
  parser.add_argument(
    "--supersample",
    type=int,
    default=1,
    help="rays along a pixel edge. 1 during the search; 2 is the trained picture",
  )
  parser.add_argument(
    "--workers",
    type=int,
    default=4,
    help="seeds played at once, each in its own process on the same device",
  )
  parser.add_argument("--camera-latency", type=float, default=0.0)
  parser.add_argument(
    "--instruction", default="sort the red and blue cubes into their boxes"
  )
  parser.add_argument("--device", default=None)
  parser.add_argument(
    "--out", type=Path, default=Path("grasp_residual/runs/twohandedsortv4")
  )
  parser.add_argument("--resume", type=Path, default=None)
  return parser


def main() -> None:
  args = _parser().parse_args()
  if not np.isfinite(args.temporal_ensemble_coeff):
    raise SystemExit("--temporal-ensemble-coeff is a finite number")
  if args.hidden < 2:
    raise SystemExit("--hidden starts at 2")
  if args.limit <= 0 or args.limit_z <= 0 or args.limit_yaw <= 0:
    raise SystemExit("--limit, --limit-z and --limit-yaw stay above 0")
  if args.population < 2 or args.population % 2 != 0:
    raise SystemExit("--population is an even number, at least 2")
  if args.generations < 0:
    raise SystemExit("--generations starts at 0")
  pinned = _seeds(args.seeds) if args.seeds is not None else None
  if pinned is not None and not pinned:
    raise SystemExit("--seeds names at least one seed")
  if args.seed_count < 1:
    raise SystemExit("--seed-count starts at 1")
  if args.workers < 1:
    raise SystemExit("--workers starts at 1")
  if args.supersample < 1:
    raise SystemExit("--supersample starts at 1")
  seen: set[int] = set()

  device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
  policy_path = _resolve(args.policy.expanduser())
  _allow_config_types()
  _require_act(_load_policy_config(str(policy_path)))
  residual = GraspResidual(
    hidden=args.hidden, limit=args.limit, limit_z=args.limit_z, limit_yaw=args.limit_yaw
  )
  if args.resume is not None:
    saved = torch.load(args.resume, map_location="cpu", weights_only=False)
    file_hidden = int(saved.get("hidden", args.hidden))
    if file_hidden != args.hidden:
      raise SystemExit(
        f"{args.resume} was built with hidden {file_hidden}, and --hidden is {args.hidden}"
      )
    try:
      residual.load_state_dict(saved["state_dict"])
    except RuntimeError as exc:
      raise SystemExit(f"{args.resume} does not match this residual ({exc})") from exc
    residual.limit = float(saved.get("limit_m", residual.limit))
    residual.limit_z = float(saved.get("limit_z_m", residual.limit_z))
    residual.limit_yaw = float(saved.get("limit_yaw_rad", residual.limit_yaw))
    args.limit = residual.limit
    args.limit_z = residual.limit_z
    args.limit_yaw = residual.limit_yaw
  theta = flat_parameters(residual)
  scale = noise_scale(residual, args.sigma)
  n_seeds = len(pinned) if pinned is not None else args.seed_count
  slots = _slots(args.workers, n_seeds)
  args.out.mkdir(parents=True, exist_ok=True)
  print(
    f"{policy_path}  temporal ensemble {args.temporal_ensemble_coeff:g}  "
    f"supersample {args.supersample}  workers {slots}  "
    f"residual {theta.numel()} weights  "
    f"limit {residual.limit * 100:.0f} cm  z {residual.limit_z * 100:.0f} cm  "
    f"yaw {np.degrees(residual.limit_yaw):.0f}°  device {device}"
  )
  print(
    "watch  PYTHONPATH=src .venv-lerobot/bin/python -m grasp_residual.watch "
    f"--run {args.out}"
  )
  catalog: dict[str, Any] = {
    "task": args.task,
    "hands": args.hands,
    "floating": bool(args.floating),
    "fps": args.fps,
    "generations": [],
  }
  noun = "worker" if slots == 1 else "workers"
  print(f"loading the policy on {slots} {noun}", flush=True)
  pool = SeedPool(
    slots,
    _rollout_seed,
    initializer=_init_worker,
    initargs=(str(policy_path), args, device),
  )

  def layouts() -> list[int]:
    if pinned is not None:
      return pinned
    return _draw_seeds(args.seed_count, seen)

  def baseline_of(seeds: list[int], generation: int) -> dict[int, GraspScore]:
    residual.enabled = False
    played = _play(pool, theta, False, seeds, args.time_limit)
    residual.enabled = True
    scores = _scores(played)
    mean = float(np.mean([score.error for score in scores.values()]))
    _remember(args.out, catalog, generation, "baseline", played, mean=mean)
    return scores

  try:
    pool.warm()
    seeds = layouts()
    baseline = baseline_of(seeds, 0)
    _print_scores("baseline", baseline)
    history = args.out / "history.jsonl"
    if args.generations == 0:
      if args.resume is not None:
        played = _play(pool, theta, True, seeds, args.time_limit)
        scored = _scores(played)
        _print_scores("residual", scored)
        mean = float(np.mean([score.error for score in scored.values()]))
        _remember(args.out, catalog, 0, "center", played, mean=mean)
      _save(args.out / "residual.pt", residual, theta, 0, baseline)
      return

    rng = np.random.default_rng(args.es_seed)
    best_gain = 0.0
    held_baseline = baseline
    for generation in range(1, args.generations + 1):
      if pinned is None and generation > 1:
        seeds = layouts()
        baseline = baseline_of(seeds, generation)
        _print_scores(f"gen {generation} baseline", baseline)
      noises: list[np.ndarray] = []
      fitness: list[float] = []
      errors: list[float] = []
      started = time.perf_counter()
      for _pair in range(args.population // 2):
        epsilon = rng.standard_normal(theta.numel())
        for sign in (1.0, -1.0):
          trial = theta + torch.from_numpy(sign * scale.numpy() * epsilon).float()
          assign_parameters(residual, trial)
          scores = _scores(_play(pool, trial, True, seeds, args.time_limit))
          mean_error = float(np.mean([score.error for score in scores.values()]))
          gain = _gain(baseline, scores, seeds)
          noises.append(sign * epsilon)
          fitness.append(gain)
          errors.append(mean_error)
          print(
            f"gen {generation:3d}  {sign:+.0f}  error {mean_error * 1000:6.1f} mm  "
            f"gain {gain * 1000:+5.1f} mm",
            flush=True,
          )
      shaped = _rank(fitness)
      grad = np.zeros(theta.numel(), np.float64)
      for weight, epsilon in zip(shaped, noises, strict=True):
        grad += weight * epsilon
      grad /= len(noises)
      step = torch.from_numpy(args.lr * scale.numpy() * grad).float()
      theta = theta + step
      assign_parameters(residual, theta)
      played = _play(pool, theta, True, seeds, args.time_limit)
      center = _scores(played)
      mean_error = float(np.mean([score.error for score in center.values()]))
      gain = _gain(baseline, center, seeds)
      _print_scores(f"gen {generation}", center)
      _remember(
        args.out, catalog, generation, "center", played, gain=gain, mean=mean_error
      )
      print(
        f"gen {generation:3d}  mean {mean_error * 1000:.1f} mm  "
        f"gain {gain * 1000:+.1f} mm  "
        f"population {float(np.mean(errors)) * 1000:.1f} mm  "
        f"{time.perf_counter() - started:.0f}s",
        flush=True,
      )
      improved = gain > best_gain
      if improved:
        best_gain = gain
      _append(
        history,
        {
          "generation": generation,
          "seeds": seeds,
          "mean_error_m": mean_error,
          "gain_m": gain,
          "best_gain_m": best_gain,
        },
      )
      held_baseline = baseline
      _save(args.out / "residual.pt", residual, theta, generation, held_baseline)
      if improved:
        _save(
          args.out / "residual_best.pt", residual, theta, generation, held_baseline
        )
    assign_parameters(residual, theta)
  finally:
    pool.close()


def _slots(workers: int, n_seeds: int) -> int:
  """How many processes to start. One seed needs only one."""
  return max(1, min(workers, n_seeds))


def _play(
  pool: SeedPool,
  theta: torch.Tensor,
  enabled: bool,
  seeds: list[int],
  time_limit: float,
) -> dict[int, tuple[GraspScore, np.ndarray]]:
  """Roll ``seeds`` with one copy of ``theta``, and keep each result with its seed."""
  payloads = [
    (theta.detach().cpu().float().contiguous(), bool(enabled), int(seed), float(time_limit))
    for seed in seeds
  ]
  return zip_seeds(seeds, pool.map(payloads))


def _init_worker(path: str, args: argparse.Namespace, device: str) -> None:
  """Load this process's policy and room. The parent does not keep a copy."""
  wrapped, env, residual = _load(Path(path), args, device)
  _WORKER["env"] = env
  _WORKER["policy"] = wrapped
  _WORKER["residual"] = residual
  _WORKER["scorer"] = GraspScorer(driven=env.cfg.driven, step_dt=env.cfg.clock.step_dt)


def _rollout_seed(
  payload: tuple[torch.Tensor, bool, int, float],
) -> tuple[GraspScore, np.ndarray]:
  if "residual" not in _WORKER:
    raise RuntimeError("the rollout worker was not initialized")
  theta, enabled, seed, time_limit = payload
  residual = _WORKER["residual"]
  assign_parameters(residual, theta)
  residual.enabled = bool(enabled)
  return _rollout(
    _WORKER["env"], _WORKER["policy"], _WORKER["scorer"], int(seed), float(time_limit)
  )


def _rollout(
  env: Env[Any],
  policy: CorrectedPolicy,
  scorer: GraspScorer,
  seed: int,
  time_limit: float,
) -> tuple[GraspScore, np.ndarray]:
  """One seed, until both hands have closed or ``time_limit`` seconds."""
  observation, _info = env.reset(seed=[seed])
  policy.reset([0], [seed])
  scorer.reset()
  limit = max(1, round(time_limit / env.cfg.clock.step_dt))
  actions: list[np.ndarray] = []
  for _step in range(limit):
    action = np.asarray(policy.predict_action_chunk(observation), np.float64)
    actions.append(np.asarray(action[0, 0], np.float64))
    observation, info = env.step(action)
    scorer.update(env)
    if scorer.ready() or bool(info["done"][0]):
      break
  scorer.finish()
  stacked = (
    np.stack(actions) if actions else np.zeros((0, len(env.cfg.driven), 8), np.float64)
  )
  return scorer.score(), stacked


def _require_act(cfg: Any) -> int:
  """The checkpoint is an ACT policy with a chunk the ensemble can blend."""
  if cfg.type != "act":
    raise SystemExit("the ensemble residual is for an ACT checkpoint")
  chunk = getattr(cfg, "chunk_size", None)
  if not isinstance(chunk, int) or isinstance(chunk, bool) or chunk < 1:
    raise SystemExit("this checkpoint has no action chunk to ensemble")
  return chunk


def _load(
  path: Path, args: argparse.Namespace, device: str
) -> tuple[CorrectedPolicy, Env[Any], GraspResidual]:
  _allow_config_types()
  cfg = _load_policy_config(str(path))
  cfg.device = device
  chunk = _require_act(cfg)
  policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
  policy.eval()
  for parameter in policy.parameters():
    parameter.requires_grad_(False)
  pre, post = make_pre_post_processors(
    policy_cfg=cfg,
    pretrained_path=str(path),
    preprocessor_overrides={"device_processor": {"device": device}},
    postprocessor_overrides={"device_processor": {"device": "cpu"}},
  )
  cameras, image_hands, state_lens = _cameras(
    cfg, _parse_cameras("left,right", None), _rename_map(pre)
  )
  driven = HANDS if args.hands == "both" else (args.hands,)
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
  if action_dim != 16:
    raise SystemExit(
      f"the residual expects both grippers, and this checkpoint acts with {action_dim}"
    )
  state_hands = _vector_hands(state_dim, driven, "state")
  action_hands = _vector_hands(action_dim, driven, "action")
  task = _build_task(args.task, None, None)
  if args.floating:
    embodiment = Floating
  elif args.hands == "both":
    embodiment = UR5Pair
  elif args.hands == "left":
    embodiment = UR5Left
  else:
    embodiment = UR5
  env = Env(
    task,
    Cfg(
      clock=_clock(args.fps, 1),
      embodiment=embodiment,
      driven=driven,
      image_hands=image_hands or ("right",),
      image_size=360,
      supersample=args.supersample,
      camera_latency=args.camera_latency,
      autoreset=False,
    ),
  )
  residual = GraspResidual(
    hidden=args.hidden, limit=args.limit, limit_z=args.limit_z, limit_yaw=args.limit_yaw
  )
  residual.to(device)
  wrapped = CorrectedPolicy(
    policy,
    pre,
    post,
    env,
    cameras,
    state_lens,
    None,
    driven,
    state_hands,
    action_hands,
    args.instruction,
    residual,
    ensemble_coeff=args.temporal_ensemble_coeff,
    chunk_size=chunk,
  )
  return wrapped, env, residual


def _resolve(path: Path) -> Path:
  if (path / "config.json").is_file():
    return path
  last = path / "checkpoints" / "last" / "pretrained_model"
  if (last / "config.json").is_file():
    return last
  raise SystemExit(
    f"{path} has no config.json and no checkpoints/last/pretrained_model"
  )


def _draw_seeds(count: int, seen: set[int]) -> list[int]:
  """``count`` seeds that have not been used yet, from the operating system's entropy."""
  entropy = random.SystemRandom()
  drawn: list[int] = []
  while len(drawn) < count:
    seed = entropy.randrange(2**31)
    if seed in seen:
      continue
    seen.add(seed)
    drawn.append(seed)
  return drawn


def _gain(
  baseline: dict[int, GraspScore], scores: dict[int, GraspScore], seeds: list[int]
) -> float:
  """Mean meters closer than the frozen policy on these seeds. Positive is closer."""
  return float(np.mean([baseline[seed].error - scores[seed].error for seed in seeds]))


def _seeds(text: str) -> list[int]:
  seeds = []
  for part in text.replace(" ", ",").split(","):
    if part == "":
      continue
    seeds.append(int(part))
  return seeds


def _rank(fitness: list[float]) -> np.ndarray:
  """Map rewards onto ``[-0.5, 0.5]`` by rank, so a centimeter scale cannot swamp the step."""
  order = np.argsort(fitness)
  shaped = np.empty(len(fitness), np.float64)
  last = len(fitness) - 1
  for rank, index in enumerate(order):
    shaped[index] = rank / last - 0.5 if last else 0.0
  return shaped


def _scores(played: dict[int, tuple[GraspScore, np.ndarray]]) -> dict[int, GraspScore]:
  return {seed: score for seed, (score, _actions) in played.items()}


def _print_scores(label: str, scores: dict[int, GraspScore]) -> None:
  for seed, score in scores.items():
    print(
      f"{label}  seed {seed:4d}  {score.line()}  mean {score.error * 1000:.1f} mm",
      flush=True,
    )


def _save(
  path: Path,
  residual: GraspResidual,
  theta: torch.Tensor,
  generation: int,
  baseline: dict[int, GraspScore],
) -> None:
  torch.save(
    {
      "state_dict": residual.state_dict(),
      "theta": theta,
      "generation": generation,
      "kind": "ensemble",
      "hidden": residual.hidden.out_features,
      "hidden2": residual.hidden2.out_features,
      "limit_m": residual.limit,
      "limit_z_m": residual.limit_z,
      "limit_yaw_rad": residual.limit_yaw,
      "baseline_m": {str(seed): score.error for seed, score in baseline.items()},
    },
    path,
  )
  print(f"wrote {path}", flush=True)


def _remember(
  out: Path,
  catalog: dict[str, Any],
  generation: int,
  which: str,
  played: dict[int, tuple[GraspScore, np.ndarray]],
  gain: float | None = None,
  mean: float | None = None,
) -> None:
  """Write one generation's rollouts where the viewer reads them."""
  row = _entry(catalog, generation)
  if gain is not None:
    row["gain_mm"] = gain * 1000.0
  if mean is not None and (which == "center" or row["mean_mm"] is None):
    row["mean_mm"] = mean * 1000.0
  folder = out / "rollouts"
  folder.mkdir(parents=True, exist_ok=True)
  clips = [clip for clip in row["clips"] if clip["which"] != which]
  for seed, (score, actions) in played.items():
    name = f"g{generation:04d}_{which}_s{seed}.npz"
    np.savez_compressed(folder / name, actions=np.asarray(actions, np.float64))
    clips.append(
      {
        "seed": seed,
        "which": which,
        "file": name,
        "error_mm": score.error * 1000.0,
        "line": score.line(),
      }
    )
  row["clips"] = clips
  _publish(out, catalog)


def _entry(catalog: dict[str, Any], generation: int) -> dict[str, Any]:
  for row in catalog["generations"]:
    if row["generation"] == generation:
      return row
  row = {"generation": generation, "gain_mm": None, "mean_mm": None, "clips": []}
  catalog["generations"].append(row)
  catalog["generations"].sort(key=lambda item: int(item["generation"]))
  return row


def _publish(out: Path, catalog: dict[str, Any]) -> None:
  path = out / "rollouts" / "index.json"
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(".json.tmp")
  temporary.write_text(json.dumps(catalog))
  temporary.replace(path)


def _append(path: Path, row: dict[str, Any]) -> None:
  with path.open("a") as handle:
    handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
  main()
