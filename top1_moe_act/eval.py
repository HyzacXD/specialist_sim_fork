"""Roll a ``Top1MoEACT`` checkpoint out in the sim, both hands, one action a step.

The router is read every action. The expert only changes once the router has
named the new one ``--switch-after`` frames in a row; then the old expert's
actions are dropped and the new expert's chunk starts at once. ``--no-flush``
keeps the old expert's actions, for comparison.

By default the runner predicts a chunk and runs ``--n-action-steps`` of it.
``--temporal-ensemble-coeff`` predicts every action instead and blends the
chunks in flight, ACT's ensemble, emptied at each expert switch.

Each seed prints its outcome, the experts it ran (``0>2>0``), how often the
router's raw argmax flipped, how many switches flushed, and how often the
expert that ran matched the phase read from the sim (``oracle``, see
``top1_moe_act.trace``). ``--trace DIR`` writes each seed's router timeline as
a PNG and an ``.npz``. ``--view`` plays in the browser on ``--port`` instead,
with the router's probabilities, the expert running and the oracle under the
seed. The grippers fly as the pathing demos did; ``--no-floating`` puts them
on the two UR5s. ``--hands right`` instead drives only the right gripper, for
an 8-dim right-hand checkpoint; ``both`` is the default and keeps the
two-hand 16-dim behaviour above unchanged.

  PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.eval \\
    top1_moe_act/runs/NAME --task sort_to_random --episodes 20 \\
    --temporal-ensemble-coeff 0.01 --switch-after 5 --trace /tmp/routes
"""

from top1_moe_act import bridge

bridge()

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from specialist_sim.embodiment import Embodiment, Floating
from specialist_sim.env import Cfg, Env, Observation
from specialist_sim.eval import eval_policy, summary
from specialist_sim.gripper import HANDS, OPEN
from specialist_sim.scripts.eval import (
  HAND,
  TASKS,
  _at_capture,
  _branches,
  _build_task,
  _clock,
  _json,
  _picture,
  _sim_name,
  _view,
)
from specialist_sim.ur5 import UR5Pair
from top1_moe_act.runner import MoERunner, load, load_temporal_router_head
from top1_moe_act.trace import PhaseOracle, RouteTrace, draw, status


class MoEPolicy:
  """The runner as the sim's ``Policy``: both hands' state and wrist frames in, one action out."""

  def __init__(
    self,
    runner: MoERunner,
    keys: Sequence[str],
    image_size: int,
    force_drop_hand: str | None = None,
    force_drop_after: int = 30,
    force_drop_open: int = 20,
    driven: Sequence[str] = HANDS,
  ) -> None:
    if force_drop_hand is not None and force_drop_hand not in HANDS:
      raise ValueError(f"force_drop_hand must be one of {HANDS}, not {force_drop_hand!r}")
    if len(driven) == 0 or any(hand not in HANDS for hand in driven):
      raise ValueError(f"driven must be hands from {HANDS}, not {tuple(driven)!r}")
    if force_drop_hand is not None and len(driven) != len(HANDS):
      raise ValueError("the forced drop needs both hands driven")
    self.driven = tuple(driven)
    self.runner = runner
    # Forced-drop test: after both hands carry for ``force_drop_after``
    # steps, hold one gripper open for ``force_drop_open`` steps so its
    # brick falls where it is, then leave the policy to recover (or not).
    self.force_drop_hand = force_drop_hand
    self.force_drop_after = force_drop_after
    self.force_drop_open = force_drop_open
    self._drop_carry: list[int] = []
    self._drop_open: list[int] = []
    self._drop_done: list[bool] = []
    self.keys = list(keys)
    self.image_hands = tuple(_sim_name(key, {}) for key in self.keys)
    unknown = [hand for hand in self.image_hands if hand not in HANDS]
    if unknown:
      raise SystemExit(f"{', '.join(unknown)} is not a wrist camera this eval renders")
    self.state_lens = self.image_hands.index("right") if "right" in self.image_hands else 0
    self.size = (image_size, image_size)
    self.seeds: list[int | None] = []
    self.traces: dict[int, RouteTrace] = {}
    self.oracle: PhaseOracle | None = None

  def _drop_slot(self, env: int) -> None:
    while len(self._drop_carry) <= env:
      self._drop_carry.append(0)
      self._drop_open.append(0)
      self._drop_done.append(False)

  def reset(self, env_ids: Sequence[int], seeds: Sequence[int]) -> None:
    self.runner.reset(env_ids)
    if self.oracle is not None:
      self.oracle.reset(env_ids)
    for env in env_ids:
      self._drop_slot(int(env))
      self._drop_carry[int(env)] = 0
      self._drop_open[int(env)] = 0
      self._drop_done[int(env)] = False
    for env, seed in zip(env_ids, seeds, strict=True):
      while len(self.seeds) <= env:
        self.seeds.append(None)
      self.seeds[env] = int(seed)
      self.traces[int(seed)] = RouteTrace()

  def predict_action_chunk(self, observation: Observation) -> np.ndarray:
    hands = _at_capture(observation, self.state_lens)
    envs = len(hands)
    batch: dict[str, torch.Tensor] = {
      "observation.state": torch.from_numpy(np.ascontiguousarray(hands.reshape(envs, -1), np.float32)),
    }
    for index, key in enumerate(self.keys):
      batch[key] = _picture(observation.image[:, index], self.size)
    oracle = self.oracle(hands) if self.oracle is not None else [-1] * envs
    action = self.runner.step(batch).numpy().astype(np.float64)
    probs, raw, route = self.runner.last_probs, self.runner.last_raw, self.runner.last_route
    assert probs is not None and raw is not None and route is not None
    if self.force_drop_hand is not None and self.oracle is not None:
      hand = HANDS.index(self.force_drop_hand)
      opening = hand * HAND + 7  # per-hand [x y z qw qx qy qz opening]
      for env in range(envs):
        self._drop_slot(env)
        if self._drop_open[env] > 0:
          action[env, opening] = OPEN
          self._drop_open[env] -= 1
        elif not self._drop_done[env]:
          carrying = self.oracle.carrying[env] if env < len(self.oracle.carrying) else ()
          if len(carrying) == len(HANDS) and all(carrying):
            self._drop_carry[env] += 1
            if self._drop_carry[env] > self.force_drop_after:
              self._drop_done[env] = True
              self._drop_open[env] = self.force_drop_open - 1
              action[env, opening] = OPEN
          else:
            self._drop_carry[env] = 0
    for env in range(envs):
      seed = self.seeds[env] if env < len(self.seeds) else None
      if seed is None:
        continue
      self.traces[seed].add(
        probs[env].numpy(), int(raw[env]), int(route[env]), oracle[env],
        env in self.runner.last_flushed,
        self.oracle.carrying[env] if self.oracle is not None else None,
      )
    return action.reshape(envs, 1, len(self.driven), HAND)

  def status(self, env: int) -> str:
    """The viewer's line for ``env``: the router's last read and the oracle beside it."""
    seed = self.seeds[env] if env < len(self.seeds) else None
    trace = self.traces.get(seed) if seed is not None else None
    if not trace or not trace.route:
      return "router  -"
    carrying = trace.carrying[-1] if trace.carrying else None
    return status(trace.probs[-1], trace.route[-1], trace.oracle[-1], carrying)


def _checkpoint(path: Path) -> Path:
  path = path.expanduser()
  if (path / "config.json").is_file():
    return path
  last = path / "checkpoints" / "last"
  if (last / "config.json").is_file():
    return last
  raise SystemExit(f"{path} has no config.json and no checkpoints/last")


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("checkpoint", type=Path, help="a checkpoint folder, or a run folder")
  parser.add_argument("--task", choices=TASKS, default="sort_to_random")
  parser.add_argument(
    "--hands",
    choices=("both", "right"),
    default="both",
    help="driven hands: both (default, 16-dim two-hand checkpoints) or right "
    "(8-dim right-hand checkpoints, right gripper only)",
  )
  parser.add_argument("--episodes", type=int, default=10)
  parser.add_argument("--seed", type=int, default=0, help="the first seed; the rest follow it")
  parser.add_argument("--time-limit", type=float, default=45.0)
  parser.add_argument("--fps", type=float, default=30.0, help="the rate the dataset was filmed at")
  parser.add_argument(
    "--n-action-steps", type=int, default=None, help="default: the checkpoint's (20)"
  )
  parser.add_argument(
    "--temporal-ensemble-coeff", type=float, default=None,
    help="predict every action and blend the chunks in flight with weights exp(-coeff * i), "
    "i = 0 the oldest; one expert's chunks only. replaces --n-action-steps",
  )
  parser.add_argument(
    "--switch-after", type=int, default=1,
    help="frames in a row the router must name a new expert before it runs",
  )
  parser.add_argument(
    "--switch-after-pickup", type=int, default=None,
    help="frames in a row to switch TO pickup; default: --switch-after. "
    "A few frames can be right for recovery after a drop",
  )
  parser.add_argument(
    "--switch-min-prob", type=float, default=0.0,
    help="a challenger expert needs at least this softmax share to count "
    "toward a switch; 0 counts any argmax",
  )
  parser.add_argument(
    "--temporal-router-head", type=Path, default=None,
    help="router_head.pt from train_router.py (or a folder containing it): a GRU "
    "head over router summaries replaces the checkpoint router MLP's logits. "
    "Unset: the checkpoint's own router, unchanged",
  )
  parser.add_argument(
    "--force-drop", choices=("left", "right"), default=None,
    help="once both hands carry a lifted brick for --force-drop-after steps, "
    "open this hand's gripper for --force-drop-open steps, dropping its "
    "brick, then hand control back to the policy (recovery test)",
  )
  parser.add_argument(
    "--force-drop-after", type=int, default=30,
    help="steps of both-hands-carrying before the forced drop (default 30)",
  )
  parser.add_argument(
    "--force-drop-open", type=int, default=20,
    help="steps to hold the forced gripper open (default 20)",
  )
  parser.add_argument(
    "--flush", action=argparse.BooleanOptionalAction, default=True,
    help="drop the old expert's actions when the expert changes",
  )
  parser.add_argument(
    "--trace", type=Path, default=None, help="where to write each seed's router timeline (png, npz)"
  )
  parser.add_argument("--floating", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--image-size", type=int, default=360, help="the size the dataset was traced at")
  parser.add_argument("--supersample", type=int, default=2)
  parser.add_argument("--camera-latency", type=float, default=0.0)
  parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--device", default=None)
  parser.add_argument("--view", action="store_true")
  parser.add_argument("--port", type=int, default=8013)
  parser.add_argument("--out", type=Path, default=None, help="where to write the summary json")
  args = parser.parse_args()
  if args.episodes < 1:
    raise SystemExit("--episodes starts at 1")

  device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
  model = load(_checkpoint(args.checkpoint), device)
  cfg = model.cfg
  driven_hands = HANDS if args.hands == "both" else ("right",)
  expected = HAND * len(driven_hands)
  if cfg.state_dim != expected or cfg.action_dim != expected:
    raise SystemExit(
      f"--hands {args.hands} drives {expected} state/action numbers, and the "
      f"checkpoint has state {cfg.state_dim}, action {cfg.action_dim}"
    )
  if args.force_drop is not None and args.hands != "both":
    raise SystemExit(
      "--force-drop drops a brick from a both-hands carry, so it needs --hands both"
    )
  ensemble = args.temporal_ensemble_coeff
  if ensemble is not None and args.n_action_steps is not None:
    raise SystemExit("--temporal-ensemble-coeff predicts every action, so leave --n-action-steps unset")
  if ensemble is not None and not np.isfinite(ensemble):
    raise SystemExit("--temporal-ensemble-coeff is a finite number")
  if args.switch_after < 1:
    raise SystemExit("--switch-after starts at 1")
  if args.switch_after_pickup is not None and args.switch_after_pickup < 1:
    raise SystemExit("--switch-after-pickup starts at 1")
  if not 0.0 <= args.switch_min_prob <= 1.0:
    raise SystemExit("--switch-min-prob is between 0 and 1")
  if args.force_drop is not None and (args.force_drop_after < 0 or args.force_drop_open < 1):
    raise SystemExit("--force-drop-after starts at 0 and --force-drop-open at 1")
  temporal_head = None
  if args.temporal_router_head is not None:
    try:
      temporal_head = load_temporal_router_head(args.temporal_router_head, device)
    except FileNotFoundError as error:
      raise SystemExit(str(error))
  runner = MoERunner(
    model,
    args.n_action_steps,
    flush_on_switch=args.flush,
    bf16=args.bf16,
    ensemble_coeff=ensemble,
    switch_after=args.switch_after,
    switch_after_to_pickup=args.switch_after_pickup,
    switch_min_prob=args.switch_min_prob,
    temporal_router_head=temporal_head,
  )
  policy = MoEPolicy(
    runner,
    cfg.camera_keys,
    args.image_size,
    force_drop_hand=args.force_drop,
    force_drop_after=args.force_drop_after,
    force_drop_open=args.force_drop_open,
    driven=driven_hands,
  )
  task = _build_task(args.task, None, None)
  embodiment: type[Embodiment] = Floating if args.floating else UR5Pair
  env = Env(
    task,
    Cfg(
      clock=_clock(args.fps, 1),
      embodiment=embodiment,
      driven=driven_hands,
      image_hands=policy.image_hands,
      image_size=args.image_size,
      supersample=args.supersample,
      camera_latency=args.camera_latency,
      autoreset=False,
    ),
  )
  if args.task == "sort_to_random" and args.hands == "both":
    policy.oracle = PhaseOracle(env)
  rig = "floating" if args.floating else "ur5"
  stepping = (
    f"temporal ensemble {ensemble:g}" if ensemble is not None
    else f"n_action_steps {runner.n_action_steps}  no ensemble"
  )
  switching = f"switch after {args.switch_after}  flush {args.flush}"
  if args.switch_after_pickup is not None:
    switching += f"  to pickup after {args.switch_after_pickup}"
  if args.switch_min_prob > 0:
    switching += f"  challenger prob >={args.switch_min_prob:g}"
  if args.force_drop is not None:
    switching += f"  force-drop {args.force_drop} after {args.force_drop_after} carrying steps"
  if temporal_head is not None:
    switching += "  temporal router head"
  print(
    f"{args.task} on {rig}  hands {args.hands}  cameras {', '.join(policy.image_hands)}  "
    f"{stepping}  {switching}"
  )
  if args.view:
    _view(
      env, policy, args.episodes, args.seed, args.time_limit, args.port, args.task,  # type: ignore[arg-type]
      hover=False, target=0, gap=0.0, hover_hand="right",
    )
    return
  if _branches(task) and env.num_envs != 1:
    raise SystemExit(f"{args.task} rebuilds the room each seed, so it runs one env")
  seeds = range(args.seed, args.seed + args.episodes)
  outcomes = eval_policy(env, policy, seeds, args.time_limit)
  report = summary(outcomes, env, args.time_limit)
  step_dt = env.cfg.clock.step_dt
  agreements = []
  for outcome in outcomes:
    trace = policy.traces.get(outcome.seed, RouteTrace())
    agreement = trace.agreement()
    agreements.append(agreement)
    print(
      f"seed {outcome.seed:4d}  success {int(outcome.success)}  "
      f"progress {outcome.progress:.2f}  time {outcome.time:.1f}s  "
      f"experts {trace.experts()}  flips {trace.flips()}  "
      f"flushes {sum(trace.flushed)}  oracle agreement {agreement:.2f}"
    )
    if args.trace is not None:
      name = f"seed_{outcome.seed:04d}"
      args.trace.mkdir(parents=True, exist_ok=True)
      np.savez(args.trace / f"{name}.npz", step_dt=step_dt, **trace.arrays())
      draw(
        trace, args.trace / f"{name}.png", step_dt,
        f"seed {outcome.seed}  success {int(outcome.success)}  progress {outcome.progress:.2f}  "
        f"{stepping}  switch after {args.switch_after}",
      )
  known = [value for value in agreements if np.isfinite(value)]
  if known:
    report["oracle_agreement"] = float(np.mean(known))
    print(f"oracle agreement {report['oracle_agreement']:.3f}")
  if args.trace is not None:
    print(f"router timelines in {args.trace}")
  print(
    f"success {report['success_rate']:.3f}  progress {report['progress']:.3f}  "
    f"unstable {report['unstable_rate']:.3f}  "
    f"time_to_success {report['time_to_success']:.1f}s  "
    f"tracking {report['tracking_error'] * 1000:.1f} mm"
  )
  if args.out is not None:
    report["experts"] = {str(seed): trace.experts() for seed, trace in policy.traces.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=_json))
    print(f"wrote {args.out}")


if __name__ == "__main__":
  main()
