"""Run a policy in the viewer, and record a Quest demonstration when it misses.

The computer opens the same page as ``eval --view``. Seeds are drawn at random,
not counted up from zero. The headset connects the way ``sim-record`` does and
stands by: the policy keeps the grippers until the episode misses, or until X
on the Quest (or Take over on the page) says to step in.

Either one stops the policy and resets that seed. The Quest then drives the
grippers and the buttons are ``sim-record``'s. A kept demonstration is written
as ``<out>/<time>.npz``, on ``sim-record``'s clock, for the usual export.

  PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.finetune \\
    kavin734/redblocksim_act_20261202_104519 \\
    --task sort --out ~/recordings/finetune --time-limit 30

The computer and the headset both open http://localhost:8012. With the headset
on USB the run keeps the adb reverse in place. Over Wi-Fi, pass ``--cert`` and
``--key``. While the policy plays:

    X          stop it, reset this seed, and hand over
    Y          stand the scene in front of you again

After the reset the left controller starts and the right one ends, as in
``sim-record``:

    trigger    close the jaws
    X          paused: record
    Y          stand the scene in front of you again
    A          recording: keep the episode and go back to the policy
    B          recording: drop the episode and record this seed again

An episode that ends on its own is kept, less its last ``cut`` seconds if it
failed. Success returns to the policy on a new seed. A miss resets this seed
and recording continues. An episode without progress is never kept. Skip on
the page drops the take and starts the policy on a new seed. Stop ends the run.

The grippers float, with no arm. ``--hands right`` is the default. ``left`` or
``both`` fly those grippers, and ``both`` starts each one over its side of the
tray. The demonstration uses that same rig, with the finger servo a person
drives in ``sim-record``.
"""

import sys
from pathlib import Path


def _bridge_sim_packages() -> None:
  """Put the repo venv's packages on the path when MuJoCo is not installed here."""
  try:
    import mujoco  # noqa: F401
  except ModuleNotFoundError:
    root = Path(__file__).resolve().parents[3]
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site = root / ".venv" / "lib" / version / "site-packages"
    if not site.is_dir():
      raise
    # After this environment's own packages, so its torch is the one that loads.
    sys.path.append(str(site))


_bridge_sim_packages()

import argparse
import random
import time
from datetime import datetime
from typing import Any, cast

import mujoco
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from specialist_sim import episode, gripper
from specialist_sim.embodiment import Floating
from specialist_sim.env import ROWWISE, Cfg, Env, Observation, Start
from specialist_sim.episode import Episode, Rows
from specialist_sim.gripper import HANDS
from specialist_sim.handheld import server, xr
from specialist_sim.handheld.server import Page
from specialist_sim.handheld.xr import Inputs
from specialist_sim.scripts.eval import (
  TASKS,
  _above,
  _allow_config_types,
  _build_task,
  _cameras,
  _clock,
  _Overview,
  _parse_cameras,
  _Policy,
  _seed_command,
  _vector_hands,
)

NOTICE = 2.0
RED, GREY = "rgba(190, 25, 20, 0.88)", "rgba(30, 30, 30, 0.8)"
GREEN, AMBER = "rgba(25, 135, 60, 0.9)", "rgba(200, 120, 0, 0.9)"


def _draw_seed(used: set[int]) -> int:
  """A seed this session has not opened yet."""
  while True:
    seed = random.randrange(2**31)
    if seed not in used:
      return seed


def _driven_pose(observation: Observation) -> np.ndarray:
  """The driven hands at the end of ``observation``, ``(driven, 8)``."""
  return np.array(observation.state[0, -1], dtype=np.float64, copy=True)


def _plant(env: Env[Any], qpos: np.ndarray) -> np.ndarray:
  """Stand ``env`` on ``qpos`` when the two rigs match, and hold the hands there.

  The seed draws the same layout, then settle runs on this env's own clock.
  Planting the rollout's opening pose puts the bricks where the policy found
  them. The driven pose is what the next step should send, ``(driven, 8)``.
  """
  if env.model.nq != len(qpos):
    states = gripper.states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)
    return np.array(states[0, env._driven], dtype=np.float64, copy=True)
  env.sim.qpos[0] = qpos
  env.sim.qvel[0] = 0
  env.sim.forward([0], stage=mujoco.mjtStage.mjSTAGE_VEL)
  states = gripper.states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)
  # The step interpolates from the last command. Point it at the planted hands
  # so the first demonstration frame does not drag them back to the settle.
  env._last[0] = states[0]
  return np.array(states[0, env._driven], dtype=np.float64, copy=True)


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
    "policy", type=Path, help="a LeRobot checkpoint directory, or a hub repo id"
  )
  parser.add_argument("--task", choices=TASKS, default="sort")
  parser.add_argument(
    "--mode",
    choices=("drop", "pile"),
    default=None,
    help="sort-lego's tray layout. drop is its default",
  )
  parser.add_argument(
    "--bricks",
    type=int,
    default=None,
    help="bricks sort-lego or sort-lego2 starts on the tray. the default draws 1 to 8",
  )
  parser.add_argument(
    "--seed",
    type=int,
    default=None,
    help="open this seed first. later seeds are random, and the page's seed box can jump",
  )
  parser.add_argument("--time-limit", type=float, default=60.0)
  parser.add_argument(
    "--fps", type=float, default=30.0, help="the rate the policy was trained at"
  )
  parser.add_argument(
    "--cameras",
    default=None,
    help="cameras to show the policy, comma-separated: left, right, overview. "
    "default: every camera the checkpoint has. one left out is sent black",
  )
  parser.add_argument(
    "--hands",
    choices=("right", "left", "both"),
    default="right",
    help="grippers in play, flying with no arm. right is the default. left or "
    "both fly those grippers, and both starts each one over its side of the tray",
  )
  parser.add_argument(
    "--image-key",
    default=None,
    help="one camera, the same as --cameras with a single name",
  )
  parser.add_argument(
    "--image-size", type=int, default=None, help="render size; default: the policy's"
  )
  parser.add_argument("--supersample", type=int, default=2)
  parser.add_argument(
    "--camera-latency",
    type=float,
    default=0.0,
    help="seconds the wrist frame lags the hand state. 0 matches a synced export",
  )
  parser.add_argument("--instruction", default="pick up the red block")
  parser.add_argument("--device", default=None)
  parser.add_argument(
    "--no-hover",
    action="store_true",
    help="start from the task's own hand pose",
  )
  parser.add_argument(
    "--target",
    type=int,
    default=0,
    help="object to hover over, in body order. 0 is the red brick on sort, the cube on pick-place",
  )
  parser.add_argument(
    "--gap",
    type=float,
    default=0.08,
    help="clearance from the object's top to the gripper's lowest point",
  )
  parser.add_argument("--out", type=Path, required=True, help="where demonstrations are written")
  parser.add_argument("--port", type=int, default=8012)
  parser.add_argument("--cert", type=Path, default=None, help="a TLS certificate, to serve over Wi-Fi")
  parser.add_argument("--key", type=Path, default=None, help="its private key")
  parser.add_argument(
    "--cut",
    type=float,
    default=1.0,
    help="seconds a failed demonstration loses from its end",
  )
  args = parser.parse_args()
  if args.time_limit <= 0:
    raise SystemExit("--time-limit is how long the policy gets, in seconds")
  if args.seed is not None and args.seed < 0:
    raise SystemExit("--seed starts at 0")
  if args.gap < 0:
    raise SystemExit("--gap is a clearance, so it stays at 0 or more")
  if args.cut < 0:
    raise SystemExit("--cut is seconds to drop, so it stays at 0 or more")
  if (args.cert is None) != (args.key is None):
    raise SystemExit("pass --cert and --key together")

  task = _build_task(args.task, args.mode, args.bricks)
  device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
  _allow_config_types()
  cfg = PreTrainedConfig.from_pretrained(args.policy)
  cfg.device = device
  policy = get_policy_class(cfg.type).from_pretrained(args.policy, config=cfg)
  cameras, image_hands, state_lens = _cameras(
    cfg, _parse_cameras(args.cameras, args.image_key)
  )
  driven = HANDS if args.hands == "both" else (args.hands,)
  state_dim = (
    int(cfg.robot_state_feature.shape[0]) if cfg.robot_state_feature is not None else 8
  )
  action_dim = int(cfg.action_feature.shape[0]) if cfg.action_feature is not None else 8
  state_hands = _vector_hands(state_dim, driven, "state")
  action_hands = _vector_hands(action_dim, driven, "action")
  pre, post = make_pre_post_processors(
    policy_cfg=cfg,
    pretrained_path=str(args.policy),
    preprocessor_overrides={"device_processor": {"device": device}},
    postprocessor_overrides={"device_processor": {"device": "cpu"}},
  )
  clock = _clock(args.fps, 1)
  height, width = cameras[0].size
  render = args.image_size or (height if height == width else max(height, width))
  policy_env = Env(
    task,
    Cfg(
      clock=clock,
      embodiment=Floating,
      driven=driven,
      image_hands=image_hands or ("right",),
      image_size=render,
      supersample=args.supersample,
      camera_latency=args.camera_latency,
      autoreset=False,
    ),
    num_envs=1,
  )
  # Demonstrations are recorded the way sim-record records them: one row a
  # step, and the finger servo a person closes. The rig and the seed match
  # the rollout, so the npz sits with the other episodes.
  record_env = Env(
    _build_task(args.task, args.mode, args.bricks),
    Cfg(
      clock=ROWWISE,
      embodiment=Floating,
      driven=driven,
      finger=xr.FINGER,
      image_hands=(),
      autoreset=False,
    ),
    num_envs=1,
  )
  overview = (
    _Overview(render, args.supersample)
    if any(camera.name == "overview" and not camera.blank for camera in cameras)
    else None
  )
  wrapped = _Policy(
    policy,
    pre,
    post,
    policy_env,
    cameras,
    state_lens,
    overview,
    driven,
    state_hands,
    action_hands,
    args.instruction,
    1,
  )
  shown = [camera.name for camera in cameras if not camera.blank]
  blank = [camera.name for camera in cameras if camera.blank]
  listed = ", ".join(shown) + (f"  blank {', '.join(blank)}" if blank else "")
  print(f"{args.task} on floating  hands {', '.join(driven)}  cameras {listed}")
  print(f"demonstrations -> {args.out}")
  _run(
    policy_env,
    record_env,
    wrapped,
    driven,
    args.out,
    str(args.policy),
    args.task,
    None if args.seed is None else args.seed,
    args.time_limit,
    args.port,
    args.cert,
    args.key,
    args.cut,
    hover=not args.no_hover,
    target=args.target,
    gap=args.gap,
    hover_hand="right" if "right" in driven else driven[0],
  )


def _run(
  policy_env: Env[Any],
  record_env: Env[Any],
  policy: _Policy,
  driven: tuple[str, ...],
  out: Path,
  checkpoint: str,
  task_name: str,
  first_seed: int | None,
  time_limit: float,
  port: int,
  cert: Path | None,
  key: Path | None,
  cut: float,
  hover: bool,
  target: int,
  gap: float,
  hover_hand: str,
) -> None:
  """Play random seeds until Stop. A miss or an override records this seed."""
  used: set[int] = set()
  anchor = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
  data: mujoco.MjData | None = None
  shown_model: mujoco.MjModel | None = None
  scene_gen = -1
  page: Page | None = None
  mode = "policy"
  seed = 0
  start: Start | None = None
  opened = np.zeros(policy_env.model.nq)
  observation = cast(Observation, None)
  info: dict[str, Any] = {}
  sent = np.zeros((len(driven), 8))
  taken: list[Rows] | None = None
  name = ""
  kept, total = 0, 0.0
  steps, paused, stopped = 0, False, False
  centered = False
  newest: Inputs | None = None
  older: Inputs | None = None
  notice = ("", GREY, 0.0)
  moved = False
  policy_dt = policy_env.cfg.clock.step_dt
  record_dt = ROWWISE.row_dt
  limit = max(1, round(time_limit / policy_dt))

  def notify(headline: str, color: str) -> None:
    nonlocal notice
    notice = (headline, color, time.perf_counter() + NOTICE)

  def stage(env: Env[Any]) -> None:
    nonlocal data, shown_model, scene_gen
    fresh = shown_model is not env.model or scene_gen != env.generation
    if fresh:
      data = mujoco.MjData(env.model)
      shown_model = env.model
      scene_gen = env.generation
    assert data is not None
    data.qpos[:] = env.sim.qpos[0]
    mujoco.mj_forward(env.model, data)
    if fresh and page is not None:
      page.restage(env.model, data.geom_xpos, data.geom_xmat)

  def begin_policy(chosen: int, *, keep_pause: bool = False) -> None:
    nonlocal mode, seed, start, opened, observation, info, steps, paused, moved, taken
    if not keep_pause:
      paused = False
    seed = chosen
    used.add(chosen)
    start = _above(policy_env, chosen, target, gap, hover_hand) if hover else None
    observation, info = policy_env.reset(seed=[chosen], start=start)
    opened = np.array(policy_env.sim.qpos[0], dtype=np.float64, copy=True)
    policy.reset(env_ids=[0], seeds=[chosen])
    steps = 0
    taken = None
    mode = "policy"
    moved = True
    print(f"policy  seed {chosen}")

  def begin_human(reason: str) -> None:
    nonlocal mode, observation, info, sent, taken, name, moved
    progress = float(info["progress"][0])
    print(f"seed {seed}  {reason}  progress {progress:.0%}  demonstration")
    record_env.reset([seed], start=start)
    sent = _plant(record_env, opened)
    _, info = record_env.step(sent[None, None])
    taken = None
    name = ""
    mode = "human"
    moved = True
    notify("Your turn", AMBER)

  def save(rows: list[Rows], headline: str, color: str) -> bool:
    nonlocal kept, total
    progress = float(info["progress"][0])
    if not rows or progress <= 0.0:
      if rows:
        notify("Not kept", GREY)
      return False
    counts = {key: int(value[0]) for key, value in info["counts"].items()}
    episode.save(
      out,
      Episode(
        name,
        episode.joined(rows),
        {
          **record_env.describe(),
          "score": counts,
          "finetune": {"seed": seed, "policy": checkpoint},
        },
      ),
    )
    kept += 1
    total += sum(len(part.state) for part in rows) * record_dt
    notify(f"{headline} #{kept}", color)
    print(f"kept {name}, progress {progress:.2f}")
    return True

  def reset_recording(resume: bool) -> None:
    nonlocal observation, info, sent, taken
    observation, info = record_env.reset([seed], start=start)
    sent = _driven_pose(observation)
    taken = [] if resume else None

  begin_policy(first_seed if first_seed is not None else _draw_seed(used))
  stage(policy_env)
  assert data is not None
  focus = policy_env.task.focus
  page = Page(policy_env.model, data.geom_xpos, data.geom_xmat, focus, port, cert, key)
  scheme = "https" if cert else "http"
  print(f"open {scheme}://localhost:{port}")
  print(f"the headset opens {scheme}://localhost:{port}")
  server.keep_reversed(port)

  due = time.perf_counter()
  resync = True
  while not stopped:
    moved = False
    poll = page.poll()
    inputs = poll.inputs
    if inputs is not None and (newest is None or inputs.at != newest.at):
      older, newest = newest, inputs
    if inputs is not None and not centered:
      anchor, centered = xr.facing(inputs.head, focus), True
    for command in poll.commands:
      print(f"command {command}", flush=True)
      if command == "stop":
        stopped = True
      elif command == "recenter" and inputs is not None:
        anchor = xr.facing(inputs.head, focus)
      elif mode == "policy":
        if command == "pause":
          paused = not paused
        elif command == "reset":
          begin_policy(seed, keep_pause=True)
        elif command == "next":
          begin_policy(_draw_seed(used), keep_pause=True)
        elif command == "record":
          begin_human("override")
        elif command.startswith("seed:"):
          chosen = _seed_command(command)
          if chosen is not None:
            begin_policy(chosen, keep_pause=True)
      elif command == "record" and taken is None:
        taken = []
      elif command == "keep" and taken is not None:
        if save(taken, "Kept", GREEN):
          begin_policy(_draw_seed(used))
        else:
          reset_recording(False)
      elif command == "drop" and taken is not None:
        if taken:
          notify("Dropped", GREY)
        reset_recording(True)
      elif command == "next":
        print(f"skipped seed {seed}")
        begin_policy(_draw_seed(used))

    if stopped:
      break
    if not moved and mode == "policy" and not paused:
      action = policy.predict_action_chunk(observation)
      observation, info = policy_env.step(action)
      steps += 1
      if bool(info["success"][0]):
        print(f"seed {seed}  success  {steps * policy_dt:.1f}s")
        begin_policy(_draw_seed(used))
      elif bool(info["done"][0]) or steps >= limit:
        begin_human("missed")
    elif not moved and mode == "human":
      if inputs is not None:
        now = time.perf_counter()
        for index, hand in enumerate(driven):
          if hand in inputs.hands:
            placed = xr.to_room(anchor, xr.carried(inputs, older, hand, now))
            sent[index] = xr.target(placed, inputs.hands[hand].trigger)
      _, info = record_env.step(sent[None, None])
      if taken is not None:
        if not taken:
          name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        taken.append(record_env.rows(0))
        if info["done"][0]:
          if info["success"][0]:
            save(taken, "Success", GREEN)
            begin_policy(_draw_seed(used))
          else:
            save(taken[: -round(cut / record_dt) or None], "Failed", AMBER)
            reset_recording(True)

    stage(policy_env if mode == "policy" else record_env)
    assert data is not None
    headline, color, until = notice
    if time.perf_counter() >= until:
      if mode == "human" and taken is not None:
        headline, color = f"REC {len(taken) * record_dt:5.1f} s", RED
      elif mode == "human" or paused:
        headline, color = "Paused", GREY if mode == "human" else AMBER
      else:
        headline, color = "Policy", GREEN
    if mode == "policy":
      detail = (
        f"{task_name}   seed {seed}   {steps * policy_dt:.1f}s / {time_limit:.0f}s"
        f"   {float(info['progress'][0]):.0%}   {kept} kept"
      )
      buttons = "X take over · Y recenter"
      controls: list[dict[str, Any]] = [
        {"name": "seed", "label": "seed", "input": "number", "value": seed},
        {"name": "pause", "label": "Play" if paused else "Pause"},
        {"name": "reset", "label": "Reset"},
        {"name": "next", "label": "Next"},
        {"name": "record", "label": "Take over"},
        {"name": "stop", "label": "Stop"},
      ]
    else:
      detail = f"{task_name}   seed {seed}   {kept} kept · {total / 60:.1f} min"
      buttons = "X record · Y recenter" if taken is None else "A keep · B drop"
      controls = [
        {"name": "record", "label": "Record"},
        {"name": "keep", "label": "Keep"},
        {"name": "drop", "label": "Drop"},
        {"name": "next", "label": "Skip"},
        {"name": "stop", "label": "Stop"},
      ]
    page.show(
      data.geom_xpos,
      data.geom_xmat,
      anchor,
      {
        "headline": headline,
        "color": color,
        "detail": detail,
        "buttons": buttons,
        "progress": float(info["progress"][0]),
        "ended": until,
        "controls": controls,
      },
    )
    period = policy_dt if mode == "policy" else record_dt
    now = time.perf_counter()
    if resync or moved:
      due = now
      resync = False
    else:
      due += period
      wait = due - now
      if wait > 0:
        time.sleep(wait)
      elif wait < -0.1:
        due = time.perf_counter()
  print("stopped")


if __name__ == "__main__":
  main()
