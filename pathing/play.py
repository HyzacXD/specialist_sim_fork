"""Play a path plan in the sim and write episodes ``sim-record`` can read.

The setpoint each row is the plan, instead of a Quest controller. The clock, the
finger servo and the episode file are the ones ``sim-record`` uses, so
``sim-state``, replay and the LeRobot export read these runs unchanged.

  uv run python -m pathing.play pathing/plans/sort.json --out recordings/pathing --episodes 5

The desktop page opens unless ``--no-view`` is set, on ``--port`` (8013). A
success keeps recording until nothing is being commanded, and at least
``--min-seconds`` when that is set, then saves itself. If the hands do not
move for 5 seconds before that, the episode fails and deletes itself after 1
second unless you keep it. Other failures do the same. ``--speed`` runs the
sim that many times faster than the wall clock; ``0`` does not wait. Each
saved row is still one real step, so replay and the LeRobot export play it in
real time. ``--no-view`` keeps a success on its own and drops the rest.
"""

import argparse
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from pathing.plan import (
  GRIPPER_CLEARANCE,
  Plan,
  Stage,
  aims,
  approach,
  arrived,
  blend,
  bow,
  goal_of,
  hand_order,
  jaw_yaw,
  load,
  min_jerk,
  opening_of,
  point_along,
  settle,
  travel_time,
)
from pathing.preview import geom_poses
from pathing.targets import (
  Marker,
  aloft,
  describe,
  find,
  gripped,
  holding,
  is_object,
  live_pose,
  marker_color,
  top_half,
  with_lock_color,
)
from pathing.tasks import make_task, score_line
from specialist_sim import episode
from specialist_sim.env import ROWWISE, Cfg, Env, Start
from specialist_sim.episode import Episode
from specialist_sim.gripper import HANDS, OPEN, SHUT, states
from specialist_sim.handheld.xr import FINGER

GREEN = "rgba(25, 135, 60, 0.9)"
AMBER = "rgba(200, 120, 0, 0.9)"
RED = "rgba(190, 25, 20, 0.88)"
_GRIP = abs(float(OPEN) - float(SHUT))
# How far over where it was laid, in meters, a hand's brick must be held when
# the stage that names ``sort`` finishes, for the hand to record sort.
SORT_LIFT = 0.05


@dataclass(frozen=True)
class Outcome:
  """What one seed did."""

  seed: int
  success: bool
  progress: float
  seconds: float
  saved: str | None
  reason: str
  score: str = ""
  counts: dict[str, int] = field(default_factory=dict)

  def to_dict(self) -> dict[str, Any]:
    return {
      "seed": self.seed,
      "success": self.success,
      "progress": self.progress,
      "seconds": self.seconds,
      "saved": self.saved,
      "reason": self.reason,
      "score": self.score,
      "counts": self.counts,
    }


@dataclass
class _Track:
  """One hand, walking the run it has started."""

  run_i: int
  hand: str
  index: int
  stage_i: int = 0
  hold_s: float = 0.0
  settled: bool = False
  armed: bool = False
  done: bool = False
  stuck: bool = False
  snapshot: np.ndarray | None = None
  lock: Marker | None = None
  cycle: tuple[str, int] | None = None
  cycle_held: bool = False
  """Whether this cycle's hand held the cycle's object at some point."""
  blocked_s: float = 0.0
  """Seconds the setpoint has sat at the goal with the hand held off it."""
  tried: set[tuple[str, int]] = field(default_factory=set)
  ease_from: np.ndarray | None = None
  ease_time: float = 0.0
  detour: list[np.ndarray] = field(default_factory=list)
  detour_ready: bool = False
  route: list[np.ndarray] | None = None
  placed: Stage | None = None
  stage_name: str = "holding"
  announced: str = ""


class Player:
  """The stages the hands are on, and the setpoints they are chasing.

  A run begins at its ``start`` time. Both hands can begin at once. A hand
  that is still in an earlier run switches when the next start arrives. When
  a run ends does not decide when another begins.
  """

  def __init__(
    self,
    plan: Plan,
    reach: float | dict[str, float],
    sent: np.ndarray,
    seed: int = 0,
  ) -> None:
    self.plan = plan
    self.seed = int(seed)
    self.reach = reach
    self.sent = np.array(sent, np.float64, copy=True)
    self.home = np.array(sent, np.float64, copy=True)
    self.clock = 0.0
    self.begun: set[int] = set()
    self.by_hand: dict[str, _Track | None] = {hand: None for hand in HANDS}
    self.stuck = False
    self.finished = False
    self.stage_name = "holding"
    self._rate = _GRIP / plan.grip_time
    # The expert each hand's stages last named, and the color of the brick it last locked.
    self.expert: dict[str, str] = {hand: "pickup" for hand in HANDS}
    self.carried: dict[str, str | None] = {hand: None for hand in HANDS}
    # The expert each hand records. ``sort`` waits until the stage that names it
    # has finished, the lift done and its hold over, with the brick still in the
    # pads and off the tray. Until then the hand records pickup, on the way up
    # and after a grasp that closed on nothing. Once there it holds until a
    # stage names pickup, so letting go over the bin does not undo it.
    self.phase: dict[str, str] = {hand: "pickup" for hand in HANDS}
    self._sort_done: dict[str, bool] = {hand: False for hand in HANDS}
    # Repeat cycles per object, so a grasp that closed on a neighbor (or on
    # air) is retried a bounded number of times instead of marking the
    # object tried while it still lies there.
    self._attempts: dict[tuple[str, str, int], int] = {}

  def confirm(self, env: Env[Any]) -> dict[str, str]:
    """Each hand's recorded expert this row."""
    for hand in HANDS:
      named = self.expert[hand]
      if named != "sort":
        self.phase[hand] = named
        continue
      if self.phase[hand] == "sort" or not self._sort_done[hand]:
        continue
      track = self.by_hand[hand]
      if track is not None and aloft(env, hand, track.lock, SORT_LIFT):
        self.phase[hand] = "sort"
    return self.phase

  def command(self, env: Env[Any], dt: float) -> np.ndarray:
    """The setpoint for this row, ``(hands, 8)``, advanced ``dt`` seconds."""
    if self.stuck or self.finished:
      return self.sent
    self.clock += dt
    self._begin(env)
    if self.stuck or self.finished:
      return self.sent
    for track in self.by_hand.values():
      if track is not None and not track.done and not track.stuck:
        self._step(env, dt, track)
    if any(track is not None and track.stuck for track in self.by_hand.values()):
      self.stuck = True
    self.stage_name = "holding" if self._all_done() else self._headline()
    if self._all_done():
      self.finished = True
    return self.sent

  def _schedule(self, hand: str) -> list[int]:
    """This hand's runs, timed ones by their start and the rest in list order."""
    return hand_order(self.plan, hand)

  def _due(self, hand: str) -> int | None:
    """The next run this hand should begin, or ``None`` while its start is ahead."""
    current = self.by_hand[hand]
    for run_i in self._schedule(hand):
      if run_i in self.begun:
        continue
      run = self.plan.runs[run_i]
      if run.start is None:
        if current is None or current.done:
          return run_i
        return None
      if self.clock + 1e-9 >= float(run.start):
        return run_i
      return None
    return None

  def _begin(self, env: Env[Any]) -> None:
    for hand in HANDS:
      run_i = self._due(hand)
      if run_i is None:
        continue
      current = self.by_hand[hand]
      track = _Track(run_i, hand, HANDS.index(hand))
      if current is not None:
        # Objects a repeating run already finished stay skipped. The one this
        # hand is holding does not: the next run is what carries it on.
        track.tried = set(current.tried)
      self.begun.add(run_i)
      self.by_hand[hand] = track
      self._arm(env, track)

  def _all_done(self) -> bool:
    if any(track is not None and track.stuck for track in self.by_hand.values()):
      return False
    return all(index in self.begun for index in range(len(self.plan.runs))) and all(
      track is None or track.done for track in self.by_hand.values()
    )

  def caption(self, env: Env[Any]) -> str:
    """The stage, what each hand is aimed at, and the object its pads are touching."""
    parts = []
    touching = gripped(env)
    for hand in HANDS:
      if hand in touching:
        parts.append(f"{hand} picked up {touching[hand]}")
        continue
      track = self.by_hand.get(hand)
      if track is None or track.lock is None:
        continue
      stage = None if track.done else self._stage(track)
      verb = "reaching"
      if (
        stage is not None
        and opening_of(stage.opening) < (float(OPEN) + float(SHUT)) / 2
      ):
        verb = "holding"
      parts.append(f"{hand} {verb} {describe(env, track.lock)}")
    if len(parts) == 0:
      return self.stage_name
    return f"{self.stage_name}  ·  {'  ·  '.join(parts)}"

  def _headline(self) -> str:
    live = [
      track for track in self.by_hand.values() if track is not None and not track.done
    ]
    if len(live) == 0:
      return "holding"
    if len(live) == 1:
      return live[0].stage_name
    return "  ·  ".join(
      f"{self.plan.runs[track.run_i].name}: {track.stage_name}" for track in live
    )

  def _step(self, env: Env[Any], dt: float, track: _Track) -> None:
    if not track.armed:
      self._arm(env, track)
    stage = self._stage(track)
    if track.stuck or track.done or stage is None:
      return
    if stage.frame == "target" and (track.lock is None or track.snapshot is None):
      return
    if track.cycle is not None and not track.cycle_held:
      probe = Marker(track.cycle[0], track.cycle[1], np.zeros(7))
      track.cycle_held = holding(env, track.hand, probe)
    # A brick in the fingers rises with the hand. Following its live pose makes
    # a lift climb forever and never reach the next stage. Hold the pose from
    # the start of the stage once this hand is the one gripping it.
    facing = jaw_yaw(self.sent[track.index, 3:7])
    target = self._target_pose(env, track, stage)
    goal = goal_of(
      track.placed if track.placed is not None else stage,
      target,
      self._reach(track.hand),
      facing,
      self.home[track.index],
    )
    posed = np.asarray(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
    state = posed[track.index]
    if not track.detour_ready:
      other = posed[1 - track.index, :3]
      track.detour = bow(self.sent[track.index, :3], goal[:3], other, GRIPPER_CLEARANCE)
      track.detour_ready = True
      if track.detour and self.plan.motion == "ease" and track.ease_from is not None:
        # One curve over the whole dodge, so the hand does not stop on the corner.
        track.route = [
          np.array(self.sent[track.index, :3], np.float64, copy=True),
          *[np.array(point, np.float64, copy=True) for point in track.detour],
          np.array(goal[:3], np.float64, copy=True),
        ]
    if track.route is not None:
      track.route[-1] = np.array(goal[:3], np.float64, copy=True)
    aim = goal
    if track.detour and track.route is None:
      aim = np.array(goal, np.float64, copy=True)
      aim[:3] = track.detour[0]
    if track.route is not None and track.ease_from is not None:
      track.ease_time += dt
      length = sum(
        float(np.linalg.norm(track.route[i + 1] - track.route[i]))
        for i in range(len(track.route) - 1)
      )
      duration = max(
        travel_time(track.ease_from, goal, self.plan.speed, self.plan.turn, self._rate),
        length / self.plan.speed,
      )
      sample = blend(track.ease_from, goal, min_jerk(track.ease_time / duration))
      sample[:3] = point_along(
        track.route, min_jerk(track.ease_time / duration) * length
      )
      self.sent[track.index] = sample
    elif self.plan.motion == "ease" and track.ease_from is not None:
      track.ease_time += dt
      duration = travel_time(
        track.ease_from, aim, self.plan.speed, self.plan.turn, self._rate
      )
      self.sent[track.index] = blend(
        track.ease_from, aim, min_jerk(track.ease_time / duration)
      )
    else:
      self.sent[track.index] = approach(
        self.sent[track.index], aim, self.plan.speed, self.plan.turn, self._rate, dt
      )
    if track.detour and track.route is None:
      # A constant-speed move turns the corner only once the command is there.
      # An eased move follows track.route in one curve and does not stop.
      if float(np.linalg.norm(self.sent[track.index, :3] - track.detour[0])) <= 1e-3:
        track.detour.pop(0)
        track.ease_from = np.array(self.sent[track.index], np.float64, copy=True)
        track.ease_time = 0.0
      return
    # A hand the setpoint has reached its goal but contact holds off it (a
    # finger resting on a neighboring brick, say) never arrives. Give such a
    # stage a bounded wait, then move on: the cycle's outcome is judged at
    # the lift, and a failed grasp is retried rather than stalling forever.
    if (
      not track.settled
      and arrived(self.sent[track.index], goal, self.plan.arrive, self.plan.arrive_yaw)
      and float(np.linalg.norm(state[:3] - goal[:3])) <= 0.06
    ):
      track.blocked_s += dt
    else:
      track.blocked_s = 0.0
    if track.blocked_s >= 2.0:
      track.blocked_s = 0.0
      self._complete(env, track)
      return
    # A grip shoves the hand a few millimeters. Once the pose has been reached,
    # the hold keeps counting while the hand stays in that neighborhood.
    if arrived(state, goal, self.plan.arrive, self.plan.arrive_yaw):
      track.settled = True
    near = arrived(
      state, goal, max(self.plan.arrive * 3, 0.02), self.plan.arrive_yaw * 2
    )
    if track.settled and near:
      track.hold_s += dt
      if track.hold_s + 1e-9 >= self.plan.hold:
        self._complete(env, track)
    else:
      track.hold_s = 0.0
      track.settled = False

  def _target_pose(
    self, env: Env[Any], track: _Track, stage: Stage
  ) -> np.ndarray | None:
    """The locked body's pose, when this stage still aims at one."""
    if stage.frame == "home" or track.lock is None or track.snapshot is None:
      return None
    if stage.frame == "absolute" and stage.yaw != "match":
      return None
    carried = holding(env, track.hand, track.lock)
    if stage.freeze or carried:
      return track.snapshot
    return live_pose(env, track.lock)

  def _seat(self, env: Env[Any], track: _Track) -> None:
    """This stage is armed and the hand eases toward it from where it is."""
    stage = self._stage(track)
    track.armed = True
    track.stage_name = "holding" if stage is None else stage.name
    if stage is not None and stage.expert is not None:
      self.expert[track.hand] = stage.expert
      self._sort_done[track.hand] = False
    run = self.plan.runs[track.run_i]
    label = f"{run.name}: {track.stage_name}"
    if label != track.announced:
      print(f"  {label}", flush=True)
      track.announced = label
    track.ease_from = np.array(self.sent[track.index], np.float64, copy=True)
    track.ease_time = 0.0
    track.blocked_s = 0.0
    track.detour = []
    track.detour_ready = False
    track.route = None
    track.placed = (
      None
      if stage is None
      else settle(
        stage, self.plan, self.seed, track.run_i, track.stage_i, len(track.tried)
      )
    )
    if (
      stage is not None
      and stage.seat is not None
      and track.placed is not None
      and track.lock is not None
      and track.snapshot is not None
    ):
      # The fingertips sit above the locked body's top face as it lies now,
      # which face is up setting how far that face is over its middle.
      track.placed = replace(
        track.placed, z=top_half(env, track.lock, track.snapshot) + stage.seat
      )

  def _arm(self, env: Env[Any], track: _Track) -> None:
    """Lock this hand's stage. A run whose first stage matches nothing is skipped."""
    while not track.done and not track.stuck:
      stage = self._stage(track)
      if stage is None:
        track.done = True
        track.stage_name = "holding"
        return
      if not aims(stage):
        self._seat(env, track)
        return
      hand_xy = self.sent[track.index, :2]
      sought = with_lock_color(env, stage, track.lock)
      marker = find(env, sought, hand_xy, self._skip(env, track), track.lock)
      if marker is None and stage.frame == "absolute":
        self._seat(env, track)
        return
      if marker is None:
        if track.stage_i == 0:
          track.done = True
          track.stage_name = "holding"
          return
        track.stuck = True
        track.stage_name = f"no {stage.name}"
        print(f"  stuck: nothing matches {stage.name}", flush=True)
        return
      if stage.select != "same":
        track.lock = marker
      if is_object(env, marker):
        self.carried[track.hand] = marker_color(env, marker)
      if track.cycle is None and is_object(env, marker):
        track.cycle = (marker.kind, marker.index)
      track.snapshot = np.array(marker.pose, np.float64, copy=True)
      self._seat(env, track)
      return

  def _skip(self, env: Env[Any], track: _Track) -> set[tuple[str, int]]:
    """Objects a repeating run already finished, plus a brick the other hand holds.

    An anchor such as the tray stays available. Both hands can aim at it.
    """
    held = set(track.tried)
    for other in self.by_hand.values():
      if other is None or other is track or other.lock is None:
        continue
      if is_object(env, other.lock):
        held.add((other.lock.kind, other.lock.index))
    return held

  def _complete(self, env: Env[Any], track: _Track) -> None:
    stage = self._stage(track)
    if stage is not None and stage.expert == "sort":
      self._sort_done[track.hand] = True
    track.armed = False
    track.snapshot = None
    track.hold_s = 0.0
    track.settled = False
    track.announced = ""
    track.placed = None
    run = self.plan.runs[track.run_i]
    track.stage_i += 1
    if track.stage_i < len(run.stages):
      return
    if run.repeat and track.cycle is not None:
      # A cycle that never held its object (the jaws closed on a neighbor, or
      # on air) leaves it there: try it again, up to a bound, rather than
      # marking it finished while it still matches. The neighbor a failed
      # close did pick up goes to the bin this cycle, which often leaves
      # the object graspable next time.
      key = (track.hand, track.cycle[0], track.cycle[1])
      self._attempts[key] = self._attempts.get(key, 0) + 1
      if track.cycle_held or self._attempts[key] >= 3:
        track.tried.add(track.cycle)
      track.cycle = None
      track.cycle_held = False
      track.lock = None
      track.stage_i = 0
      return
    track.done = True
    track.stage_name = "holding"

  def _stage(self, track: _Track) -> Stage | None:
    stages = self.plan.runs[track.run_i].stages
    if track.stage_i >= len(stages):
      return None
    return stages[track.stage_i]

  def _reach(self, hand: str) -> float:
    if isinstance(self.reach, dict):
      if hand in self.reach:
        return float(self.reach[hand])
      return float(next(iter(self.reach.values())))
    return float(self.reach)


def fingertip_reach(env: Env[Any], hand: str) -> float:
  """How far the lowest finger geom sits below the tag, fingers down and jaws open."""
  from specialist_sim import rotation

  env.reset([0])
  down = rotation.pointing(np.array([0.0, 0.0, -1.0]))
  hands = np.array(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
  index = HANDS.index(hand)
  hands[index, :3] = (0.0, 0.0, 1.0)
  hands[index, 3:7] = down
  hands[index, 7] = opening_of("open")
  laid = env.objects().laid[0].copy()
  env.reset([0], start=Start(hands, laid))
  fingers = [
    i
    for i in range(env.model.nbody)
    if env.model.body(i).name.startswith(f"{hand}_gripper")
    and "finger" in env.model.body(i).name
  ]
  geoms = np.flatnonzero(np.isin(env.model.geom_bodyid, fingers))
  if len(geoms) == 0:
    raise RuntimeError(f"the {hand} gripper has no finger geoms to measure")
  lowest = float(env.sim.geom_xpos[0, geoms, 2].min())
  tag = float(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0, index, 2])
  return tag - lowest


def pack_film(samples: list[dict[str, Any]]) -> dict[str, Any]:
  """Times, captions, scores, and one float32 pose array the editor can play.

  ``experts`` is the ``expert_id`` each frame records, when a stage names an expert.
  """
  if len(samples) == 0:
    return {"times": [], "captions": [], "scores": [], "poses": "", "geoms": 0}
  poses = np.stack([sample["poses"] for sample in samples]).astype(np.float32)
  experts = [sample.get("expert") for sample in samples]
  return {
    "times": [sample["t"] for sample in samples],
    "captions": [sample["caption"] for sample in samples],
    "scores": [sample["score"] for sample in samples],
    "poses": _pack(poses),
    "geoms": int(poses.shape[1]),
    **({} if all(value is None for value in experts) else {"experts": experts}),
  }


def _pack(array: np.ndarray) -> str:
  import base64

  return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode()


def episode_seeds(
  first: int | None, episodes: int, draw: Callable[[], int] | None = None
) -> list[int]:
  """``episodes`` seeds. ``first`` leads when it is set. The rest are random.

  A seed is not repeated in the batch. ``draw`` supplies the random integers,
  so a test can feed a list instead of the clock.
  """
  choose = draw or (lambda: random.randrange(2**31))
  chosen: list[int] = []
  used: set[int] = set()
  if first is not None:
    chosen.append(int(first))
    used.add(int(first))
  while len(chosen) < episodes:
    seed = int(choose())
    if seed in used:
      continue
    used.add(seed)
    chosen.append(seed)
  return chosen


def run_seeds(
  plan_path: Path,
  out: Path,
  seed: int | None,
  episodes: int,
  view: bool = False,
  port: int = 8013,
  film: list[dict[str, Any]] | None = None,
  min_seconds: float = 0.0,
  speed: float = 1.0,
) -> list[Outcome]:
  """Play ``episodes`` seeds.

  ``seed`` is the first one when it is set. Every seed after that is drawn at
  random, not the next integer. With ``view``, a success saves itself once the
  command has stopped, and anything else deletes itself after 1 second unless
  you keep it. Five seconds with the hands unmoved fails the episode first.
  ``min_seconds`` holds a success at least that long. ``speed`` is how many
  simulation seconds pass per wall second while the page is open. ``0`` does
  not wait. The rows stay on the real step clock either way. Without the page,
  a seed is kept once that success has gone still, as fast as the sim will run.
  """
  plan = load(plan_path)
  seeds = episode_seeds(seed, episodes)
  env = Env(
    make_task(plan.task, plan.fields),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  reach = {
    hand: fingertip_reach(env, hand) for hand in sorted({run.hand for run in plan.runs})
  }
  page: Any = None
  if view:
    from specialist_sim.handheld.server import Page

    env.reset([seeds[0]])
    page = Page(
      env.model,
      env.sim.geom_xpos[0],
      env.sim.geom_xmat[0],
      np.asarray(env.task.focus, np.float64),
      port,
      None,
      None,
    )
    print(f"watch at http://localhost:{port}")
    if speed != 1:
      pace = "as fast as it will go" if speed <= 0 else f"{speed:g}× realtime"
      print(f"simulating {pace}; recordings stay on the real row clock")
  outcomes = [
    _episode(
      env,
      plan,
      reach,
      plan_path,
      out,
      chosen,
      page,
      view,
      film if index == 0 else None,
      min_seconds,
      speed,
    )
    for index, chosen in enumerate(seeds)
  ]
  kept = sum(item.success for item in outcomes)
  print(f"kept {kept} of {episodes} episodes")
  return outcomes


def _episode(
  env: Env[Any],
  plan: Plan,
  reach: float,
  plan_path: Path,
  out: Path,
  seed: int,
  page: Any,
  realtime: bool,
  film: list[dict[str, Any]] | None = None,
  min_seconds: float = 0.0,
  speed: float = 1.0,
) -> Outcome:
  _observation, info = env.reset([seed])
  if page is not None:
    page.restage(env.model, env.sim.geom_xpos[0], env.sim.geom_xmat[0])
  meta = env.describe()
  hands = np.array(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
  player = Player(plan, reach, hands, seed)
  phase = _phase(plan, env)
  rows: list[Any] = []
  period = ROWWISE.row_dt
  # A success outlasts the plan's clock until the command has stopped, and at
  # least ``min_seconds``. The extra cap stops a contact that never quite rests.
  span = max(plan.seconds, max(0.0, min_seconds)) + _SETTLE_CAP
  limit = max(1, round(span / period))
  stride = max(1, round(0.1 / period))
  due = time.perf_counter()
  anchor = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
  reason = "timeout"
  choice: str | None = None
  told_hold = False
  told_success = False
  quiet = 0.0
  idle = 0.0
  shown_at = 0.0
  anchor_pose = np.array(
    states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0]
  )

  def _snap(force: bool = False) -> None:
    if film is None:
      return
    taken = len(rows)
    if not force and taken % stride != 0:
      return
    stamp = round(taken * period, 3)
    if film and film[-1]["t"] == stamp:
      return
    counts = _counts(info)
    film.append(
      {
        "t": stamp,
        "caption": player.caption(env),
        "score": score_line(counts, float(info["progress"][0])),
        "poses": geom_poses(env),
        "expert": None if phase is None else (phase.labels[-1] if phase.labels else 0),
      }
    )

  _snap()
  # A hand still being sent somewhere outlives the plan clock, up to two minutes.
  cap = limit + max(1, round(120.0 / period))
  steps = 0
  while steps < cap:
    if page is not None:
      choice = _choice(page)
      if choice is not None:
        break
    if not player.finished and not player.stuck:
      hands = player.command(env, period)
    _observation, info = env.step(hands[None, None])
    rows.append(env.rows(0))
    if phase is not None:
      phase.record(player.confirm(env), player.carried)
    _snap()
    elapsed = len(rows) * period
    driving = not player.finished and not player.stuck
    if _quiet(driving):
      quiet += period
    else:
      quiet = 0.0
    still = quiet + 1e-9 >= _STILL_FOR
    pose = np.array(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
    # Idle is simulation time. A faster ``speed`` reaches these 5 seconds sooner
    # on the wall clock and does not shorten the rows that get saved.
    if not player.begun:
      anchor_pose = pose
      idle = 0.0
    elif _moved(pose, anchor_pose):
      anchor_pose = pose
      idle = 0.0
    else:
      idle += period
    if info["success"][0] and not told_success and not still:
      told_success = True
      print(
        f"  success at {elapsed:.1f}s, recording until the command stops",
        flush=True,
      )
    if (
      not told_hold
      and min_seconds > 0
      and info["success"][0]
      and still
      and elapsed + 1e-9 < min_seconds
    ):
      told_hold = True
      print(
        f"  command stopped at {elapsed:.1f}s, recording to {min_seconds:.0f}s",
        flush=True,
      )
    if page is not None:
      color = GREEN if info["success"][0] else RED if player.stuck else AMBER
      clock = f"{elapsed:5.1f}s"
      if info["success"][0] and not still:
        clock = f"{clock}  ·  success, waiting until the command stops"
      elif told_hold and elapsed + 1e-9 < min_seconds:
        clock = f"{clock}  ·  success, recording to {min_seconds:.0f}s"
      elif idle + 1e-9 >= 1.0 and not info["success"][0]:
        left = max(0.0, _IDLE_FOR - idle)
        clock = f"{clock}  ·  no movement, failing in {max(1, math.ceil(left))}s"
        color = RED
      now = time.perf_counter()
      if _show_frame(speed, now, shown_at):
        _paint(
          page,
          env,
          anchor,
          f"{player.caption(env)}  {clock}",
          color,
          score_line(_counts(info), float(info["progress"][0])),
          float(info["progress"][0]),
          deciding=False,
        )
        shown_at = now
      # Wall wait only. ``rows`` and their timestamps stay one real step apart.
      if realtime:
        wall = _pace(period, speed)
        if wall > 0:
          due += wall
          wait = due - time.perf_counter()
          if wait > 0:
            time.sleep(wait)
          elif wait < -0.1:
            due = time.perf_counter()
    stop = _stop(
      bool(info["success"][0]),
      bool(info["done"][0] and not info["success"][0]),
      bool(info["unstable"][0]),
      bool(player.stuck),
      elapsed,
      plan.seconds,
      min_seconds,
      still,
      idle + 1e-9 >= _IDLE_FOR,
    )
    if stop is not None:
      reason = stop
      if stop == "idle":
        print(f"  no movement for {_IDLE_FOR:.0f}s", flush=True)
      break
    steps += 1
  else:
    if info["success"][0]:
      reason = "success"
  progress = float(info["progress"][0])
  counts = _counts(info)
  scored = score_line(counts, progress)
  seconds = len(rows) * period
  _snap(force=True)
  if page is not None and choice is None:
    auto = _auto(reason)
    if auto is None:
      choice = "keep"
    else:
      wait_s, default = auto
      choice = _await_choice(
        page,
        env,
        anchor,
        _VERDICT.get(reason, reason),
        f"{plan_path.stem}  seed {seed}  {scored}",
        progress,
        wait_s,
        default,
      )
  saved: str | None = None
  keep = choice == "keep" if page is not None else reason == "success"
  if keep and rows:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    name = f"{stamp}_seed{seed}"
    path = episode.save(
      out,
      Episode(
        name,
        episode.joined(rows),
        {
          **meta,
          "score": counts,
          "pathing": {"plan": plan_path.stem, "seed": seed},
          **({} if phase is None else phase.meta()),
        },
      ),
    )
    saved = str(path)
    reason = "kept"
    print(f"seed {seed}  kept {name}  {scored}  {seconds:.1f}s")
  else:
    reason = "deleted" if choice == "delete" else reason
    print(f"seed {seed}  {reason}  {scored}  {seconds:.1f}s")
  return Outcome(
    seed, reason == "kept", progress, round(seconds, 3), saved, reason, scored, counts
  )


def _counts(info: dict[str, Any]) -> dict[str, int]:
  return {key: int(value[0]) for key, value in info["counts"].items()}


def _phase(plan: Plan, env: Env[Any]) -> Any:
  """The expert labeler when a stage names an expert, else ``None``."""
  if not any(stage.expert is not None for run in plan.runs for stage in run.stages):
    return None
  from top1_moe_act.phase import PlanPhase

  return PlanPhase(plan, env, pile=type(env.task).__name__ == "SortPile")


_DELETE_AFTER = 1.0
_IDLE_FOR = 5.0
_IDLE_METERS = 0.002
_IDLE_RADIANS = 0.05
_VIEW_HZ = 30.0
_VERDICT = {
  "success": "Task succeeded.",
  "failed": "Task failed. Keep it?",
  "idle": "No movement for 5s. Keep it?",
  "timeout": "Timed out. Keep it?",
  "stuck": "Stuck. Keep it?",
  "unstable": "Unstable. Keep it?",
}
_CONTROLS = (
  {"name": "keep", "label": "Keep"},
  {"name": "delete", "label": "Delete"},
)


def _choice(page: Any) -> str | None:
  """``keep`` or ``delete`` if the page asked, else ``None``."""
  for command in page.poll().commands:
    if command in ("keep", "delete"):
      return command
  return None


def _paint(
  page: Any,
  env: Env[Any],
  anchor: np.ndarray,
  headline: str,
  color: str,
  detail: str,
  progress: float,
  deciding: bool,
) -> None:
  page.show(
    env.sim.geom_xpos[0],
    env.sim.geom_xmat[0],
    anchor,
    {
      "headline": headline,
      "color": color,
      "detail": detail,
      "progress": progress,
      "buttons": "choose Keep or Delete" if deciding else "Keep · Delete",
      "ended": 0.0,
      "controls": list(_CONTROLS),
    },
  )


_STILL_FOR = 0.75
_SETTLE_CAP = 5.0


def _auto(reason: str) -> tuple[float, str] | None:
  """The page's countdown, or ``None`` when a success is saved at once."""
  if reason == "success":
    return None
  return (_DELETE_AFTER, "delete")


def _pace(period: float, speed: float) -> float:
  """Wall seconds to spend on one row of ``period`` simulation seconds.

  ``speed`` is simulation seconds per wall second. ``1`` matches the row
  clock. ``0`` does not wait. The row that is recorded stays ``period`` long.
  """
  if speed <= 0:
    return 0.0
  return period / speed


def _show_frame(speed: float, now: float, shown_at: float) -> bool:
  """Realtime draws every row. A faster run draws about 30 times a wall second."""
  if 0.0 < speed <= 1.0:
    return True
  return now - shown_at >= 1.0 / _VIEW_HZ


def _moved(now: np.ndarray, then: np.ndarray) -> bool:
  """Whether any hand left ``then``.

  Both are ``(hands, 8)``: position, quaternion, opening. A short hold stays
  under this. Five seconds of it is a stall.
  """
  if float(np.linalg.norm(now[:, :3] - then[:, :3], axis=1).max()) > _IDLE_METERS:
    return True
  dots = np.clip(np.abs(np.sum(now[:, 3:7] * then[:, 3:7], axis=1)), 0.0, 1.0)
  if float((2.0 * np.arccos(dots)).max()) > _IDLE_RADIANS:
    return True
  return bool(float(np.abs(now[:, 7] - then[:, 7]).max()) > _IDLE_RADIANS)


def _quiet(driving: bool) -> bool:
  """Whether this step is no longer commanding a move.

  A plan that is still driving a hand counts as movement, so a rest in the
  middle of a move does not end a success. Once the command has stopped, a
  brick that is still settling does not keep the episode open.
  """
  return not driving


def _stop(
  success: bool,
  failed: bool,
  unstable: bool,
  stuck: bool,
  elapsed: float,
  limit: float,
  min_seconds: float,
  still: bool,
  idle: bool = False,
) -> str | None:
  """Why the episode ends, or ``None`` while it should keep playing.

  A latched success keeps going until the command has stopped, and at least
  ``min_seconds``. A later stuck hand does not undo it. A hard failure or a
  stuck hand ends at once. Five seconds with the hands unmoved, and no
  success yet, is a failure. The plan clock does not cut a move that is still
  being sent.
  """
  if unstable:
    return "unstable"
  if success:
    if still and elapsed + 1e-9 >= min_seconds:
      return "success"
    return None
  if stuck:
    return "stuck"
  if failed:
    return "failed"
  if idle:
    return "idle"
  return None


def _resolved(
  choice: str | None,
  waited: float,
  limit: float | None,
  default: str = "keep",
) -> str | None:
  """The page's choice, or ``default`` once ``waited`` reaches ``limit``."""
  if choice is not None:
    return choice
  if limit is not None and waited >= limit:
    return default
  return None


def _await_choice(
  page: Any,
  env: Env[Any],
  anchor: np.ndarray,
  headline: str,
  detail: str,
  progress: float,
  auto_after: float | None = None,
  auto: str = "keep",
) -> str:
  """Block on the desktop page until Keep or Delete.

  After ``auto_after`` seconds the episode is ``auto`` (``keep`` or
  ``delete``) unless the other button was chosen first. Either button still
  takes it immediately.
  """
  if auto_after is None:
    print(f"  {headline}  Keep or Delete in the page", flush=True)
  elif auto == "delete":
    print(
      f"  {headline}  deleting in {auto_after:.0f}s unless you keep it",
      flush=True,
    )
  else:
    print(f"  {headline}  keeping in {auto_after:.0f}s unless you delete", flush=True)
  opened = time.perf_counter()
  while True:
    waited = time.perf_counter() - opened
    choice = _resolved(_choice(page), waited, auto_after, auto)
    if choice is not None:
      return choice
    shown = headline
    color = AMBER
    if auto_after is not None:
      left = max(0.0, auto_after - waited)
      verb = "deleting" if auto == "delete" else "keeping"
      shown = f"{headline}  {verb} in {max(1, math.ceil(left))}s"
      color = RED if auto == "delete" else GREEN
    _paint(page, env, anchor, shown, color, detail, progress, deciding=True)
    time.sleep(0.05)


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("plan", type=Path, help="a plan JSON file")
  parser.add_argument(
    "--out", type=Path, required=True, help="folder the kept episodes are written to"
  )
  parser.add_argument(
    "--seed",
    type=int,
    default=None,
    help="play this seed first. later episodes are random, not the next integers",
  )
  parser.add_argument(
    "--episodes",
    type=int,
    default=1,
    help="how many episodes to play. without --seed, every one is a random seed",
  )
  parser.add_argument(
    "--view",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="open the desktop page and ask Keep or Delete after each episode",
  )
  parser.add_argument(
    "--port", type=int, default=8013, help="the page's port when the viewer is open"
  )
  parser.add_argument(
    "--min-seconds",
    type=float,
    default=0.0,
    help=(
      "keep recording at least this long after the command has stopped, "
      "before saving. 0 ends a success once nothing is being commanded"
    ),
  )
  parser.add_argument(
    "--speed",
    type=float,
    default=1.0,
    help=(
      "simulation seconds per wall second while the page is open. "
      "1 is realtime. 4 finishes a 20s episode in about 5s of wall time. "
      "0 runs as fast as the sim will go. The saved episode stays on the "
      "real row clock, so replay is not sped up"
    ),
  )
  args = parser.parse_args()
  if args.episodes < 1:
    raise SystemExit("--episodes is at least 1")
  if args.min_seconds < 0:
    raise SystemExit("--min-seconds is at least 0")
  if not math.isfinite(args.speed) or args.speed < 0:
    raise SystemExit("--speed is at least 0")
  run_seeds(
    args.plan,
    args.out,
    args.seed,
    args.episodes,
    args.view,
    args.port,
    min_seconds=args.min_seconds,
    speed=args.speed,
  )


if __name__ == "__main__":
  main()
