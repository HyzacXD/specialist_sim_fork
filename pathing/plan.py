"""A path plan: stages in an object's frame, and the setpoint they become.

``z`` is where the fingertips sit above the target's origin, in meters, world
up. ``x`` and ``y`` are meters in the target's heading, ``x`` along the
heading. The tag is placed higher than the fingertips by the finger reach the
player measures, so a stage does not have to know the gripper.

``yaw`` ``match`` turns the open jaws with the target, then adds
``yaw_offset`` degrees. The jaws are the same pose turned halfway around, so
the hand takes whichever of those two is closer to where it already points.
``fixed`` uses only the offset: 0 keeps the fingers down and the lens toward
+x. The jaw is ``open``, ``shut``, or an opening in radians.

``frame`` ``target`` measures ``x, y, z`` in the body's frame. ``absolute``
reads them as the fingertip in the world. ``home`` sends the hand back to the
pose it had at the start of the episode.

``motion`` ``linear`` holds a constant speed. ``ease`` spreads that same
duration on a minimum-jerk curve, so the hand starts and stops at rest.

A ``match`` yaw follows the target's face, not only its heading: the grasp
reference axis is the target's local +x while that axis lies mostly flat
(flat, upside down, or rolled onto a side about its length, as the pile
spawns), and the most horizontal remaining axis when +x stands near
vertical, where its floor heading is meaningless. ``seat`` replaces ``z``
on a stage: the fingertips sit that many meters above the target's top
face, read from which face is up, so a brick on its side (27 mm over its
middle) is not descended to as if it lay flat (19 mm).
"""

import json
import re
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from specialist_sim import rotation
from specialist_sim.gripper import OPEN, SHUT

_KINDS = ("object", "anchor")
_SELECTS = ("nearest", "first", "same", "top")
_YAWS = ("match", "fixed")
_FRAMES = ("target", "absolute", "home")
_HANDS = ("left", "right")
_COLORS = ("red", "blue", "same")
_MOTIONS = ("linear", "ease")
EXPERTS = ("pickup", "sort")


@dataclass(frozen=True)
class ClearOf:
  """Skip a candidate whose plan position is within ``radius`` of ``name``."""

  name: str
  radius: float


@dataclass(frozen=True)
class Stage:
  """One pose the hand holds, then moves on from."""

  name: str
  kind: str = "object"
  color: str | None = None
  target: str = ""
  select: str = "nearest"
  x: float = 0.0
  y: float = 0.0
  z: float = 0.08
  yaw: str = "match"
  yaw_offset: float = 0.0
  x_half: float = 0.0
  y_half: float = 0.0
  z_half: float = 0.0
  yaw_half: float = 0.0
  x_name: str = ""
  y_name: str = ""
  z_name: str = ""
  yaw_name: str = ""
  opening: str | float = "open"
  freeze: bool = True
  frame: str = "target"
  clear_of: tuple[ClearOf, ...] = ()
  expert: str | None = None
  """``pickup`` or ``sort`` from this stage on, for this hand. ``None`` keeps the
  hand's earlier one. A plan with none records no expert label."""
  seat: float | None = None
  """Meters the fingertips sit above the target's top face, face up read from
  the target's pose. ``None`` uses ``z`` above the target's origin instead."""


@dataclass(frozen=True)
class Run:
  """Stages played in order. ``repeat`` picks another object and plays them again.

  ``start`` is when the run begins, in seconds from the episode start. ``None``
  begins when this hand is free. The same start on both hands begins them
  together. A later start begins then, whether or not anything else has finished.
  """

  name: str
  hand: str = "right"
  start: float | None = None
  repeat: bool = False
  stages: tuple[Stage, ...] = ()


@dataclass(frozen=True)
class Plan:
  """Everything the player needs beside the live room."""

  task: str
  fields: dict[str, Any]
  hand: str = "right"
  speed: float = 0.25
  turn: float = 2.5
  arrive: float = 0.008
  arrive_yaw: float = 0.15
  hold: float = 0.35
  grip_time: float = 0.25
  seconds: float = 45.0
  motion: str = "linear"
  vary: dict[str, float] = field(default_factory=dict)
  runs: tuple[Run, ...] = ()

  def to_dict(self) -> dict[str, Any]:
    return {
      "task": self.task,
      "fields": self.fields,
      "hand": self.hand,
      "speed": self.speed,
      "turn": self.turn,
      "arrive": self.arrive,
      "arrive_yaw": self.arrive_yaw,
      "hold": self.hold,
      "grip_time": self.grip_time,
      "seconds": self.seconds,
      "motion": self.motion,
      **({"vary": self.vary} if self.vary else {}),
      "runs": [
        {
          "name": run.name,
          "hand": run.hand,
          "start": run.start,
          "repeat": run.repeat,
          "stages": [_stage_dict(stage) for stage in run.stages],
        }
        for run in self.runs
      ],
    }

  @classmethod
  def from_dict(cls, raw: dict[str, Any]) -> Plan:
    """Read ``raw``. A missing knob takes the default. A bad one raises ``ValueError``."""
    if not isinstance(raw, dict):
      raise ValueError("a plan is a JSON object")
    task = _text(raw, "task")
    fields = raw.get("fields", {})
    if not isinstance(fields, dict):
      raise ValueError("fields is a JSON object of the task's own knobs")
    hand = str(raw.get("hand", "right"))
    if hand not in _HANDS:
      raise ValueError(f"hand is {' or '.join(_HANDS)}")
    motion = str(raw.get("motion", "linear"))
    if motion not in _MOTIONS:
      raise ValueError(f"motion is {' or '.join(_MOTIONS)}")
    runs = raw.get("runs", [])
    if not isinstance(runs, list) or len(runs) == 0:
      raise ValueError("a plan needs at least one run")
    vary = _vary(raw.get("vary", {}))
    plan = cls(
      task=task,
      fields=dict(fields),
      hand=hand,
      speed=_positive(raw, "speed", 0.25),
      turn=_positive(raw, "turn", 2.5),
      arrive=_nonnegative(raw, "arrive", 0.008),
      arrive_yaw=_nonnegative(raw, "arrive_yaw", 0.15),
      hold=_nonnegative(raw, "hold", 0.35),
      grip_time=_positive(raw, "grip_time", 0.25),
      seconds=_positive(raw, "seconds", 45.0),
      motion=motion,
      vary=vary,
      runs=tuple(_run(run, hand) for run in runs),
    )
    _check_starts(plan.runs)
    _check_vary(plan)
    return plan


def hand_order(plan: Plan, hand: str) -> list[int]:
  """This hand's runs, timed ones by their start and the rest in list order."""
  indexed = [index for index, run in enumerate(plan.runs) if run.hand == hand]
  timed = [index for index in indexed if plan.runs[index].start is not None]
  timed.sort(key=lambda index: (float(plan.runs[index].start or 0.0), index))
  floating = [index for index in indexed if plan.runs[index].start is None]
  return timed + floating


def load(path: Path) -> Plan:
  """The plan at ``path``."""
  try:
    raw = json.loads(path.read_text())
  except json.JSONDecodeError as error:
    raise ValueError(f"{path.name} is not JSON: {error}") from error
  return Plan.from_dict(raw)


def dump(path: Path, plan: Plan) -> None:
  """Write ``plan`` as JSON."""
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(plan.to_dict(), indent=2) + "\n")


def opening_of(value: str | float) -> float:
  """The jaw angle a stage asks for, in radians."""
  if value == "open":
    return float(OPEN)
  if value == "shut":
    return float(SHUT)
  try:
    return float(value)
  except (TypeError, ValueError) as error:
    raise ValueError("opening is open, shut, or radians") from error


def heading(quat: np.ndarray) -> float:
  """The yaw, radians, of a pose's own +x projected onto the floor."""
  forward = rotation.rotate(np.asarray(quat, np.float64), np.array([1.0, 0.0, 0.0]))
  return float(np.arctan2(forward[1], forward[0]))


def up_axis(quat: np.ndarray) -> int:
  """Which local axis (0, 1, or 2) stands most aligned with world up.

  That is the face that is up: a brick's studs face is axis 2 (flat when it
  points up, upside down when it points down), a long side face is axis 1.
  """
  axes = rotation.to_matrix(np.asarray(quat, np.float64))
  return int(np.argmax(np.abs(axes[2, :])))


def grasp_yaw(quat: np.ndarray) -> float:
  """The yaw, radians, a top-down grasp aligns to: the floor heading of the
  target's grasp reference axis.

  The reference is the target's local +x, the long axis of the bricks here,
  whenever that axis lies mostly flat -- flat, upside down, and rolled onto
  a side about its length all keep +x horizontal, so this is the brick's
  heading and the jaws close across whichever horizontal axis the roll left
  across. When +x stands near vertical its projection has no heading, and
  the most horizontal of the remaining axes is the reference instead.
  """
  axes = rotation.to_matrix(np.asarray(quat, np.float64))
  ref = 0
  if abs(float(axes[2, 0])) > 0.85:
    ref = 1 + int(np.argmin(np.abs(axes[2, 1:])))
  forward = axes[:2, ref]
  if float(np.linalg.norm(forward)) < 1e-6:
    return 0.0
  return float(np.arctan2(forward[1], forward[0]))


def jaw_yaw(quat: np.ndarray) -> float:
  """The yaw, radians, of a fingers-down hand: where its lens points on the floor."""
  lens = rotation.rotate(np.asarray(quat, np.float64), np.array([0.0, 0.0, 1.0]))
  return float(np.arctan2(lens[1], lens[0]))


def nearest_yaw(current: float, target: float) -> float:
  """``target`` or a half turn from it, whichever sits closer to ``current``.

  Turned halfway around, the fingers swap and the lens points the other way.
  The pinch is the same, so matching a brick can take either heading.
  """
  half = np.pi / 2.0
  delta = (target - current + half) % np.pi - half
  return float(current + delta)


def fingers_down(yaw: float) -> np.ndarray:
  """Fingers along world -z, then turned ``yaw`` radians about world z."""
  down = rotation.pointing(np.array([0.0, 0.0, -1.0]))
  turn = rotation.exp(np.array([0.0, 0.0, yaw]))
  return rotation.multiply(turn, down)


def plant(
  pose: np.ndarray, stage: Stage, reach: float, facing: float | None = None
) -> np.ndarray:
  """The hand setpoint, ``(8,)``, that puts the fingertips on ``stage`` of ``pose``.

  ``pose`` is the target, ``(7,)``. ``reach`` is how far the tag sits above the
  lowest finger geom when the fingers point down. ``facing`` is the hand's yaw
  now, in radians. A ``match`` stage uses it to pick the closer of the target's
  heading and that heading plus half a turn.
  """
  yaw = grasp_yaw(pose[3:7])
  flat = rotation.exp(np.array([0.0, 0.0, yaw]))
  offset = rotation.rotate(flat, np.array([stage.x, stage.y, 0.0]))
  extra = np.deg2rad(stage.yaw_offset)
  turned = yaw + extra if stage.yaw == "match" else extra
  if stage.yaw == "match" and facing is not None:
    turned = nearest_yaw(facing, turned)
  tag = np.array(
    [
      float(pose[0] + offset[0]),
      float(pose[1] + offset[1]),
      float(pose[2] + stage.z + reach),
    ]
  )
  return np.concatenate([tag, fingers_down(float(turned)), [opening_of(stage.opening)]])


def goal_of(
  stage: Stage,
  target: np.ndarray | None,
  reach: float,
  facing: float | None,
  home: np.ndarray | None,
) -> np.ndarray:
  """The hand setpoint, ``(8,)``, for ``stage``.

  ``target`` is the body's pose, ``(7,)``, in the ``target`` frame. ``home`` is
  the hand's pose at the start of the episode, ``(8,)``. ``absolute`` reads
  ``x, y, z`` as the fingertip in the world. ``home`` sends the hand back to
  where it began, and uses the stage's opening.
  """
  if stage.frame == "home":
    if home is None:
      raise ValueError("a home stage needs the hand's starting pose")
    goal = np.array(home, np.float64, copy=True)
    goal[7] = opening_of(stage.opening)
    return goal
  if stage.frame == "absolute":
    extra = np.deg2rad(stage.yaw_offset)
    if stage.yaw == "match" and target is not None:
      turned = grasp_yaw(target[3:7]) + extra
      if facing is not None:
        turned = nearest_yaw(facing, turned)
    else:
      turned = extra
    tag = np.array([float(stage.x), float(stage.y), float(stage.z) + reach])
    return np.concatenate(
      [tag, fingers_down(float(turned)), [opening_of(stage.opening)]]
    )
  if target is None:
    raise ValueError("a target stage needs the body's pose")
  return plant(target, stage, reach, facing)


def varied(seed: int, key: str, half: float) -> float:
  """One draw in ``[-half, half]``, the same every time for this seed and key."""
  if half <= 0.0:
    return 0.0
  digest = zlib.crc32(f"{int(seed)}:{key}".encode()) & 0xFFFFFFFF
  return float(np.random.default_rng(digest).uniform(-half, half))


def settle(
  stage: Stage,
  plan: Plan,
  seed: int,
  run_i: int,
  stage_i: int,
  cycle: int = 0,
) -> Stage:
  """``stage`` with its x, y, z and yaw drawn for this episode.

  A named spread, ``(^slip)``, uses the same draw on every stage that names
  it, so a reach and the close that follows can miss together. A later stage
  written as a plain number is the correction. The draw is in that stage's
  own axes: along the target's heading, across it, and up. An absolute stage
  draws in the world. The same seed draws the same miss.
  """

  def one(center: float, half: float, name: str, field: str) -> float:
    if name:
      return center + varied(seed, f"{name}:{cycle}", float(plan.vary[name]))
    if half > 0.0:
      return center + varied(seed, f"{run_i}:{stage_i}:{field}:{cycle}", half)
    return center

  return replace(
    stage,
    x=one(stage.x, stage.x_half, stage.x_name, "x"),
    y=one(stage.y, stage.y_half, stage.y_name, "y"),
    z=one(stage.z, stage.z_half, stage.z_name, "z"),
    yaw_offset=one(stage.yaw_offset, stage.yaw_half, stage.yaw_name, "yaw"),
  )


def aims(stage: Stage) -> bool:
  """Whether ``stage`` looks up a body.

  ``home`` goes back to the start. An absolute stage looks one up only to
  match its yaw.
  """
  if stage.frame == "home":
    return False
  if stage.frame == "absolute":
    return stage.yaw == "match" and (stage.target != "" or stage.color is not None)
  return True


def local_offset(pose: np.ndarray, point: np.ndarray, reach: float) -> np.ndarray:
  """Stage ``x, y, z`` that plants the fingertips on ``point`` for ``pose``.

  The inverse of ``plant``'s position. ``pose`` is the target, ``(7,)``.
  ``point`` is where the fingertips should sit, ``(3,)``. ``reach`` is the same
  finger reach ``plant`` adds.
  """
  yaw = grasp_yaw(pose[3:7])
  delta = np.asarray(point[:2], np.float64) - np.asarray(pose[:2], np.float64)
  forward = np.array([np.cos(yaw), np.sin(yaw)])
  side = np.array([-np.sin(yaw), np.cos(yaw)])
  return np.array(
    [
      float(np.dot(delta, forward)),
      float(np.dot(delta, side)),
      float(point[2] - pose[2] - reach),
    ]
  )


def min_jerk(tau: float) -> float:
  """How far along a move ``tau`` (0 to 1) is, on a minimum-jerk curve.

  The hand starts and ends at rest. Halfway through the time it is halfway
  through the move, and the speed peaks in the middle.
  """
  t = float(np.clip(tau, 0.0, 1.0))
  return ((10.0 * t) - (15.0 * t * t) + (6.0 * t * t * t)) * t * t


def blend(start: np.ndarray, goal: np.ndarray, fraction: float) -> np.ndarray:
  """``start`` moved ``fraction`` of the way to ``goal``, both ``(8,)``.

  Position, jaw heading and opening share one fraction, so an eased move
  turns and closes with the same curve it travels on.
  """
  t = float(np.clip(fraction, 0.0, 1.0))
  out = np.array(start, np.float64, copy=True)
  swung = rotation.interpolate(
    np.concatenate([np.zeros(3), np.asarray(start[3:7], np.float64)]),
    np.concatenate([np.zeros(3), np.asarray(goal[3:7], np.float64)]),
    t,
  )
  out[:3] = start[:3] + (goal[:3] - start[:3]) * t
  out[3:7] = swung[3:7]
  out[7] = start[7] + (goal[7] - start[7]) * t
  return out


# Two gripper bounds of 0.123 m, plus a small gap, so the tags stay apart.
GRIPPER_CLEARANCE = 0.25


def bow(
  start: np.ndarray, goal: np.ndarray, obstacle: np.ndarray, radius: float
) -> list[np.ndarray]:
  """Waypoints that keep a straight path outside the sphere around ``obstacle``.

  Empty when the direct segment already clears it. A destination inside the
  sphere shrinks the sphere so that destination stays reachable, and the
  waypoints still go around rather than through the middle.
  """
  start = np.asarray(start, np.float64)
  goal = np.asarray(goal, np.float64)
  obstacle = np.asarray(obstacle, np.float64)
  goal_dist = float(np.linalg.norm(goal - obstacle))
  limit = min(float(radius), max(goal_dist - 1e-3, 0.0))
  if limit <= 1e-3 or float(np.linalg.norm(goal - start)) <= 1e-6:
    return []
  if _segment_clear(start, goal, obstacle, limit):
    return []
  travel = goal - start
  direction = travel / float(np.linalg.norm(travel))
  closest = _closest(start, goal, obstacle)
  offset = closest - obstacle
  span = float(np.linalg.norm(offset))
  if span >= 1e-6:
    away = offset / span
  else:
    away = np.cross(direction, np.array([0.0, 0.0, 1.0]))
    if float(np.linalg.norm(away)) < 1e-6:
      away = np.cross(direction, np.array([1.0, 0.0, 0.0]))
    away = away / float(np.linalg.norm(away))

  def flat(point: np.ndarray) -> np.ndarray:
    relative = point - obstacle
    return np.array([float(np.dot(relative, direction)), float(np.dot(relative, away))])

  def lift(coord: np.ndarray) -> np.ndarray:
    return obstacle + direction * float(coord[0]) + away * float(coord[1])

  def tangents(coord: np.ndarray) -> list[np.ndarray]:
    dist = float(np.linalg.norm(coord))
    if dist <= limit:
      return []
    theta = float(np.arctan2(coord[1], coord[0]))
    phi = float(np.arccos(np.clip(limit / dist, -1.0, 1.0)))
    found = []
    for sign in (1.0, -1.0):
      angle = theta + sign * phi
      found.append(np.array([limit * np.cos(angle), limit * np.sin(angle)], np.float64))
    return found

  start_xy, goal_xy = flat(start), flat(goal)
  best: tuple[float, np.ndarray] | None = None
  for sign in (1.0, -1.0):
    left = [item for item in tangents(start_xy) if float(item[1]) * sign >= -1e-8]
    right = [item for item in tangents(goal_xy) if float(item[1]) * sign >= -1e-8]
    if len(left) == 0 or len(right) == 0:
      continue
    # The chord between the two touch points cuts through the sphere. Their
    # tangent lines meet outside it, and that corner is the waypoint.
    touch = np.stack([left[0], right[0]])
    if abs(float(np.linalg.det(touch))) < 1e-8:
      continue
    corner = np.linalg.solve(touch, np.array([limit * limit, limit * limit]))
    via = lift(corner)
    if not (
      _segment_clear(start, via, obstacle, limit)
      and _segment_clear(via, goal, obstacle, limit)
    ):
      continue
    length = float(np.linalg.norm(via - start) + np.linalg.norm(goal - via))
    if best is None or length < best[0]:
      best = (length, via)
  if best is not None:
    return [best[1]]
  # Already inside the sphere: step straight out, then the move can continue.
  outward = flat(start)
  if float(np.linalg.norm(outward)) < 1e-6:
    outward = np.array([0.0, 1.0])
  outward = outward / float(np.linalg.norm(outward)) * limit
  return [lift(outward)]


def _closest(start: np.ndarray, goal: np.ndarray, point: np.ndarray) -> np.ndarray:
  """The point on segment ``start``–``goal`` nearest ``point``."""
  delta = goal - start
  length = float(np.dot(delta, delta))
  if length <= 1e-12:
    return np.array(start, np.float64, copy=True)
  share = float(np.clip(np.dot(point - start, delta) / length, 0.0, 1.0))
  return start + delta * share


def _segment_clear(
  start: np.ndarray, goal: np.ndarray, obstacle: np.ndarray, radius: float
) -> bool:
  """Whether segment ``start``–``goal`` stays outside the sphere."""
  return (
    float(np.linalg.norm(_closest(start, goal, obstacle) - obstacle)) >= radius - 1e-3
  )


def point_along(points: list[np.ndarray], distance: float) -> np.ndarray:
  """The point ``distance`` meters along the polyline ``points``."""
  remaining = max(0.0, float(distance))
  for start, goal in zip(points, points[1:], strict=False):
    delta = np.asarray(goal, np.float64) - np.asarray(start, np.float64)
    leg = float(np.linalg.norm(delta))
    if leg <= 1e-8:
      continue
    if remaining <= leg:
      return np.asarray(start, np.float64) + delta * (remaining / leg)
    remaining -= leg
  return np.array(points[-1], np.float64, copy=True)


def travel_time(
  start: np.ndarray, goal: np.ndarray, speed: float, turn: float, grip_rate: float
) -> float:
  """Seconds a constant-speed move from ``start`` to ``goal`` would take.

  The eased curve uses the same duration, so its average speed matches
  ``speed`` and the jaw and the heading still finish with the hand.
  """
  dist = float(np.linalg.norm(goal[:3] - start[:3]))
  angle = _angle(start[3:7], goal[3:7])
  grip = abs(float(goal[7] - start[7]))
  return max(dist / speed, angle / turn, grip / grip_rate, 1e-3)


def approach(
  current: np.ndarray,
  goal: np.ndarray,
  speed: float,
  turn: float,
  grip_rate: float,
  dt: float,
) -> np.ndarray:
  """``current`` moved toward ``goal`` for ``dt`` seconds, without overshooting.

  ``speed`` is meters a second, ``turn`` radians a second, ``grip_rate`` opening
  radians a second.
  """
  out = np.array(current, np.float64, copy=True)
  delta = goal[:3] - current[:3]
  dist = float(np.linalg.norm(delta))
  step = speed * dt
  if dist <= step:
    out[:3] = goal[:3]
  else:
    out[:3] = current[:3] + delta * (step / dist)
  angle = _angle(current[3:7], goal[3:7])
  fraction = 1.0 if angle < 1e-8 else min(1.0, (turn * dt) / angle)
  swung = rotation.interpolate(
    np.concatenate([np.zeros(3), np.asarray(current[3:7], np.float64)]),
    np.concatenate([np.zeros(3), np.asarray(goal[3:7], np.float64)]),
    fraction,
  )
  out[3:7] = swung[3:7]
  gap = float(goal[7] - current[7])
  room = grip_rate * dt
  if abs(gap) <= room:
    out[7] = goal[7]
  else:
    out[7] = current[7] + np.sign(gap) * room
  return out


def arrived(hand: np.ndarray, goal: np.ndarray, dist: float, yaw: float) -> bool:
  """Whether ``hand`` is within ``dist`` meters and ``yaw`` radians of ``goal``.

  A jaw asked to close (opening at or under 0.05 rad) counts as there: a brick
  between the pads stops it short of shut. An opening jaw has to actually open.
  """
  jaw = float(goal[7]) <= 0.05 or abs(float(hand[7] - goal[7])) <= 0.05
  return bool(
    np.linalg.norm(hand[:3] - goal[:3]) <= dist
    and _angle(hand[3:7], goal[3:7]) <= yaw
    and jaw
  )


def _angle(a: np.ndarray, b: np.ndarray) -> float:
  relative = rotation.multiply(
    rotation.conjugate(np.asarray(a, np.float64)), np.asarray(b, np.float64)
  )
  return float(np.linalg.norm(rotation.log(relative)))


def _stage_dict(stage: Stage) -> dict[str, Any]:
  expert = {} if stage.expert is None else {"expert": stage.expert}
  seat = {} if stage.seat is None else {"seat": stage.seat}
  return {
    "name": stage.name,
    "kind": stage.kind,
    "color": stage.color,
    "target": stage.target,
    "select": stage.select,
    "x": _offset_text(stage.x, stage.x_half, stage.x_name),
    "y": _offset_text(stage.y, stage.y_half, stage.y_name),
    "z": _offset_text(stage.z, stage.z_half, stage.z_name),
    "yaw": stage.yaw,
    "yaw_offset": _offset_text(stage.yaw_offset, stage.yaw_half, stage.yaw_name),
    "opening": stage.opening,
    "freeze": stage.freeze,
    "frame": stage.frame,
    "clear_of": [{"name": item.name, "radius": item.radius} for item in stage.clear_of],
    **expert,
    **seat,
  }


def _check_starts(runs: tuple[Run, ...]) -> None:
  """One hand cannot begin two runs at the same instant."""
  seen: dict[str, list[float]] = {hand: [] for hand in _HANDS}
  for run in runs:
    if run.start is None:
      continue
    if any(abs(run.start - earlier) < 1e-6 for earlier in seen[run.hand]):
      raise ValueError(
        f"run {run.name!r} starts at {run.start:g}s, and the {run.hand} hand already does"
      )
    seen[run.hand].append(run.start)


def _run(raw: Any, default_hand: str) -> Run:
  if not isinstance(raw, dict):
    raise ValueError("a run is a JSON object")
  stages = raw.get("stages", [])
  if not isinstance(stages, list) or len(stages) == 0:
    raise ValueError(f"run {raw.get('name', '')!r} needs at least one stage")
  built = tuple(_stage(stage) for stage in stages)
  if built[0].select == "same":
    raise ValueError(
      f"run {raw.get('name', '')!r} has to pick a target before a stage can say same"
    )
  hand = str(raw.get("hand", default_hand))
  if hand not in _HANDS:
    raise ValueError(f"hand is {' or '.join(_HANDS)}")
  if "start" not in raw or raw.get("start") is None:
    start = None
  else:
    start = float(raw["start"])
    if start < 0:
      raise ValueError("start stays at 0 or more")
  return Run(
    name=_text(raw, "name"),
    hand=hand,
    start=start,
    repeat=bool(raw.get("repeat", False)),
    stages=built,
  )


def _stage(raw: Any) -> Stage:
  if not isinstance(raw, dict):
    raise ValueError("a stage is a JSON object")
  kind = str(raw.get("kind", "object"))
  select = str(raw.get("select", "nearest"))
  yaw = str(raw.get("yaw", "match"))
  frame = str(raw.get("frame", "target"))
  if kind not in _KINDS:
    raise ValueError(f"kind is {' or '.join(_KINDS)}")
  if select not in _SELECTS:
    raise ValueError(f"select is {', '.join(_SELECTS)}")
  if yaw not in _YAWS:
    raise ValueError(f"yaw is {' or '.join(_YAWS)}")
  if frame not in _FRAMES:
    raise ValueError(f"frame is {' or '.join(_FRAMES)}")
  color = raw.get("color")
  if color == "":
    color = None
  if color is not None and color not in _COLORS:
    raise ValueError(f"color is red, blue, same, or empty, not {color!r}")
  target = str(raw.get("target", ""))
  if frame == "target" and select != "same" and kind == "anchor" and target == "":
    raise ValueError(f"stage {raw.get('name', '')!r} needs a target name")
  if (
    frame == "target"
    and select != "same"
    and kind == "object"
    and target == ""
    and color is None
  ):
    raise ValueError(f"stage {raw.get('name', '')!r} needs a color or a target name")
  opening = raw.get("opening", "open")
  if opening not in ("open", "shut") and not isinstance(opening, (int, float)):
    raise ValueError("opening is open, shut, or radians")
  clear = raw.get("clear_of", [])
  if not isinstance(clear, list):
    raise ValueError("clear_of is a list")
  expert = raw.get("expert")
  if expert == "":
    expert = None
  if expert is not None and expert not in EXPERTS:
    raise ValueError(f"expert is {' or '.join(EXPERTS)}, or empty, not {expert!r}")
  seat_raw = raw.get("seat")
  seat: float | None
  if seat_raw is None or seat_raw == "":
    seat = None
  elif isinstance(seat_raw, bool) or not isinstance(seat_raw, (int, float)):
    raise ValueError("seat is meters above the target's top face, or empty")
  else:
    seat = float(seat_raw)
    if not -0.1 <= seat <= 0.5:
      raise ValueError("seat stays between -0.1 and 0.5 meters")
  x, x_half, x_name = _offset(raw.get("x", 0.0), 0.0)
  y, y_half, y_name = _offset(raw.get("y", 0.0), 0.0)
  z, z_half, z_name = _offset(raw.get("z", 0.08), 0.08)
  yaw_offset, yaw_half, yaw_name = _offset(raw.get("yaw_offset", 0.0), 0.0)
  return Stage(
    name=_text(raw, "name"),
    kind=kind,
    color=None if color is None else str(color),
    target=target,
    select=select,
    x=x,
    y=y,
    z=z,
    yaw=yaw,
    yaw_offset=yaw_offset,
    x_half=x_half,
    y_half=y_half,
    z_half=z_half,
    yaw_half=yaw_half,
    x_name=x_name,
    y_name=y_name,
    z_name=z_name,
    yaw_name=yaw_name,
    opening=opening if isinstance(opening, str) else float(opening),
    freeze=bool(raw.get("freeze", True)),
    frame=frame,
    clear_of=tuple(_clear(item) for item in clear),
    expert=None if expert is None else str(expert),
    seat=seat,
  )


def _clear(raw: Any) -> ClearOf:
  if not isinstance(raw, dict):
    raise ValueError("clear_of entries are objects with a name and a radius")
  radius = float(raw.get("radius", 0.0))
  if radius < 0:
    raise ValueError("a clear_of radius stays at 0 or more")
  return ClearOf(name=_text(raw, "name"), radius=radius)


def _offset(raw: Any, default: float) -> tuple[float, float, str]:
  """Center, private ± half, and a shared vary name.

  ``0.02`` is fixed. ``(^0.01)`` and ``0.02^0.01`` are this field's own ±.
  ``(^slip)`` and ``0.02(^slip)`` add the draw named in the plan's ``vary``.
  """
  if isinstance(raw, bool):
    raise ValueError(f"an offset is a number or (^amount), not {raw!r}")
  if isinstance(raw, (int, float)):
    return float(raw), 0.0, ""
  if not isinstance(raw, str):
    raise ValueError(f"an offset is a number or (^amount), not {raw!r}")
  text = raw.strip().replace(" ", "")
  if text == "":
    return default, 0.0, ""
  named = re.fullmatch(r"([-+0-9.eE]+)?\(\^([A-Za-z_][A-Za-z0-9_]*)\)", text)
  if named:
    center = 0.0 if named.group(1) is None else float(named.group(1))
    return center, 0.0, named.group(2)
  inline = re.fullmatch(r"([-+0-9.eE]+)?(?:\^|\(\^)([-+0-9.eE]+)\)?", text)
  if inline is not None and "^" in text:
    center = 0.0 if inline.group(1) is None else float(inline.group(1))
    half = float(inline.group(2))
    if half < 0.0:
      raise ValueError("a spread stays at 0 or more")
    return center, half, ""
  return float(text), 0.0, ""


def _offset_text(center: float, half: float, name: str) -> float | str:
  """The offset as a number, or as the ``(^ )`` text that parses back."""
  if name:
    return f"(^{name})" if center == 0.0 else f"{_compact(center)}(^{name})"
  if half > 0.0:
    return (
      f"(^{_compact(half)})"
      if center == 0.0
      else f"{_compact(center)}(^{_compact(half)})"
    )
  return center


def _compact(value: float) -> str:
  return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def _vary(raw: Any) -> dict[str, float]:
  """Named ± amounts. ``slip: 0.02`` is 2 cm either way, shared by ``(^slip)``."""
  if not isinstance(raw, dict):
    raise ValueError("vary is a JSON object of a name and its ± amount")
  parsed: dict[str, float] = {}
  for key, value in raw.items():
    if not isinstance(key, str) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) is None:
      raise ValueError(f"vary name {key!r} is a word")
    amount = float(value)
    if amount < 0.0:
      raise ValueError(f"vary {key} stays at 0 or more")
    parsed[key] = amount
  return parsed


def _check_vary(plan: Plan) -> None:
  known = set(plan.vary)
  for run in plan.runs:
    for stage in run.stages:
      for name in (stage.x_name, stage.y_name, stage.z_name, stage.yaw_name):
        if name and name not in known:
          raise ValueError(
            f"stage {stage.name!r} uses (^{name}), and vary has no {name}"
          )


def _text(raw: dict[str, Any], key: str) -> str:
  value = raw.get(key, "")
  if not isinstance(value, str) or value.strip() == "":
    raise ValueError(f"{key} is required")
  return value.strip()


def _positive(raw: dict[str, Any], key: str, default: float) -> float:
  value = float(raw.get(key, default))
  if value <= 0:
    raise ValueError(f"{key} is greater than 0")
  return value


def _nonnegative(raw: dict[str, Any], key: str, default: float) -> float:
  value = float(raw.get(key, default))
  if value < 0:
    raise ValueError(f"{key} stays at 0 or more")
  return value
