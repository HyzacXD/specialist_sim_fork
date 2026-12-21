"""How far each gripper is from its brick at the close, in the jaw frame.

The sample is the first frame the fingers pass the close angle. The brick is
the one the pads were already over. The miss is the distance from the pad
midpoint to the center of the brick, in the jaw's x and y, so a pinch on the
corner costs more than a grip on the middle. With no contact, the distance
along the jaw's z is added too, and so is a shove that pushed the brick before
the pads met. A hand that never closes scores a fixed miss, plus that z gap
when it had already lined up over a brick.

Pads on the brick at that middle take off a grip bonus. It is larger than a
right angle of yaw, so a centered hold beats a touch that only barely counts.
The yaw of the finger axis is added only inside that middle, as millimeters
along the brick's long half. Half a turn matches the brick, and the error is
how far the fingers are from that. A right angle is as far off as it gets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from specialist_sim import gripper, rotation
from specialist_sim.env import Env
from specialist_sim.gripper import HANDS

# The fingers are closing once the opening falls through this. Open is 0.70,
# shut is -0.15, so the pads have not met yet.
CLOSE = 0.25
# Horizontal distance at which a hand is treated as descending on a brick.
LOCK = 0.08
# A hand that never closes. About the slip that misses this brick.
MISS = 0.04
# Taken off the error when a pad is touching the brick, but not at its middle.
CONTACT_BONUS = 0.005
# The pad midpoint is over the middle of the brick inside this. A corner of the
# scaled brick is farther out. Yaw is charged only inside it, so the search
# reaches the brick before it spends the score on a twist.
CENTER = 0.02
# Taken off when the pads are holding the brick at that middle. A right angle
# of yaw is about 5 cm, and a corner touch only gets CONTACT_BONUS, so a
# centered hold still wins with the fingers square to the brick.
GRIP_BONUS = 0.06
# The brick's long half-length. A right-angle yaw, the worst alignment, is this
# times π/2, about 5 cm, so it sits on the same scale as the position error.
YAW_ARM = 0.03175
# Brick travel, before contact, that counts as a shove.
SHOVE = 0.01
# Seconds after the close in which a pad can still meet the brick.
HOLD = 0.5


@dataclass
class _Hand:
  name: str
  brick: int | None = None
  lock_xy: np.ndarray | None = None
  opening: float | None = None
  sampled: bool = False
  error: float = MISS
  vertical: float = 0.0
  yaw: float | None = None
  approach: float | None = None
  approach_yaw: float | None = None
  approach_xy: float | None = None
  contact: bool = False
  shove: float = 0.0
  after: int = 0
  finished: bool = False


@dataclass
class GraspScore:
  """The mean jaw-frame distance, in meters, and one entry per driven hand."""

  error: float
  hands: dict[str, float]
  contact: dict[str, bool]
  high: dict[str, bool]
  yaw_deg: dict[str, float | None]

  def line(self) -> str:
    """One hand per phrase: millimeters, whether it touched, and the yaw."""
    parts = []
    for name, error in self.hands.items():
      if self.contact[name]:
        mark = " contact"
      elif self.high[name]:
        mark = " high"
      else:
        mark = ""
      yaw = self.yaw_deg[name]
      angle = f" {yaw:.0f}°" if yaw is not None else ""
      parts.append(f"{name} {error * 1000:.1f} mm{mark}{angle}")
    return "  ".join(parts)


@dataclass
class GraspScorer:
  """Watch one episode. Call ``update`` after every control step."""

  driven: tuple[str, ...]
  step_dt: float
  hands: list[_Hand] = field(default_factory=list)

  def reset(self) -> None:
    self.hands = [_Hand(name) for name in self.driven]

  def update(self, env: Env) -> None:
    state = gripper.states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0]
    objects = env.objects()
    bricks = _bricks(env)
    poses = objects.poses[0]
    held = objects.held[0]
    for hand in self.hands:
      if hand.finished:
        continue
      index = HANDS.index(hand.name)
      opening = float(state[index, 7])
      if not bricks:
        hand.opening = opening
        continue
      pad = _pad(env, hand.name)
      quat = np.asarray(env.sim.xquat[0, env.hands[index].tag], np.float64)
      if hand.brick is None and opening > CLOSE and bricks:
        nearest, distance = _nearest(pad, poses, bricks)
        if distance <= LOCK:
          hand.brick = nearest
          hand.lock_xy = poses[nearest, :2].copy()
      if hand.brick is not None and not hand.sampled:
        local = _jaw_local(quat, pad, poses[hand.brick, :3])
        _remember_approach(hand, local, _yaw_off(quat, poses[hand.brick, 3:7]))
      if (
        not hand.sampled
        and hand.opening is not None
        and hand.opening > CLOSE >= opening
      ):
        brick = (
          hand.brick if hand.brick is not None else _nearest(pad, poses, bricks)[0]
        )
        hand.brick = brick
        if hand.lock_xy is None:
          hand.lock_xy = poses[brick, :2].copy()
        local = _jaw_local(quat, pad, poses[brick, :3])
        hand.error = float(np.hypot(local[0], local[1]))
        hand.vertical = float(abs(local[2]))
        hand.yaw = _yaw_off(quat, poses[brick, 3:7])
        hand.sampled = True
      if hand.sampled and not hand.finished:
        assert hand.brick is not None and hand.lock_xy is not None
        if held[hand.brick]:
          hand.contact = True
        hand.after += 1
        if hand.contact or hand.after * self.step_dt >= HOLD:
          if not hand.contact:
            travel = float(np.linalg.norm(poses[hand.brick, :2] - hand.lock_xy))
            hand.shove = travel if travel >= SHOVE else 0.0
          hand.finished = True
      hand.opening = opening

  def ready(self) -> bool:
    """Both hands have closed and the contact window has ended."""
    return bool(self.hands) and all(hand.finished for hand in self.hands)

  def finish(self) -> None:
    """Close any window the episode ended in the middle of."""
    for hand in self.hands:
      if hand.sampled and not hand.finished:
        hand.finished = True

  def score(self) -> GraspScore:
    errors: dict[str, float] = {}
    contact: dict[str, bool] = {}
    high: dict[str, bool] = {}
    yaw_deg: dict[str, float | None] = {}
    for hand in self.hands:
      yaw = hand.yaw if hand.sampled else hand.approach_yaw
      if hand.contact:
        bonus = GRIP_BONUS if hand.error <= CENTER else CONTACT_BONUS
        error = hand.error - bonus + _yaw_m(hand.yaw, hand.error)
      elif hand.sampled:
        error = (
          hand.error + hand.shove + hand.vertical + _yaw_m(hand.yaw, hand.error)
        )
      else:
        gap = 0.0 if hand.approach is None else hand.approach
        error = MISS + gap + _yaw_m(hand.approach_yaw, hand.approach_xy)
      errors[hand.name] = error
      contact[hand.name] = hand.contact
      high[hand.name] = hand.sampled and not hand.contact and hand.vertical >= 0.01
      yaw_deg[hand.name] = None if yaw is None else float(np.degrees(yaw))
    mean = float(np.mean(list(errors.values()))) if errors else MISS
    return GraspScore(mean, errors, contact, high, yaw_deg)


def _bricks(env: Env) -> list[int]:
  found = []
  for index, body in enumerate(env._object_bodies):
    if env.model.body(int(body)).name.startswith("brick"):
      found.append(index)
  return found


def _pad(env: Env, hand: str) -> np.ndarray:
  pads = env.hands[HANDS.index(hand)].pads
  return np.asarray(env.sim.geom_xpos[0, list(pads)].mean(axis=0), np.float64)


def _nearest(
  pad: np.ndarray, poses: np.ndarray, bricks: list[int]
) -> tuple[int, float]:
  if not bricks:
    raise RuntimeError("this scene has no brick to score")
  distances = [float(np.linalg.norm(poses[index, :2] - pad[:2])) for index in bricks]
  chosen = int(np.argmin(distances))
  return bricks[chosen], distances[chosen]


def _jaw_local(quat: np.ndarray, pad: np.ndarray, brick: np.ndarray) -> np.ndarray:
  """Pad midpoint to the brick, in the gripper frame."""
  return np.asarray(rotation.rotate(rotation.conjugate(quat), brick - pad), np.float64)


def _remember_approach(hand: _Hand, local: np.ndarray, yaw: float) -> None:
  """Keep the frame whose pad is closest to the brick along the jaw's z."""
  gap = float(abs(local[2]))
  if hand.approach is not None and gap >= hand.approach:
    return
  hand.approach = gap
  hand.approach_yaw = yaw
  hand.approach_xy = float(np.hypot(local[0], local[1]))


def _yaw_m(yaw: float | None, xy: float | None) -> float:
  """The twist in meters, and only once the pad is already near the center."""
  if yaw is None or xy is None or xy > CENTER:
    return 0.0
  return float(yaw * YAW_ARM)


def _yaw_off(hand: np.ndarray, brick: np.ndarray) -> float:
  """Radians the finger axis is off the brick's long axis.

  The brick is about twice as long as it is wide, so the pads want the long
  axis between the fingers. Half a turn puts the same faces in the pads, and
  the error is the shorter of the two. A right angle is as far off as it gets.
  """
  delta = _heading(hand) - _heading(brick)
  delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
  return float(min(abs(delta), np.pi - abs(delta)))


def _heading(quat: np.ndarray) -> float:
  """Heading of the frame's x axis in the world xy plane."""
  axis = rotation.rotate(np.asarray(quat, np.float64), np.array([1.0, 0.0, 0.0]))
  return float(np.arctan2(axis[1], axis[0]))
