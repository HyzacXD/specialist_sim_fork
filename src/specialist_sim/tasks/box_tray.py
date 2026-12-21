"""Carry a handled box from the near side of the desk into the tray.

``Env.reset`` lays each episode through :meth:`BoxTray.draw`. The box's middle
is drawn uniformly from a rectangle on the desk, its height stays on the
desktop, and its yaw stays within twenty degrees. The rectangle sits between
the two grippers and short of the tray, with the box's worst footprint at that
yaw still on the desk and clear of the tray.
"""

from dataclasses import dataclass
from typing import ClassVar

import mujoco
import numpy as np

from specialist_sim import rotation
from specialist_sim.arrays import BoolArray, Float64Array
from specialist_sim.env import Objects, Task, Verdict
from specialist_sim.gripper import ACROSS, DRAWN, HANDS
from specialist_sim.tasks import desk
from specialist_sim.tasks.sort_lego import measures, scene
from specialist_sim.tasks.sort_lego.initial import aside

# Body half-extents: length along x, width along y, height. The floor's underside
# is the body's -z face, so the middle sits one height above whatever it rests on.
BODY = np.array([0.09, 0.06, 0.045])
WALL = 0.004
# The bar the jaws close on, twice the first handle: 112 mm along the box, 28 mm thick.
HANDLE_THICK = 0.028
HANDLE_BAR = 0.056
# Clear slot between the outer wall and that bar. One finger, past 60 mm from
# the tag, is 31 mm thick and 27 mm tall. The slot keeps air around the thickness.
HANDLE_GAP = 0.048
# The bar's middle. Its top lines up with the rim, in the upper half of the wall.
HANDLE_Z = float(BODY[2] - HANDLE_THICK / 2)
# Half-extent of the whole box in its own frame, handles included. The pads meet
# when shut and are 28 mm apart at opening 0, so a 28 mm bar still seats in the jaw.
REACH = np.array([BODY[0], BODY[1] + HANDLE_GAP + HANDLE_THICK])
BOX_MASS = 0.12
# Higher than a pad's sliding friction. MuJoCo keeps the larger of the two.
GRIP = (2.0, 0.01, 0.0001)
# A turn about z. Twenty degrees keeps the box flat and its footprint bounded.
YAW = float(np.deg2rad(20.0))
UP = np.array([0.0, 0.0, 1.0])

# Deeper than the sorting desk along x, so a tray that can hold this box still
# leaves a rectangle in front of it. y stays the sorting desk's width.
DESK_SIZE = (0.90, 1.20)
DESK_HALF = np.asarray(DESK_SIZE) / 2
# How far the box's footprint stays inside the desk edge.
EDGE = 0.03
# Air between that footprint and the tray's outer box, enough for a gripper.
TRAY_GAP = 0.07
# Extra floor around the worst footprint, so a box at the yaw limit still lands in.
FLOOR_MARGIN = 0.025
# How far a fingertip reaches past the hand tag, and the air left beyond it.
GRIP_REACH = 0.12
HOME_CLEAR = 0.06
# The box's middle stays this near the desk's centerline, so each handle stays
# on its own gripper's side of the table.
ACROSS_SPAN = 0.08

REST = float(desk.TOP + BODY[2] + desk.GAP)
IN_TRAY = float(measures.TRAY_FLOOR + BODY[2])


def _extent(yaw: Float64Array) -> Float64Array:
  """The box's half-size in the desk's plane after a yaw about z, ``(..., 2)``."""
  turn, right = np.abs(np.sin(yaw)), np.abs(np.cos(yaw))
  return np.stack(
    [REACH[0] * right + REACH[1] * turn, REACH[0] * turn + REACH[1] * right],
    axis=-1,
  )


# The largest footprint inside the yaw limit. Every draw is checked against it,
# so a sample never needs rejecting.
WORST = _extent(np.array(YAW))
_INNER = 2.0 * (WORST + FLOOR_MARGIN)
TRAY_SIZE = (
  float(_INNER[0] + 2 * measures.TRAY_RIM),
  float(_INNER[1] + 2 * measures.TRAY_RIM),
)
# Against the far edge, centered across the desk. The operator stands at -x.
TRAY_CENTER = (
  float(DESK_HALF[0] - EDGE - TRAY_SIZE[0] / 2),
  0.0,
)
WORK_LOW = np.array([-float(DESK_HALF[0]) + EDGE + float(WORST[0]), -ACROSS_SPAN])
WORK_HIGH = np.array(
  [
    TRAY_CENTER[0] - TRAY_SIZE[0] / 2 - TRAY_GAP - float(WORST[0]),
    ACROSS_SPAN,
  ]
)
if not bool((WORK_HIGH > WORK_LOW).all()):
  raise RuntimeError("the box workspace has no area")

# Tag poses sit outside the worst box, far enough that a fingertip aimed at it
# stops short, and inside the desk once the housing behind the tag is counted.
HOME_Y = float(ACROSS_SPAN + WORST[1] + GRIP_REACH + HOME_CLEAR)
HOME_X = float((WORK_LOW[0] + WORK_HIGH[0]) / 2)
HOME_Z = float(desk.TOP + 0.24)
if HOME_Y + 0.10 > float(DESK_HALF[1]):
  raise RuntimeError("a gripper home would hang off the desk")


def _crate(body: mujoco.MjsBody) -> None:
  """An open box: a floor, four walls, and a handle on each side along y."""
  hx, hy, hz = (float(part) for part in BODY)
  share = BOX_MASS / 11.0
  color = [0.20, 0.55, 0.28, 1.0]
  slide = list(GRIP)

  def box(
    suffix: str, pos: tuple[float, float, float], half: tuple[float, float, float]
  ) -> None:
    body.add_geom(
      name=f"box_{suffix}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=list(pos),
      size=list(half),
      rgba=color,
      mass=share,
      friction=slide,
      group=DRAWN,
    )

  box("floor", (0.0, 0.0, -hz + WALL / 2), (hx, hy, WALL / 2))
  rise = hz - WALL / 2
  box("near", (-hx + WALL / 2, 0.0, WALL / 2), (WALL / 2, hy, rise))
  box("far", (hx - WALL / 2, 0.0, WALL / 2), (WALL / 2, hy, rise))
  box("left", (0.0, hy - WALL / 2, WALL / 2), (hx - WALL, WALL / 2, rise))
  box("right", (0.0, -(hy - WALL / 2), WALL / 2), (hx - WALL, WALL / 2, rise))
  for side, sign in (("left", 1.0), ("right", -1.0)):
    box(
      f"handle_{side}",
      (0.0, sign * (hy + HANDLE_GAP + HANDLE_THICK / 2), HANDLE_Z),
      (HANDLE_BAR, HANDLE_THICK / 2, HANDLE_THICK / 2),
    )
    for end, post in enumerate((-0.65 * HANDLE_BAR, 0.65 * HANDLE_BAR)):
      box(
        f"post_{side}_{end}",
        (post, sign * (hy + HANDLE_GAP / 2), HANDLE_Z),
        (WALL / 2, HANDLE_GAP / 2, HANDLE_THICK / 2),
      )


def _hands(driven: tuple[str, ...]) -> Float64Array:
  """Driven hands outside the workspace on their own side, the others below the desk.

  Each driven hand aims at the workspace's middle, at the box's height. Its tag
  is ``GRIP_REACH + HOME_CLEAR`` past the worst footprint, so the fingertips
  stop short of a box laid anywhere in the rectangle.
  """
  aim = np.array([HOME_X, 0.0, REST])

  def home(hand: str) -> Float64Array:
    at = np.array([HOME_X, ACROSS[hand] * HOME_Y, HOME_Z])
    return np.array([*at, *rotation.pointing(aim - at), 0.0])

  return np.stack([home(hand) if hand in driven else aside(hand) for hand in HANDS])


def _laid(rng: np.random.Generator) -> Float64Array:
  """The box flat on the desk, ``(1, 7)``.

  ``x`` and ``y`` are uniform on :data:`WORK_LOW` and :data:`WORK_HIGH`. ``z``
  is :data:`REST`. The yaw is uniform on ``[-YAW, YAW]``.
  """
  pose = np.empty(7)
  pose[:2] = rng.uniform(WORK_LOW, WORK_HIGH)
  pose[2] = REST
  pose[3:] = rotation.exp(np.array([0.0, 0.0, float(rng.uniform(-YAW, YAW))]))
  return pose.reshape(1, 7)


def _on_floor(position: Float64Array, extent: Float64Array) -> BoolArray:
  """Whether a footprint of half-size ``extent`` lies on the tray floor."""
  half = np.asarray(TRAY_SIZE) / 2 - measures.TRAY_RIM
  out: BoolArray = (np.abs(position[..., :2] - TRAY_CENTER) + extent <= half).all(-1)
  return out


@dataclass(frozen=True)
class BoxTray(Task):
  """Carry the box into the tray. It is won once the box rests there, flat and
  let go of, and lost once it falls off the desk."""

  dwell: ClassVar[float] = 0.5
  latched: ClassVar[tuple[str, ...]] = ("picked",)
  fails: ClassVar[dict[str, tuple[str, ...]]] = {"box": ("room_floor",)}
  focus: ClassVar[Float64Array] = np.array([0.0, 0.0, desk.TOP])

  def spec(self) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    room = spec.worldbody.add_body(name="room")
    desk.stand(room, DESK_SIZE)
    scene.place_tray(room, TRAY_CENTER, TRAY_SIZE)
    mid = (WORK_LOW + WORK_HIGH) / 2
    box = spec.worldbody.add_body(name="box", pos=[float(mid[0]), float(mid[1]), REST])
    box.add_joint(name="box", type=mujoco.mjtJoint.mjJNT_FREE)
    _crate(box)
    return spec

  def draw(
    self, rng: np.random.Generator, driven: tuple[str, ...]
  ) -> tuple[Float64Array, Float64Array]:
    """The hands outside the rectangle, and the box drawn uniformly inside it."""
    return _hands(driven), _laid(rng)

  def judge(self, objects: Objects) -> Verdict:
    position, quaternion = objects.poses[:, 0, :3], objects.poses[:, 0, 3:]
    velocity = objects.velocity[:, 0]
    upright = rotation.rotate(rotation.conjugate(quaternion), UP)[:, 2] > 0.966
    resting = (
      (np.abs(position[:, 2] - IN_TRAY) < 0.008)
      & (np.linalg.norm(velocity[:, 3:], axis=-1) < 0.02)
      & (np.linalg.norm(velocity[:, :3], axis=-1) < 0.5)
      & upright
    )
    placed = _on_floor(position, _extent(rotation.log(quaternion)[:, 2])) & resting
    held = objects.held[:, 0]
    return Verdict(
      progress=(placed & ~held).astype(np.float64),
      failed=desk.fallen(position[:, 2]),
      labels={"picked": held & (position[:, 2] > REST + 0.010)},
    )
