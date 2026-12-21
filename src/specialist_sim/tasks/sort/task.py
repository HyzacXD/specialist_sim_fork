"""The LEGO sorting desk, with the tray as the only place a brick may start.

The red AkroBin and the blue one are the sorting task's. The tray was the
42 by 110 cm basin in front of the bins. Its area is 0.6 of that, scaled about
the same center, and that floor is the workspace: a brick is laid on it and
nowhere else. A 2 x 4 is 15.9 mm across. The jaws lift one grown to 90 mm
across, and each brick here is 0.6 of that. One red and one blue start flat
on the floor, each at a random spot and a random yaw about the tray's normal.
"""

from dataclasses import dataclass
from typing import ClassVar

import mujoco
import numpy as np

from specialist_sim import rotation
from specialist_sim.arrays import BoolArray, Float64Array
from specialist_sim.env import Lighting, Objects, Task, Verdict
from specialist_sim.gripper import ACROSS, HANDS
from specialist_sim.tasks import desk
from specialist_sim.tasks.sort_lego import initial, scene
from specialist_sim.tasks.sort_lego.measures import (
  BIN_INSIDE,
  BIN_SIZE,
  BIN_Y,
  BRICK,
  COLORS,
  DESK_EDGE,
  TRAY_FLOOR,
  TRAY_RIM,
)

# Outer size along x and y. The basin was 42 by 110 cm; lengths scale by
# sqrt(0.6) so the area is 0.6 of that and the center stays put.
TRAY_SIZE = tuple(side * 0.6**0.5 for side in (0.42, 1.10))
TRAY_CENTER = (-0.07, 0.0)
# Gap kept between two bricks' boxes so a reset does not start them overlapping.
CLEARANCE = 0.004
# Draws tried for one brick before it is set down on a fixed spot in the well.
TRIES = 80

# Across the short side: 0.6 of the 90 mm a pitched grasp lifts.
WIDTH = 0.090 * 0.6
SCALE = WIDTH / BRICK[1]
BRICK_SIZE = tuple(part * SCALE for part in BRICK)
# Half the diagonal. A brick turned any way stays inside a circle of this radius.
BRICK_RADIUS = float(np.hypot(BRICK_SIZE[0], BRICK_SIZE[1]) / 2)
# The spawn boundary is the workspace edge pulled in by ``BRICK_RADIUS`` plus this,
# so a brick cannot start on the rim or hanging off the floor.
SPAWN_MARGIN = 0.02
# Clear space between the facing sides of the reference pose, wide enough for an open jaw.
SEPARATION = 0.08
# The bins are the AkroBins, doubled in every direction so a grown brick fits.
BIN_SCALE = 2.0


def _starts(driven: tuple[str, ...]) -> Float64Array:
  """Driven hands over the near corner on their side, the others below the desk."""

  def home(hand: str) -> Float64Array:
    corner = np.array(
      [
        TRAY_CENTER[0] - TRAY_SIZE[0] / 2,
        TRAY_CENTER[1] + TRAY_SIZE[1] / 2 * ACROSS[hand],
        TRAY_FLOOR + initial.HOME_OVER_TRAY,
      ]
    )
    middle = np.array([*TRAY_CENTER, TRAY_FLOOR])
    return np.array([*corner, *rotation.pointing(middle - corner), 0.0])

  return np.stack([home(hand) if hand in driven else initial.aside(hand) for hand in HANDS])


def _on_tray(position: Float64Array) -> BoolArray:
  """Whether each point lies over the tray, no higher than a resting brick."""
  half = np.asarray(TRAY_SIZE) / 2
  ceiling = desk.TOP + BRICK_SIZE[2] + 0.04
  out: BoolArray = (np.abs(position[..., :2] - TRAY_CENTER) < half).all(-1) & (
    position[..., 2] < ceiling
  )
  return out


def _yawed(yaw: float) -> tuple[Float64Array, Float64Array]:
  """A flat brick's quaternion and its half-extent in the tray's plane.

  ``yaw`` is a turn about the tray's normal, so the brick stays flat and only
  its heading in the tray's plane changes.
  """
  quat = rotation.exp(np.array([0.0, 0.0, yaw]))
  length, width, _height = BRICK_SIZE
  turn, right = abs(np.sin(yaw)), abs(np.cos(yaw))
  extent = np.array(
    [length / 2 * right + width / 2 * turn, length / 2 * turn + width / 2 * right]
  )
  return quat, extent


def _floor_half() -> Float64Array:
  """Half-size of the flat floor, the workspace a brick's footprint stays inside."""
  return np.asarray(TRAY_SIZE) / 2 - TRAY_RIM


def _spawn_half() -> Float64Array:
  """Half-size of where a brick's middle may sit.

  The boundary is the workspace edge, inward by the brick's bounding radius and
  ``SPAWN_MARGIN``. Any yaw then leaves the whole brick on the floor.
  """
  return _floor_half() - BRICK_RADIUS - SPAWN_MARGIN


def _clear(
  xy: Float64Array,
  extent: Float64Array,
  placed: list[tuple[Float64Array, Float64Array]],
) -> bool:
  """Whether ``xy`` stays ``CLEARANCE`` clear of every brick already laid."""
  return all(
    not (np.abs(xy - other) < extent + other_extent + CLEARANCE).all()
    for other, other_extent in placed
  )


def _fallback(index: int, room: Float64Array) -> Float64Array:
  """A spot on the spawn boundary when a random draw does not land clear."""
  span = np.maximum(room, 0.0)
  along = min(float(span[1]), (BRICK_SIZE[1] + CLEARANCE) / 2)
  return np.array(
    [TRAY_CENTER[0], TRAY_CENTER[1] + (index - 0.5) * 2.0 * along],
    dtype=float,
  )


def _laid(rng: np.random.Generator) -> Float64Array:
  """Both bricks flat on the tray floor, ``(2, 7)``.

  Each draw is a spot inside the spawn boundary and a yaw about the tray
  normal. The boundary sits a brick-radius plus ``SPAWN_MARGIN`` inside the
  workspace edge, and the two bricks stay clear of each other.
  """
  poses = np.zeros((len(COLORS), 7))
  placed: list[tuple[Float64Array, Float64Array]] = []
  _length, _width, height = BRICK_SIZE
  room = _spawn_half()
  for index in range(len(COLORS)):
    quat, extent = _yawed(0.0)
    xy = _fallback(index, room)
    if (room >= 0).all():
      for _attempt in range(TRIES):
        yaw = float(rng.uniform(-np.pi, np.pi))
        quat, extent = _yawed(yaw)
        candidate = np.asarray(TRAY_CENTER, dtype=float) + rng.uniform(-1.0, 1.0, 2) * room
        if _clear(candidate, extent, placed):
          xy = candidate
          break
      else:
        quat, extent = _yawed(0.0)
        xy = _fallback(index, room)
    poses[index, :2] = xy
    poses[index, 2] = TRAY_FLOOR + height / 2 + desk.GAP
    poses[index, 3:] = quat
    placed.append((xy, extent))
  return poses


def _bin_middle(color: str) -> Float64Array:
  """The doubled bin's origin in plan. Its face toward the tray stays put."""
  near = DESK_EDGE - BIN_SIZE[0]
  return np.array([near + BIN_SIZE[0] * BIN_SCALE / 2, BIN_Y[color] * BIN_SCALE])


def _in_bin(position: Float64Array) -> np.ndarray:
  """Which doubled bin each point lies in, ``(...,)``; ``-1`` for none."""
  back, front, half_width, top = (part * BIN_SCALE for part in BIN_INSIDE)
  out = np.full(position.shape[:-1], -1)
  for index, color in enumerate(COLORS):
    offset = position[..., :2] - _bin_middle(color)
    along = -offset[..., 0]
    inside = (
      (back < along)
      & (along < front)
      & (np.abs(offset[..., 1]) < half_width)
      & (desk.TOP < position[..., 2])
      & (position[..., 2] < desk.TOP + top)
    )
    out[inside] = index
  return out


@dataclass(frozen=True)
class Sort(Task):
  """Sort the red brick into the red bin and the blue into the blue. It is won
  once both rest there, let go of, and lost once a brick is missorted or
  touches the desk top, the floor or the other color's bin."""

  lighting: ClassVar[Lighting] = Lighting(
    key=(0.4, 0.0, -1.0),
    key_diffuse=0.7,
    fill=(0.6, 0.5, -0.6),
    fill_diffuse=0.25,
    ambient=0.35,
  )
  fails: ClassVar[dict[str, tuple[str, ...]]] = {
    f"brick_{index}": ("desk_top", "room_floor", f"{COLORS[1 - index]}_bin")
    for index, _color in enumerate(COLORS)
  }
  focus: ClassVar[Float64Array] = np.array([*TRAY_CENTER, desk.TOP])

  @property
  def settle(self) -> float:
    return 0.8

  def spec(self) -> mujoco.MjSpec:
    room = scene.fixtures(TRAY_CENTER, TRAY_SIZE, bin_scale=BIN_SCALE)
    _length, width, height = BRICK_SIZE
    quat, _extent = _yawed(0.0)
    span = width + SEPARATION
    for index, color in enumerate(COLORS):
      at = (
        float(TRAY_CENTER[0]),
        float(TRAY_CENTER[1] + (index - 0.5) * span),
        TRAY_FLOOR + height / 2,
      )
      scene.brick(room, f"brick_{index}", color, at, SCALE)
      room.body(f"brick_{index}").quat = quat.tolist()
    return room

  def draw(
    self, rng: np.random.Generator, driven: tuple[str, ...]
  ) -> tuple[Float64Array, Float64Array]:
    """Both bricks flat on the tray, each at a random spot and yaw in its plane."""
    return _starts(driven), _laid(rng)

  def judge(self, objects: Objects) -> Verdict:
    own = np.arange(len(COLORS))
    active = _in_bin(objects.laid[..., :3]) < 0
    landed = _in_bin(objects.poses[..., :3])
    resting = (
      ~objects.held
      & (np.linalg.norm(objects.velocity[..., 3:], axis=-1) < 0.02)
      & (np.linalg.norm(objects.velocity[..., :3], axis=-1) < 0.5)
    )
    fallen = desk.fallen(objects.poses[..., 2])
    loose = active & (landed < 0)
    counts = {
      "started": active.sum(-1),
      "sorted": (active & (landed == own) & resting).sum(-1),
      "missorted": (active & (landed >= 0) & (landed != own)).sum(-1),
      "on_tray": (loose & ~fallen & _on_tray(objects.poses[..., :3])).sum(-1),
      "lost": (loose & fallen).sum(-1),
    }
    return Verdict(
      progress=counts["sorted"] / counts["started"],
      failed=objects.failed | (counts["missorted"] > 0),
      counts=counts,
    )
