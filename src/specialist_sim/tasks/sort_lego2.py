"""The LEGO sorting desk, with the bricks laid at a new random spot each reset.

The room, the bins and the scoring are :class:`specialist_sim.tasks.sort_lego.task.SortLego`.
What changes is the tray: every brick that starts an episode lies flat in the
well, at a position and a yaw drawn for that reset, clear of the rim and of the
other bricks. Bricks left out of the draw wait on their own bin's floor.
"""

from dataclasses import dataclass
from typing import ClassVar

import mujoco
import numpy as np

from specialist_sim import rotation
from specialist_sim.arrays import Float64Array
from specialist_sim.env import Lighting, Objects, Task, Verdict
from specialist_sim.tasks import desk
from specialist_sim.tasks.sort_lego import initial, scene
from specialist_sim.tasks.sort_lego.measures import (
  BRICK,
  BRICK_COLORS,
  TRAY_CENTER,
  TRAY_FLOOR,
  TRAY_RIM,
  TRAY_SIZE,
  parked,
)
from specialist_sim.tasks.sort_lego.task import SortLego

# Gap kept between two bricks' boxes, and between a brick and the tray rim.
CLEARANCE = 0.004
# Draws tried for one brick before it is set down on top of the others.
TRIES = 80


def _extent(yaw: float) -> Float64Array:
  """A flat brick's half-size in the tray's plane after a yaw about z, ``(2,)``."""
  length, width, _height = BRICK
  turn, right = abs(np.sin(yaw)), abs(np.cos(yaw))
  return np.array(
    [length / 2 * right + width / 2 * turn, length / 2 * turn + width / 2 * right]
  )


def _room(extent: Float64Array) -> Float64Array:
  """How far a brick's middle can sit from the tray's, given its half-size."""
  return np.asarray(TRAY_SIZE) / 2 - TRAY_RIM - CLEARANCE - extent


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


def layout(rng: np.random.Generator, bricks: int | None) -> Float64Array:
  """Every brick's pose, ``(k, 7)``. ``bricks`` of them lie flat in the well at
  a random spot and yaw; the rest wait on their own bin's floor. ``None`` draws
  1 to 8."""
  count = int(rng.integers(1, 8 + 1)) if bricks is None else bricks
  if not 0 <= count <= len(BRICK_COLORS):
    raise ValueError(f"bricks must be 0 to {len(BRICK_COLORS)}, got {count}")
  active = np.zeros(len(BRICK_COLORS), np.bool_)
  if count:
    active[rng.choice(len(BRICK_COLORS), count, replace=False)] = True
  poses = np.zeros((len(BRICK_COLORS), 7))
  for index, color in enumerate(BRICK_COLORS):
    poses[index, :3] = parked(color, BRICK_COLORS[:index].count(color))
    poses[index, 3] = 1.0
  placed: list[tuple[Float64Array, Float64Array]] = []
  height = TRAY_FLOOR + BRICK[2] / 2 + desk.GAP
  for brick in np.flatnonzero(active):
    spot: Float64Array | None = None
    yaw = 0.0
    extent = _extent(0.0)
    for _attempt in range(TRIES):
      yaw = float(rng.uniform(0.0, np.pi))
      extent = _extent(yaw)
      span = _room(extent)
      if (span <= 0).any():
        continue
      xy = TRAY_CENTER + rng.uniform(-1.0, 1.0, 2) * span
      if _clear(xy, extent, placed):
        spot = xy
        break
    if spot is None:
      yaw = float(rng.uniform(0.0, np.pi))
      extent = _extent(yaw)
      span = np.maximum(_room(extent), 0.0)
      spot = TRAY_CENTER + rng.uniform(-1.0, 1.0, 2) * span
      height_i = height + (len(placed) + 1) * (BRICK[2] + CLEARANCE)
    else:
      height_i = height
    poses[brick, :2] = spot
    poses[brick, 2] = height_i
    poses[brick, 3:] = rotation.exp(np.array([0.0, 0.0, yaw]))
    placed.append((spot, extent))
  return poses


@dataclass(frozen=True)
class SortLego2(Task):
  """Sort every brick that starts on the tray into the bin of its color. It is
  won once they all rest there, let go of, and lost once a brick is missorted or
  touches the desk top, the floor or the other color's bin. Each reset lays the
  bricks flat at a new random position and yaw inside the tray."""

  bricks: int | None = None
  """How many bricks a tray starts with. ``None`` draws 1 to 8."""

  lighting: ClassVar[Lighting] = SortLego.lighting
  fails: ClassVar[dict[str, tuple[str, ...]]] = dict(SortLego.fails)
  focus: ClassVar[Float64Array] = SortLego.focus

  @property
  def settle(self) -> float:
    return 0.4

  def spec(self) -> mujoco.MjSpec:
    return scene.spec()

  def draw(
    self, rng: np.random.Generator, driven: tuple[str, ...]
  ) -> tuple[Float64Array, Float64Array]:
    return initial.starts(driven), layout(rng, self.bricks)

  def judge(self, objects: Objects) -> Verdict:
    return SortLego().judge(objects)
