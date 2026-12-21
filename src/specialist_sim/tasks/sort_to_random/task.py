"""The sorting desk, copied, with the bins redrawn for each seed.

The tray keeps the sort task's depth and loses most of its width, so the basin
is closer to square, still wide enough for both bricks. The desk runs out past
the bins and further toward the operator. Each seed grows the
red bin and the blue one, independently, by
between 3% and 25% of the doubled bin, and may swap their sides. The face
toward the tray stays put, and a bin moves across the desk only when it has to
to keep clear of the other. One red brick and one blue brick start flat on the
tray, one to each side, and a seed may swap which color is on the left. An
overview camera sits behind the tray, a little above the desk, looking down at the bins.
"""

from dataclasses import dataclass, replace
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

# The sort tray's depth, kept. Its width was 0.85 m; this is less, and closer to square.
_DEPTH = 0.42 * 0.6**0.5
TRAY_SIZE = (_DEPTH, 0.46)
TRAY_CENTER = (-0.07, 0.0)
# The sort desk is x [-0.30, 0.30], y [-0.60, 0.60]. This one clears the grown
# bins and keeps going toward the operator (-x), where the overview camera sits.
DESK_LO = (-0.85, -1.10)
DESK_HI = (0.70, 0.80)
DESK_SIZE = (DESK_HI[0] - DESK_LO[0], DESK_HI[1] - DESK_LO[1])
DESK_CENTER = (
  (DESK_HI[0] + DESK_LO[0]) / 2,
  (DESK_HI[1] + DESK_LO[1]) / 2,
)
CLEARANCE = 0.004
TRIES = 80
WIDTH = 0.090 * 0.6
SCALE = WIDTH / BRICK[1]
BRICK_SIZE = tuple(part * SCALE for part in BRICK)
BRICK_RADIUS = float(np.hypot(BRICK_SIZE[0], BRICK_SIZE[1]) / 2)
SPAWN_MARGIN = 0.02
SEPARATION = 0.08
# The doubled AkroBin, then the extra each seed applies on top of it.
BIN_SCALE = 2.0
GROW = (1.03, 1.20)
# How far a bin's inner face stays from the center line.
BIN_CLEAR = 0.012
# Where the doubled bins sit across the desk.
PREFERRED_Y = abs(BIN_Y["blue"]) * BIN_SCALE
# Behind the tray on the operator's side, half a meter over the desk, looking
# down toward the bins. Both are offsets from the focus on the tray.
OVERVIEW = "overview"
OVERVIEW_OFFSET = (-0.505, 0.0, 0.495)
OVERVIEW_AIM = (0.15, 0.0, 0.08)
OVERVIEW_FOV = 55.0
# Both homes sit back from the near corner, toward the operator at -x, and higher.
BEHIND = 0.10
UP = 0.05


def _starts(driven: tuple[str, ...]) -> Float64Array:
  """Driven hands behind the near corner on their side, the others below the desk."""

  def home(hand: str) -> Float64Array:
    corner = np.array(
      [
        TRAY_CENTER[0] - TRAY_SIZE[0] / 2 - BEHIND,
        TRAY_CENTER[1] + TRAY_SIZE[1] / 2 * ACROSS[hand],
        TRAY_FLOOR + initial.HOME_OVER_TRAY + UP,
      ]
    )
    middle = np.array([*TRAY_CENTER, TRAY_FLOOR])
    return np.array([*corner, *rotation.pointing(middle - corner), 0.0])

  return np.stack(
    [home(hand) if hand in driven else initial.aside(hand) for hand in HANDS]
  )


def _on_tray(position: Float64Array) -> BoolArray:
  """Whether each point lies over the tray, no higher than a resting brick."""
  half = np.asarray(TRAY_SIZE) / 2
  ceiling = desk.TOP + BRICK_SIZE[2] + 0.04
  out: BoolArray = (np.abs(position[..., :2] - TRAY_CENTER) < half).all(-1) & (
    position[..., 2] < ceiling
  )
  return out


def _yawed(yaw: float) -> tuple[Float64Array, Float64Array]:
  """A flat brick's quaternion and its half-extent in the tray's plane."""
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
  """Half-size of where a brick's middle may sit."""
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


def _across(index: int, swapped: bool) -> float:
  """Sign of a brick's y. ``+1`` is the operator's left.

  Unswapped, red stays on the right and blue on the left, the same sides as
  the unswapped bins. ``swapped`` exchanges them.
  """
  default = -1.0 if index == 0 else 1.0
  return -default if swapped else default


def _fallback(
  room: Float64Array,
  placed: list[tuple[Float64Array, Float64Array]],
  sign: float,
) -> tuple[Float64Array, Float64Array]:
  """A flat brick on the ``sign`` side, clear of ``placed``. The reference spot comes first."""
  quat, extent = _yawed(0.0)
  along = (BRICK_SIZE[1] + CLEARANCE) / 2
  origin = np.asarray(TRAY_CENTER, dtype=float)
  spots = [np.array([origin[0], origin[1] + sign * along])]
  for across in np.linspace(float(room[1]), along, 5):
    for forward in np.linspace(-float(room[0]), float(room[0]), 7):
      spots.append(origin + np.array([forward, sign * float(across)]))
  for xy in spots:
    on_side = (xy[1] - origin[1]) * sign > 0.0
    if (
      on_side
      and np.all(np.abs(xy - origin) <= room + 1e-8)
      and _clear(xy, extent, placed)
    ):
      return quat, xy
  return quat, spots[0]


def _laid(rng: np.random.Generator, swapped: bool) -> Float64Array:
  """Both bricks flat on the tray floor, one to each side, ``(2, 7)``.

  ``swapped`` puts red on the operator's left and blue on the right. Each
  brick's spot and yaw are drawn on its own side.
  """
  poses = np.zeros((len(COLORS), 7))
  placed: list[tuple[Float64Array, Float64Array]] = []
  _length, _width, height = BRICK_SIZE
  room = _spawn_half()
  origin = np.asarray(TRAY_CENTER, dtype=float)
  for index in range(len(COLORS)):
    sign = _across(index, swapped)
    quat, xy = _fallback(room, placed, sign)
    extent = _yawed(0.0)[1]
    if (room >= 0).all():
      for _attempt in range(TRIES):
        yaw = float(rng.uniform(-np.pi, np.pi))
        quat, extent = _yawed(yaw)
        margin = float(extent[1] + CLEARANCE / 2)
        far = float(room[1])
        near = min(margin, far)
        across = sign * float(rng.uniform(near, far)) if far > near else sign * far
        forward = float(rng.uniform(-float(room[0]), float(room[0])))
        candidate = origin + np.array([forward, across])
        if _clear(candidate, extent, placed):
          xy = candidate
          break
      else:
        quat, xy = _fallback(room, placed, sign)
        extent = _yawed(0.0)[1]
    poses[index, :2] = xy
    poses[index, 2] = TRAY_FLOOR + height / 2 + desk.GAP
    poses[index, 3:] = quat
    placed.append((xy, extent))
  return poses


def _x(scale: float) -> float:
  """A bin's x. The face toward the tray stays on the unscaled line."""
  near = DESK_EDGE - BIN_SIZE[0]
  return float(near + BIN_SIZE[0] * scale / 2)


def _poses(
  red_scale: float, blue_scale: float, swapped: bool
) -> dict[str, Float64Array]:
  """Each color's origin. ``swapped`` exchanges the sides. Both sit the same
  distance off center, the doubled bins' distance unless a width needs more,
  so the pair stays centered on the desk."""
  red_side, blue_side = (-1.0, 1.0) if not swapped else (1.0, -1.0)
  span = max(
    PREFERRED_Y,
    BIN_SIZE[1] / 2 * red_scale + BIN_CLEAR,
    BIN_SIZE[1] / 2 * blue_scale + BIN_CLEAR,
  )
  return {
    "red": np.array([_x(red_scale), red_side * span]),
    "blue": np.array([_x(blue_scale), blue_side * span]),
  }


def _in_bin(
  position: Float64Array, red_scale: float, blue_scale: float, swapped: bool
) -> np.ndarray:
  """Which bin each point lies in, ``(...,)``; ``-1`` for none."""
  posed = _poses(red_scale, blue_scale, swapped)
  scales = {"red": red_scale, "blue": blue_scale}
  out = np.full(position.shape[:-1], -1)
  for index, color in enumerate(COLORS):
    back, front, half_width, top = (part * scales[color] for part in BIN_INSIDE)
    offset = position[..., :2] - posed[color]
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


def _overview(spec: mujoco.MjSpec, focus: Float64Array) -> None:
  """A camera behind the tray, looking down at the bins with the room's up.

  The site is that lens: x right, y down, z toward the aim. The state export
  traces it the same way it traces a gripper, so it needs no extra GL window.
  """
  eye = focus + np.asarray(OVERVIEW_OFFSET, dtype=float)
  aim = focus + np.asarray(OVERVIEW_AIM, dtype=float)
  back = eye - aim
  back /= np.linalg.norm(back)
  right = np.cross(np.array([0.0, 0.0, 1.0]), back)
  right /= np.linalg.norm(right)
  up = np.cross(back, right)
  place = [float(part) for part in eye]
  spec.worldbody.add_camera(
    name=OVERVIEW,
    pos=place,
    quat=[
      float(part) for part in rotation.from_matrix(np.column_stack([right, up, back]))
    ],
    fovy=OVERVIEW_FOV,
  )
  spec.worldbody.add_site(
    name=OVERVIEW,
    pos=place,
    quat=[
      float(part) for part in rotation.from_matrix(np.column_stack([right, -up, -back]))
    ],
    size=[0.005, 0.005, 0.005],
  )


@dataclass(frozen=True)
class SortToRandom(Task):
  """Sort each brick into its own bin. A seed's ``red_scale``, ``blue_scale`` and
  ``swapped`` are the bins that episode was laid with. ``bricks_swapped`` puts
  the red brick on the operator's left."""

  red_scale: float = BIN_SCALE
  blue_scale: float = BIN_SCALE
  swapped: bool = False
  bricks_swapped: bool = False
  pinned: tuple[str, ...] = ()
  """Names in this list keep the value they were built with. The seed redraws the rest."""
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

  def branch(self, rng: np.random.Generator) -> Task:
    """Grow each bin by 3% to 25%, maybe swap the bins, and maybe swap which
    color starts on the left. The draw is this seed's. A name in ``pinned``
    keeps the value this task was built with."""
    low, high = GROW
    drawn = {
      "red_scale": BIN_SCALE * float(rng.uniform(low, high)),
      "blue_scale": BIN_SCALE * float(rng.uniform(low, high)),
      "swapped": bool(rng.random() < 0.5),
      "bricks_swapped": bool(rng.random() < 0.5),
    }
    held = set(self.pinned)
    drawn = {key: value for key, value in drawn.items() if key not in held}
    if len(drawn) == 0:
      return self
    return replace(self, **drawn)

  def spec(self) -> mujoco.MjSpec:
    posed = _poses(self.red_scale, self.blue_scale, self.swapped)
    room = scene.fixtures(
      TRAY_CENTER,
      TRAY_SIZE,
      desk_size=DESK_SIZE,
      desk_center=DESK_CENTER,
      bins=tuple(
        (color, scale, (float(posed[color][0]), float(posed[color][1])))
        for color, scale in (("red", self.red_scale), ("blue", self.blue_scale))
      ),
    )
    _length, width, height = BRICK_SIZE
    quat, _extent = _yawed(0.0)
    span = width + SEPARATION
    for index, color in enumerate(COLORS):
      at = (
        float(TRAY_CENTER[0]),
        float(TRAY_CENTER[1] + _across(index, self.bricks_swapped) * span / 2),
        TRAY_FLOOR + height / 2,
      )
      scene.brick(room, f"brick_{index}", color, at, SCALE)
      room.body(f"brick_{index}").quat = quat.tolist()
    _overview(room, type(self).focus)
    return room

  def draw(
    self, rng: np.random.Generator, driven: tuple[str, ...]
  ) -> tuple[Float64Array, Float64Array]:
    """Both bricks flat on the tray, one to each side, at a random spot and yaw.

    Which color is on the left is the seed's ``bricks_swapped``.
    """
    return _starts(driven), _laid(rng, self.bricks_swapped)

  def judge(self, objects: Objects) -> Verdict:
    own = np.arange(len(COLORS))
    bins = _in_bin(objects.laid[..., :3], self.red_scale, self.blue_scale, self.swapped)
    landed = _in_bin(
      objects.poses[..., :3], self.red_scale, self.blue_scale, self.swapped
    )
    active = bins < 0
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
