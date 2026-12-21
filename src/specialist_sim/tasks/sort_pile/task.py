"""Sort a dropped pile of ten bricks into two fixed bins.

Based on :mod:`specialist_sim.tasks.sort_to_random.task`, with three changes.

The tray is that task's tray grown by 1.25x in both x and y about the same
center. Its flat floor is the workspace the bricks are dropped over.

The bins no longer change with the seed. Each is locked at 120% of the
doubled AkroBin in length and height (scale 2.4), and widened in breadth to
150% of the doubled bin (scale 3.0 across y), so the opening is wider than a
uniform 2.4 bin's. The centers sit ``BIN_CLEAR`` clear of each other's outer
faces, so the widened bins never touch, and the pair is fixed for every seed:
red on the operator's left (+y), blue on the right. At that breadth a bin's
flat floor holds eight bricks flat in one layer, so even all ten bricks of
one color fit in a bin, in two layers. The judge's bin top is a brick
height over the rim, so a brick resting on a pile in the bin still counts.

Ten bricks of the sort_to_random size (the bricks are not resized) start
spawned at random over the tray floor: each drawn independently at a
uniform spot over the floor, a fully random yaw, flat, upside down, or on
its side, and a random height above the floor. Nothing spaces them out --
draws may congregate on one side, leave another sparse, or land on top of
each other in a pile, as they come out. Margin is kept only within a
height plane: bricks close in plan spawn in different planes, so no
brick launches off another at spawn. A seed
also draws how many of the ten are red, uniformly from none
to all ten, and which bricks they are; the bins stay where they are.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, Sequence

import mujoco
import numpy as np

from specialist_sim import rotation
from specialist_sim.arrays import BoolArray, Float64Array
from specialist_sim.env import Lighting, Objects, Task, Verdict
from specialist_sim.gripper import ACROSS, DRAWN, HANDS
from specialist_sim.tasks import desk
from specialist_sim.tasks.sort_lego import initial, scene
from specialist_sim.tasks.sort_lego.measures import (
  BIN_FLOOR,
  BIN_INSIDE,
  BIN_SIZE,
  BIN_TURN,
  COLORS,
  DESK_EDGE,
  TRAY_FLOOR,
  TRAY_RIM,
)
from specialist_sim.tasks.sort_to_random.task import (
  BEHIND,
  BIN_CLEAR,
  BRICK_SIZE,
  DESK_CENTER,
  DESK_SIZE,
  SCALE,
  TRAY_CENTER,
  UP,
  _overview,
)
from specialist_sim.tasks.sort_to_random.task import (
  BIN_SCALE as _DOUBLED_BIN_SCALE,
)
from specialist_sim.tasks.sort_to_random.task import (
  TRAY_SIZE as _RANDOM_TRAY_SIZE,
)

N_BRICKS = 10
# The sort_to_random tray, grown in x and in y.
TRAY_EXPANSION = 1.25
TRAY_SIZE = (
  _RANDOM_TRAY_SIZE[0] * TRAY_EXPANSION,
  _RANDOM_TRAY_SIZE[1] * TRAY_EXPANSION,
)
# Bins locked at 120% of doubled, in length and height. Breadth is grown a
# further 1.25x, across y only, to widen the opening.
BIN_SCALE = _DOUBLED_BIN_SCALE * 1.20
BIN_BREADTH_SCALE = BIN_SCALE * TRAY_EXPANSION
BIN_X = DESK_EDGE - BIN_SIZE[0] + BIN_SIZE[0] * BIN_SCALE / 2
# A center this far off the middle keeps the bin's outer face BIN_CLEAR from
# the other bin's, so the widened bins never touch.
BIN_SPAN = BIN_SIZE[1] / 2 * BIN_BREADTH_SCALE + BIN_CLEAR
# Red on the operator's left (+y), blue on the right, for every seed.
BIN_CENTERS = {
  "red": np.array([BIN_X, BIN_SPAN]),
  "blue": np.array([BIN_X, -BIN_SPAN]),
}
# Footprints closer than OVERLAP_GAP in plan count as overlapping for
# resting support; closer than CLEAR_GAP they also lift the spawn height,
# so a brick never starts inside a near neighbor either.
OVERLAP_GAP = 0.002
CLEAR_GAP = 0.006
# Nearer than this to a brick at a different resting height, a falling
# brick clips that brick's top corner and shifts: such draws are redrawn.
NEAR_GAP = 0.015
TRIES = 200
# The spawn boundary is the floor pulled in by a brick's footprint radius
# plus this, so a brick settling a little from its spot stays on the floor.
SPAWN_MARGIN = 0.04
# Drops above a brick's resting surface: a brick on its side is let go
# lower, so it lands on its side instead of tumbling flat. The ranges
# stay at a few mm -- the draw decides where a brick rests, on the floor
# or on the bricks under it, and a longer fall carried bricks off the
# tray in testing.
DROP_FLAT = (0.003, 0.008)
DROP_SIDE = (0.003, 0.006)
# Random tip added to a laid-out brick as it falls, by the same split.
TILT_FLAT = 0.03
TILT_SIDE = 0.03
# Seconds the dropped pile runs before the episode opens.
SETTLE = 2.5

_HALF_THICK = 0.01
_ASSET = (
  Path(__file__).resolve().parents[1] / "sort_lego" / "assets" / "akrobin_30210.stl"
)
# A brick's corners in its own frame, for its footprint and its drop height.
_CORNERS = np.array(
  [(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
) * (np.asarray(BRICK_SIZE) / 2)
DEFAULT_COLORS = ("red",) * 5 + ("blue",) * 5
# A brick's footprint in the tray plane: center (2,), yaw, half-size (2,).
Rect = tuple[Float64Array, float, Float64Array]


def _box(
  body: mujoco.MjsBody,
  name: str,
  pos: Sequence[float],
  size: Sequence[float],
  group: int = 3,
  **kwargs: Any,
) -> None:
  body.add_geom(
    name=name,
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=list(pos),
    size=list(size),
    group=group,
    **kwargs,
  )


def _bin_meshes(spec: mujoco.MjSpec, name: str) -> None:
  """One widened AkroBin's shell and side walls, as ``scene`` builds them at a
  uniform scale: length and height at ``BIN_SCALE``, breadth at
  ``BIN_BREADTH_SCALE``."""
  if any(mesh.name == name for mesh in spec.meshes):
    return
  shell = spec.add_mesh(name=name, file=str(_ASSET))
  shell.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
  shell.scale = [BIN_SCALE, BIN_BREADTH_SCALE, BIN_SCALE]
  profile = BIN_SCALE * np.array(
    [
      (-0.0689, 0.0),
      (-0.0689, 0.0717),
      (0.0446, 0.0717),
      (0.0516, 0.0681),
      (0.0566, 0.0561),
      (0.0606, 0.0464),
      (0.0646, 0.0380),
      (0.0660, 0.0380),
      (0.0660, 0.0),
    ]
  )
  inner = BIN_INSIDE[2] * BIN_BREADTH_SCALE
  outer = BIN_SIZE[1] / 2 * BIN_BREADTH_SCALE
  # Named by the operator's side: the bin's own +y is the operator's right.
  for side, sign in (("left", -1.0), ("right", 1.0)):
    wall = spec.add_mesh(name=f"{name}_wall_{side}")
    wall.uservert = np.ravel(
      [(x, sign * across, z) for across in (inner, outer) for x, z in profile]
    ).tolist()


def _bin(body: mujoco.MjsBody, color: str, mesh: str) -> None:
  """One widened AkroBin's colliders: ``scene``'s, with the breadth grown."""
  label = f"{color}_bin"
  back, front, floor_top = (part * BIN_SCALE for part in BIN_FLOOR)
  inside_front = BIN_INSIDE[1] * BIN_SCALE
  size_x = BIN_SIZE[0] * BIN_SCALE
  size_y = BIN_SIZE[1] * BIN_BREADTH_SCALE
  size_z = BIN_SIZE[2] * BIN_SCALE
  thick = _HALF_THICK * BIN_SCALE
  half_width = BIN_INSIDE[2] * BIN_BREADTH_SCALE
  body.add_geom(
    name=f"{label}_shell",
    type=mujoco.mjtGeom.mjGEOM_MESH,
    meshname=mesh,
    rgba=[*scene.BIN_RGB[color], 1.0],
    contype=0,
    conaffinity=0,
    group=DRAWN,
  )
  _box(
    body,
    f"{label}_floor",
    ((back + front) / 2, 0.0, floor_top - thick),
    ((front - back) / 2 + 0.005 * BIN_SCALE, half_width, thick),
    friction=scene.TRAY_FRICTION,
  )
  # The ramp's face rises from the floor's front edge to the label lip.
  ramp = front - floor_top
  foot = front - 0.005 * BIN_SCALE
  head = inside_front - 0.0034 * BIN_SCALE
  normal = np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0)
  middle = np.array([(foot + head) / 2, 0.0, (foot + head) / 2 - ramp]) - thick * normal
  _box(
    body,
    f"{label}_ramp",
    middle,
    ((head - foot) / 2 * np.sqrt(2.0) + 0.002 * BIN_SCALE, half_width, thick),
    quat=[np.cos(np.pi / 8), 0.0, -np.sin(np.pi / 8), 0.0],
    friction=scene.TRAY_FRICTION,
  )
  _box(
    body,
    f"{label}_lip",
    (inside_front - 0.0017 * BIN_SCALE, 0.0, (0.011 + 0.038) / 2 * BIN_SCALE),
    (0.0017 * BIN_SCALE, size_y / 2, (0.038 - 0.011) / 2 * BIN_SCALE),
    friction=scene.TRAY_FRICTION,
  )
  _box(
    body,
    f"{label}_back",
    ((back - size_x / 2) / 2, 0.0, size_z / 2),
    ((back + size_x / 2) / 2, size_y / 2, size_z / 2),
    friction=scene.TRAY_FRICTION,
  )
  for side in ("left", "right"):
    body.add_geom(
      name=f"{label}_wall_{side}",
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname=f"{mesh}_wall_{side}",
      group=3,
      friction=scene.TRAY_FRICTION,
    )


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
  """Whether each point lies over the tray, low enough to be on the pile.

  The ceiling is five brick heights over the desk, so a brick resting on top
  of the pile still counts as on the tray."""
  half = np.asarray(TRAY_SIZE) / 2
  ceiling = desk.TOP + BRICK_SIZE[2] * 5 + 0.04
  out: BoolArray = (np.abs(position[..., :2] - TRAY_CENTER) < half).all(-1) & (
    position[..., 2] < ceiling
  )
  return out


def _floor_half() -> Float64Array:
  """Half-size of the flat floor, the workspace a brick's footprint stays inside."""
  return np.asarray(TRAY_SIZE) / 2 - TRAY_RIM


def _corners(quat: Float64Array) -> Float64Array:
  """A brick's corner offsets in the room under ``quat``, ``(8, 3)``."""
  return _CORNERS @ rotation.to_matrix(quat).T


def _axes(yaw: float) -> tuple[Float64Array, Float64Array]:
  along = np.array([np.cos(yaw), np.sin(yaw)])
  return along, np.array([-np.sin(yaw), np.cos(yaw)])


def _rect_corners(rect: Rect) -> Float64Array:
  """A footprint rectangle's corners in the room, ``(4, 2)``."""
  center, yaw, half = rect
  along, across = _axes(yaw)
  return np.array(
    [
      center + along * half[0] + across * half[1],
      center + along * half[0] - across * half[1],
      center - along * half[0] - across * half[1],
      center - along * half[0] + across * half[1],
    ]
  )


def _point_segment(
  point: Float64Array, start: Float64Array, end: Float64Array
) -> float:
  step = end - start
  denom = float(step @ step)
  if denom <= 0.0:
    return float(np.linalg.norm(point - start))
  t = float(np.clip((point - start) @ step / denom, 0.0, 1.0))
  return float(np.linalg.norm(point - (start + t * step)))


def _rect_gap(first: Rect, second: Rect) -> float:
  """Edge-to-edge distance between two footprint rectangles.

  Negative when they overlap, by the shallowest separating axis."""
  center_a, yaw_a, half_a = first
  center_b, yaw_b, half_b = second
  apart = center_b - center_a
  axes_a = _axes(yaw_a)
  axes_b = _axes(yaw_b)
  depth = np.inf
  for axis in (*axes_a, *axes_b):
    reach_a = half_a[0] * abs(float(axis @ axes_a[0])) + half_a[1] * abs(
      float(axis @ axes_a[1])
    )
    reach_b = half_b[0] * abs(float(axis @ axes_b[0])) + half_b[1] * abs(
      float(axis @ axes_b[1])
    )
    overlap = reach_a + reach_b - abs(float(apart @ axis))
    if overlap < 0.0:
      break
    depth = min(depth, overlap)
  else:
    return -float(depth)
  corners_a = _rect_corners(first)
  corners_b = _rect_corners(second)
  gaps = [
    _point_segment(corner, corners_b[i], corners_b[(i + 1) % 4])
    for corner in corners_a
    for i in range(4)
  ]
  gaps += [
    _point_segment(corner, corners_a[i], corners_a[(i + 1) % 4])
    for corner in corners_b
    for i in range(4)
  ]
  return min(gaps)


def _footprint_half(kind: str) -> Float64Array:
  """A brick's half-size in the tray plane as ``kind`` lays it: flat and
  upside down span length by width; on its side, length by height."""
  length, width, height = BRICK_SIZE
  if kind == "side":
    return np.array([length, height]) / 2
  return np.array([length, width]) / 2


def _kind_quat(kind: str, yaw: float, rng: np.random.Generator) -> Float64Array:
  """A brick's turn as ``kind`` lays it at ``yaw``, tipped a little as it falls.

  Flat is studs up, upside down is a half turn about its length, and on its
  side is a quarter turn about its length, either way. The tip is small
  enough that the brick lands in the pose it was laid out in."""
  if kind == "upside_down":
    laid = rotation.exp(np.array([np.pi, 0.0, 0.0]))
    tilt = TILT_FLAT
  elif kind == "side":
    sign = 1.0 if rng.random() < 0.5 else -1.0
    laid = rotation.exp(np.array([sign * np.pi / 2, 0.0, 0.0]))
    tilt = TILT_SIDE
  else:
    laid = rotation.exp(np.zeros(3))
    tilt = TILT_FLAT
  turned = rotation.multiply(rotation.exp(np.array([0.0, 0.0, yaw])), laid)
  tip = rng.uniform(-tilt, tilt, 2)
  return rotation.multiply(rotation.exp(np.array([tip[0], tip[1], 0.0])), turned)


def _drop(kind: str, rng: np.random.Generator) -> float:
  """How far a brick is let go above its resting surface."""
  return float(rng.uniform(*(DROP_SIDE if kind == "side" else DROP_FLAT)))


def _random_kind(rng: np.random.Generator) -> str:
  """How a spawned brick lands: flat, upside down, or on its side."""
  draw = float(rng.random())
  return "flat" if draw < 0.45 else "upside_down" if draw < 0.65 else "side"


def _inside(rect: Rect, margin: float = 0.0) -> bool:
  """Whether a footprint rectangle's corners stay over the flat floor,
  ``margin`` inside its edge when given."""
  corners = _rect_corners(rect)
  return bool(
    (np.abs(corners - np.asarray(TRAY_CENTER)) <= _floor_half() - margin + 1e-9).all()
  )


def _over(rect: Rect, point: Float64Array, inset: float = 0.0) -> bool:
  """Whether ``point`` lies inside ``rect``'s footprint, ``inset`` from its edges."""
  along, across = _axes(rect[1])
  offset = point - rect[0]
  return bool(
    abs(float(offset @ along)) <= rect[2][0] - inset
    and abs(float(offset @ across)) <= rect[2][1] - inset
  )


def _pile(rng: np.random.Generator) -> Float64Array:
  """Ten bricks spawned at random over the tray floor, ``(10, 7)``.

  Every brick is drawn independently: a spot uniform over the floor
  pulled in by its footprint and ``SPAWN_MARGIN``, a yaw uniform over
  the circle, a pose flat, upside down, or on its side with a small tip.
  Nothing spaces the bricks out in plan -- draws may congregate on one
  side, leave another sparse, or land on top of each other in a pile,
  exactly as they come out. Each brick rests on whatever it overlaps:
  it spawns a few mm above the highest surface under its footprint (the
  floor, or the resting top of a brick under it), so bricks close in
  plan rest in different planes. The one draw that is redrawn is an
  unstable one -- overlapping a brick without its middle over it,
  which would tip off during the settle and scatter; after ``TRIES``
  such draws a brick is placed clear of all the others on the floor
  instead. Bricks then settle where they were drawn, on the floor or
  on top of each other."""
  poses = np.zeros((N_BRICKS, 7))
  # (footprint, resting top, spawned top) per brick already spawned.
  placed: list[tuple[Rect, float, float]] = []
  origin = np.asarray(TRAY_CENTER, dtype=float)
  floor_half = _floor_half()
  for index in range(N_BRICKS):
    for attempt in range(TRIES * 11):
      kind = _random_kind(rng)
      yaw = float(rng.uniform(0.0, np.pi))
      half = _footprint_half(kind)
      room = floor_half - float(np.hypot(half[0], half[1])) - SPAWN_MARGIN
      center2 = origin + rng.uniform(-1.0, 1.0, 2) * room
      rect: Rect = (center2, yaw, half)
      gaps = [
        (other, rest_top, spawn_top, _rect_gap(rect, other))
        for other, rest_top, spawn_top in placed
      ]
      supporters = [
        (other, rest_top)
        for other, rest_top, _spawn_top, gap in gaps
        if gap < OVERLAP_GAP
      ]
      surface = max((rest_top for _other, rest_top in supporters), default=TRAY_FLOOR)
      if attempt < TRIES:
        # Near a brick at a different height, a brick falling to its
        # surface clips that brick's top corner and shifts as it settles.
        if any(
          gap < NEAR_GAP and abs(rest_top - surface) > 0.005
          for _other, rest_top, _spawn_top, gap in gaps
          if gap >= OVERLAP_GAP
        ):
          continue
        # A brick overlapping another must have its middle well over the
        # surface it rests on -- inset from that brick's edges, and no
        # more than about three bricks high -- or it tips off that
        # surface as it settles. Well over, not just over: piles settle
        # with a bump, and a middle near an edge goes over.
        if surface > TRAY_FLOOR + 0.08:
          continue
        if surface > TRAY_FLOOR:
          # Well over the surface, not just over: its middle inset from
          # the edges, and at least half its footprint on bricks at the
          # surface height. A brick balanced on a corner of the brick
          # under it slides off as the pile settles.
          if not any(
            _over(other, center2, inset=0.015)
            for other, rest_top in supporters
            if rest_top == surface
          ):
            continue
          along, across = _axes(yaw)
          samples = [
            center2 + along * (fx * half[0]) + across * (fy * half[1])
            for fx in (-0.8, -0.4, 0.0, 0.4, 0.8)
            for fy in (-0.8, -0.4, 0.0, 0.4, 0.8)
          ]
          covered = sum(
            any(
              _over(other, point)
              for other, rest_top in supporters
              if rest_top == surface
            )
            for point in samples
          )
          if covered < len(samples) / 2:
            continue
      elif supporters:
        continue
      bottom = surface
      for other, _rest_top, spawn_top in placed:
        if _rect_gap(rect, other) < CLEAR_GAP:
          bottom = max(bottom, spawn_top)
      quat = _kind_quat(kind, yaw, rng)
      offsets = _corners(quat)
      center = np.array(
        [center2[0], center2[1], bottom - offsets[:, 2].min() + _drop(kind, rng)]
      )
      poses[index] = np.concatenate([center, quat])
      resting = BRICK_SIZE[1] if kind == "side" else BRICK_SIZE[2]
      placed.append(
        (rect, float(surface + resting), float(center[2] + offsets[:, 2].max()))
      )
      break
    else:
      raise RuntimeError("no stable spot for a spawned brick")
  return poses


def _in_bin(position: Float64Array) -> np.ndarray:
  """Which fixed bin each point lies in, ``(...,)``; ``-1`` for none.

  The opening is the widened one: back and front at ``BIN_SCALE``, half the
  breadth at ``BIN_BREADTH_SCALE``. The top is the rim plus one brick height,
  not ``BIN_INSIDE``'s top: with up to ten bricks in one bin the top brick of
  a pile in it can rest above the rim, and still counts as in the bin."""
  back = BIN_INSIDE[0] * BIN_SCALE
  front = BIN_INSIDE[1] * BIN_SCALE
  half_width = BIN_INSIDE[2] * BIN_BREADTH_SCALE
  top = BIN_SIZE[2] * BIN_SCALE + BRICK_SIZE[2]
  out = np.full(position.shape[:-1], -1)
  for index, color in enumerate(COLORS):
    offset = position[..., :2] - BIN_CENTERS[color]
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
class SortPile(Task):
  """Sort the pile into its own bin. A seed draws ``colors`` -- how many of
  the ten bricks are red, and which ones -- and drops them over the tray; the
  bins never move: red left, blue right, at the locked size."""

  colors: tuple[str, ...] = DEFAULT_COLORS
  """Every brick's color, by its index. ``branch`` redraws it per seed."""
  pinned: tuple[str, ...] = ()
  """Names in this list keep the value they were built with. The seed redraws the rest."""

  def __post_init__(self) -> None:
    object.__setattr__(self, "colors", tuple(self.colors))
    if len(self.colors) != N_BRICKS or any(
      color not in COLORS for color in self.colors
    ):
      raise ValueError(f"colors must be {N_BRICKS} of {COLORS}, got {self.colors!r}")

  lighting: ClassVar[Lighting] = Lighting(
    key=(0.4, 0.0, -1.0),
    key_diffuse=0.7,
    fill=(0.6, 0.5, -0.6),
    fill_diffuse=0.25,
    ambient=0.35,
  )
  focus: ClassVar[Float64Array] = np.array([*TRAY_CENTER, desk.TOP])

  @property
  def fails(self) -> dict[str, tuple[str, ...]]:  # type: ignore[override]
    """Touching the desk or floor, or the other color's bin, loses."""
    return {
      f"brick_{index}": (
        "desk_top",
        "room_floor",
        f"{COLORS[1 - COLORS.index(color)]}_bin",
      )
      for index, color in enumerate(self.colors)
    }

  @property
  def settle(self) -> float:
    return SETTLE

  def branch(self, rng: np.random.Generator) -> Task:
    """Draw how many bricks are red -- uniformly, none to all ten -- and
    which bricks they are. The bins are not drawn: they are fixed. A name in
    ``pinned`` keeps the value this task was built with."""
    if "colors" in self.pinned:
      return self
    reds = int(rng.integers(0, N_BRICKS + 1))
    drawn = ("red",) * reds + ("blue",) * (N_BRICKS - reds)
    order = rng.permutation(N_BRICKS)
    return replace(self, colors=tuple(drawn[int(index)] for index in order))

  def spec(self) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    root = spec.worldbody.add_body(name="fixtures")
    desk.stand(root, DESK_SIZE, DESK_CENTER)
    scene.place_tray(root, TRAY_CENTER, TRAY_SIZE)
    for color in COLORS:
      mesh = f"akrobin_{color}_pile"
      _bin_meshes(spec, mesh)
      center = BIN_CENTERS[color]
      body = root.add_body(
        name=f"{color}_bin",
        pos=[float(center[0]), float(center[1]), desk.TOP],
        quat=list(BIN_TURN),
      )
      _bin(body, color, mesh)
    quat = rotation.exp(np.zeros(3))
    for index, color in enumerate(self.colors):
      # The reference pose the solver sizes its contact buffers from: two
      # rows of five over the tray floor, clear of each other. ``draw``
      # lays the pile the episode actually opens with.
      at = (
        float(TRAY_CENTER[0] + (-0.055 if index < 5 else 0.055)),
        float(TRAY_CENTER[1] + (index % 5 - 2) * 0.06),
        TRAY_FLOOR + BRICK_SIZE[2] / 2,
      )
      scene.brick(spec, f"brick_{index}", color, at, SCALE)
      spec.body(f"brick_{index}").quat = quat.tolist()
    _overview(spec, type(self).focus)
    return spec

  def draw(
    self, rng: np.random.Generator, driven: tuple[str, ...]
  ) -> tuple[Float64Array, Float64Array]:
    """Hands behind the tray, and ten bricks dropped over its floor to fall
    into a pile while the room settles."""
    return _starts(driven), _pile(rng)

  def judge(self, objects: Objects) -> Verdict:
    own = np.array([COLORS.index(color) for color in self.colors])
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
    progress = np.zeros(counts["started"].shape, float)
    np.divide(
      counts["sorted"], counts["started"], out=progress, where=counts["started"] > 0
    )
    return Verdict(
      progress=progress,
      failed=objects.failed | (counts["missorted"] > 0),
      counts=counts,
    )
