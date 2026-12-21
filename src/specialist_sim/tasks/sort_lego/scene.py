"""The LEGO setup of :mod:`specialist_sim.tasks.sort_lego.measures` as MuJoCo specs."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from specialist_sim import rotation
from specialist_sim.gripper import DRAWN
from specialist_sim.tasks import desk
from specialist_sim.tasks.sort_lego import measures

BRICK_RGB = {"red": (0.74, 0.11, 0.09), "blue": (0.03, 0.33, 0.75)}
BIN_RGB = {"red": (0.74, 0.16, 0.17), "blue": (0.06, 0.19, 0.75)}
BRICK_FRICTION = (0.8, 0.005, 0.0001)
# The tray's and the bins' plastic; MuJoCo takes the larger friction of two geoms.
TRAY_FRICTION = (0.5, 0.005, 0.0001)
# Half the thickness of the tray's boxes and the bins' floors and ramps.
HALF_THICK = 0.01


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


def _akrobin_meshes(
  spec: mujoco.MjSpec, scale: float = 1.0, name: str = "akrobin"
) -> None:
  """The AkroBin's shell from its CAD and its two side walls, shared by both bins.

  A wall spans the inner face to the outer flange. In profile it runs from the
  back's outer face over the wall top, down the sloped front to the label lip and
  back along the desk; MuJoCo collides the convex hull of these points. A second
  call with the same ``name`` leaves the meshes that are already there.
  """
  if any(mesh.name == name for mesh in spec.meshes):
    return
  shell = spec.add_mesh(
    name=name, file=str(Path(__file__).parent / "assets" / "akrobin_30210.stl")
  )
  shell.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
  shell.scale = [scale, scale, scale]
  profile = scale * np.array(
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
  inner = measures.BIN_INSIDE[2] * scale
  outer = measures.BIN_SIZE[1] / 2 * scale
  # Named by the operator's side: the bin's own +y is the operator's right.
  for side, sign in (("left", -1.0), ("right", 1.0)):
    wall = spec.add_mesh(name=f"{name}_wall_{side}")
    wall.uservert = np.ravel(
      [(x, sign * across, z) for across in (inner, outer) for x, z in profile]
    ).tolist()


def _akrobin(
  body: mujoco.MjsBody,
  color: str,
  scale: float = 1.0,
  mesh: str = "akrobin",
  prefix: str | None = None,
) -> None:
  """One AkroBin in its color's plastic. The colliders sit on the CAD's inner
  surfaces; the floor and ramp are ``2 * HALF_THICK`` thick below them, the walls
  and the label lip their real thickness. Geom names start with ``prefix``, which
  defaults to ``{color}_bin``."""
  label = prefix or f"{color}_bin"
  back, front, top = (part * scale for part in measures.BIN_FLOOR)
  inside = tuple(part * scale for part in measures.BIN_INSIDE)
  size = tuple(part * scale for part in measures.BIN_SIZE)
  thick = HALF_THICK * scale
  half_width = inside[2]
  body.add_geom(
    name=f"{label}_shell",
    type=mujoco.mjtGeom.mjGEOM_MESH,
    meshname=mesh,
    rgba=[*BIN_RGB[color], 1.0],
    contype=0,
    conaffinity=0,
    group=DRAWN,
  )
  _box(
    body,
    f"{label}_floor",
    ((back + front) / 2, 0.0, top - thick),
    ((front - back) / 2 + 0.005 * scale, half_width, thick),
    friction=TRAY_FRICTION,
  )
  # The ramp's face, z = x - (front - top), rises from the floor's front edge to the
  # label lip's back face.
  ramp = front - top
  foot = front - 0.005 * scale
  head = inside[1] - 0.0034 * scale
  normal = np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0)
  middle = np.array([(foot + head) / 2, 0.0, (foot + head) / 2 - ramp]) - thick * normal
  _box(
    body,
    f"{label}_ramp",
    middle,
    ((head - foot) / 2 * np.sqrt(2.0) + 0.002 * scale, half_width, thick),
    quat=[np.cos(np.pi / 8), 0.0, -np.sin(np.pi / 8), 0.0],
    friction=TRAY_FRICTION,
  )
  _box(
    body,
    f"{label}_lip",
    (inside[1] - 0.0017 * scale, 0.0, (0.011 + 0.038) / 2 * scale),
    (0.0017 * scale, size[1] / 2, (0.038 - 0.011) / 2 * scale),
    friction=TRAY_FRICTION,
  )
  _box(
    body,
    f"{label}_back",
    ((back - size[0] / 2) / 2, 0.0, size[2] / 2),
    ((back + size[0] / 2) / 2, size[1] / 2, size[2] / 2),
    friction=TRAY_FRICTION,
  )
  for side in ("left", "right"):
    body.add_geom(
      name=f"{label}_wall_{side}",
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname=f"{mesh}_wall_{side}",
      group=3,
      friction=TRAY_FRICTION,
    )


def _tray(
  root: mujoco.MjsBody,
  center: Sequence[float] | None = None,
  size: tuple[float, float] | None = None,
  yaw: float = 0.0,
  name: str = "tray",
  z: float = 0.0,
) -> None:
  """The tray: a flat floor and, on each side, a flat top ``TRAY_LIP`` above the
  desk and a box whose upper face slopes from the top's inner edge into the floor.
  Both run the side's full length, so the corners overlap into a mitered basin.
  ``center`` and ``size`` default to the measures; ``size`` is the outer x and y.
  ``z`` is how far the origin sits above the desk top, and ``yaw`` turns it about
  z. The body and its geoms are named from ``name``."""
  place = measures.TRAY_CENTER if center is None else center
  outer = measures.TRAY_SIZE if size is None else size
  pos = [float(place[0]), float(place[1]), desk.TOP + z]
  if yaw:
    quat = rotation.exp(np.array([0.0, 0.0, yaw])).tolist()
    tray = root.add_body(name=name, pos=pos, quat=quat)
  else:
    tray = root.add_body(name=name, pos=pos)
  gray = [0.24, 0.24, 0.25, 1.0]
  half = np.asarray(outer, dtype=float) / 2
  rim = measures.TRAY_RIM
  lip = measures.TRAY_LIP
  floor = measures.TRAY_FLOOR_THICKNESS
  angle = measures.TRAY_WALL_ANGLE
  run = (lip - floor) / np.tan(angle)
  top = rim - run  # the flat top's width
  _box(
    tray,
    f"{name}_floor",
    (0, 0, floor - HALF_THICK),
    (half[0], half[1], HALF_THICK),
    rgba=gray,
    group=DRAWN,
    friction=TRAY_FRICTION,
  )
  up = np.array([0.0, 0.0, 1.0])
  for side, axis, sign in (
    ("near", 0, -1),
    ("far", 0, 1),
    ("left", 1, 1),
    ("right", 1, -1),
  ):
    out = np.zeros(3)
    out[axis] = sign  # the side's outward normal
    along = np.cross(up, out)
    length = half[1 - axis]
    edge = half[axis]
    center = out * (edge - top / 2) + up * (lip - HALF_THICK)
    size = np.abs(out) * top / 2 + np.abs(along) * length + up * HALF_THICK
    _box(tray, f"{name}_top_{side}", center, size, rgba=gray, group=DRAWN)
    # The slope runs HALF_THICK past the floor so the two meet without a seam.
    down = -out * np.cos(angle) - up * np.sin(angle)
    normal = up * np.cos(angle) - out * np.sin(angle)
    start = out * (edge - top) + up * lip
    span = run / np.cos(angle) + HALF_THICK
    center = start + down * span / 2 - normal * HALF_THICK
    frame = np.stack([down, np.cross(normal, down), normal], axis=1)
    quat = rotation.from_matrix(frame)
    _box(
      tray,
      f"{name}_slope_{side}",
      center,
      (span / 2, length, HALF_THICK),
      rgba=gray,
      group=DRAWN,
      quat=list(quat),
      friction=TRAY_FRICTION,
    )


def fixtures(
  tray_center: Sequence[float] | None = None,
  tray_size: tuple[float, float] | None = None,
  bin_scale: float = 1.0,
  desk_size: tuple[float, float] | None = None,
  desk_center: tuple[float, float] = (0.0, 0.0),
  bins: Sequence[tuple[str, float, tuple[float, float]]] | None = None,
) -> mujoco.MjSpec:
  """The desk, the tray and the two AkroBins.

  ``bin_scale`` grows each bin. The face toward the tray stays put, so a bigger
  bin extends off the back of the desk, and the two bins move apart. ``bins``
  places each color itself, ``(color, scale, xy)``, each with its own mesh, so
  two scales can share a room. The desk stays ``desk.SIZE`` at the origin unless
  ``desk_size`` says otherwise.
  """
  spec = mujoco.MjSpec()
  root = spec.worldbody.add_body(name="fixtures")
  desk.stand(root, desk_size, desk_center)
  _tray(root, tray_center, tray_size)
  if bins is None:
    _akrobin_meshes(spec, bin_scale)
    for color in measures.COLORS:
      middle = measures.bin_middle(color)
      # The unscaled bin's near face. Growing keeps that face and extends backward.
      near = measures.DESK_EDGE - measures.BIN_SIZE[0]
      body = root.add_body(
        name=f"{color}_bin",
        pos=[
          float(near + measures.BIN_SIZE[0] * bin_scale / 2),
          float(middle[1] * bin_scale),
          desk.TOP,
        ],
        quat=list(measures.BIN_TURN),
      )
      _akrobin(body, color, bin_scale)
    return spec
  for color, scale, xy in bins:
    mesh = f"akrobin_{color}"
    _akrobin_meshes(spec, scale, mesh)
    body = root.add_body(
      name=f"{color}_bin",
      pos=[float(xy[0]), float(xy[1]), desk.TOP],
      quat=list(measures.BIN_TURN),
    )
    _akrobin(body, color, scale, mesh)
  return spec


def _bin_mesh(scale: float) -> str:
  """The mesh name for an AkroBin at ``scale``. Scale 1 keeps the shared name."""
  if abs(scale - 1.0) < 1e-9:
    return "akrobin"
  token = f"{scale:.4f}".rstrip("0").rstrip(".").replace(".", "p")
  return f"akrobin_{token}"


def place_tray(
  root: mujoco.MjsBody,
  center: Sequence[float],
  size: tuple[float, float] | None = None,
  yaw: float = 0.0,
  name: str = "tray",
  z: float = 0.0,
) -> None:
  """One tray on ``root``. ``center`` is its middle in the desk's plane, ``size``
  the outer x and y, ``z`` how far its origin sits above the desk top."""
  _tray(root, center, size, yaw, name, z)


def place_bin(
  spec: mujoco.MjSpec,
  root: mujoco.MjsBody,
  color: str,
  pos: Sequence[float],
  yaw: float = np.pi,
  scale: float = 1.0,
  name: str | None = None,
) -> None:
  """One AkroBin. ``pos`` is its origin in the room, under its middle. ``yaw``
  turns it about z; π opens it toward the operator when the desk's far side is
  +x. Bins of one scale share a mesh."""
  if color not in BIN_RGB:
    raise ValueError(f"no bin color {color!r}")
  mesh = _bin_mesh(scale)
  _akrobin_meshes(spec, scale, mesh)
  label = name or f"{color}_bin"
  quat = rotation.exp(np.array([0.0, 0.0, yaw]))
  body = root.add_body(name=label, pos=[float(v) for v in pos], quat=list(quat))
  _akrobin(body, color, scale, mesh, label)


def brick(
  spec: mujoco.MjSpec,
  name: str,
  color: str,
  at: tuple[float, float, float],
  scale: float = 1.0,
) -> None:
  """Add one brick on a free joint, flat with its long side along x, its origin
  and mass at the middle of its collision box, studs included. ``at`` is where
  it stands in the reference pose, where the solver sizes its contact buffers.
  ``scale`` grows every length, and the mass with its cube."""
  length, width, height = (part * scale for part in measures.BRICK)
  rise = 0.00185 * scale
  body_height = height - rise
  stud = 0.0049 / 2 * scale
  pitch = 0.008 * scale
  wall = 0.0012 * scale
  ceiling = 0.001 * scale
  sides = 12
  bottom = -height / 2.0
  top = bottom + body_height
  inside = bottom + body_height - ceiling
  vertices: list[tuple[float, float, float]] = []
  faces: list[tuple[int, int, int]] = []

  def points(*corners: tuple[float, float, float]) -> list[int]:
    vertices.extend(corners)
    return list(range(len(vertices) - len(corners), len(vertices)))

  def rectangle(z: float, inset: float) -> list[int]:
    x = length / 2.0 - inset
    y = width / 2.0 - inset
    return points((-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z))

  def quad(a: int, b: int, c: int, d: int) -> None:
    faces.extend([(a, b, c), (a, c, d)])

  def band(lower: list[int], upper: list[int], outward: bool) -> None:
    for k in range(len(lower)):
      j = (k + 1) % len(lower)
      if outward:
        quad(lower[k], lower[j], upper[j], upper[k])
      else:
        quad(lower[k], upper[k], upper[j], lower[j])

  def rim(outer: list[int], inner: list[int]) -> None:
    for k in range(len(outer)):
      j = (k + 1) % len(outer)
      quad(outer[k], inner[k], inner[j], outer[j])

  outer_low = rectangle(bottom, 0.0)
  outer_high = rectangle(top, 0.0)
  inner_low = rectangle(bottom, wall)
  inner_high = rectangle(inside, wall)
  band(outer_low, outer_high, True)
  band(inner_low, inner_high, False)
  quad(*outer_high)
  quad(*reversed(inner_high))
  rim(outer_low, inner_low)
  for x in (-1.5 * pitch, -0.5 * pitch, 0.5 * pitch, 1.5 * pitch):
    for y in (-0.5 * pitch, 0.5 * pitch):
      turns = 2.0 * np.pi * np.arange(sides) / sides
      base = points(*[(x + stud * np.cos(a), y + stud * np.sin(a), top) for a in turns])
      cap = points(
        *[(x + stud * np.cos(a), y + stud * np.sin(a), top + rise) for a in turns]
      )
      band(base, cap, True)
      (middle,) = points((x, y, top + rise))
      faces.extend((middle, cap[k], cap[(k + 1) % sides]) for k in range(sides))

  mesh = spec.add_mesh(name=f"{name}_mesh")
  mesh.uservert = np.ravel(vertices).tolist()
  mesh.userface = np.ravel(faces).tolist()
  mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
  body = spec.worldbody.add_body(name=name, pos=list(at))
  body.add_joint(name=f"{name}_joint", type=mujoco.mjtJoint.mjJNT_FREE)
  body.add_geom(
    name=f"{name}_visual",
    type=mujoco.mjtGeom.mjGEOM_MESH,
    meshname=f"{name}_mesh",
    rgba=[*BRICK_RGB[color], 1.0],
    contype=0,
    conaffinity=0,
    density=0,
    group=DRAWN,
  )
  body.add_geom(
    name=f"{name}_collision",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(length / 2.0, width / 2.0, height / 2.0),
    mass=measures.BRICK_MASS * scale**3,
    group=3,
    friction=list(BRICK_FRICTION),
  )


def spec() -> mujoco.MjSpec:
  """The fixtures and every brick of ``BRICK_COLORS``, parked in its own bin."""
  room = fixtures()
  colors = measures.BRICK_COLORS
  for index, color in enumerate(colors):
    at = measures.parked(color, colors[:index].count(color))
    brick(room, f"brick_{index}", color, at)
  return room
