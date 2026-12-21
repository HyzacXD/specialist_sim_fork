"""The LEGO desk in a browser tab, a UMI gripper on a SpaceMouse, no Quest.

The room, the tray, the bins, the layout and the keep rules are the sort-lego
recorder's. What it writes is that recorder's episode, ``<out>/<time>.npz``
with ``timestamp``, ``state``, ``setpoint``, ``qpos`` and a JSON ``meta``. A hand
in ``state`` is the same eight numbers, the pose the task gives a hand and its
opening from shut to open, which drives the UMI jaws from 0 to 83 mm apart.
The GoPro on each base is a ``gopro`` site that ``c_rec.py`` traces from.

  uv run --extra handheld python umi_sim/c.py --out ~/recordings/umi

Open http://localhost:8012.

  SpaceMouse            moves and turns the right gripper; the left waits aside
  left / right button   close / open the right gripper
  Space                 start recording; again to stop, without saving
  D                     save the stopped take, brick in a bin or not
  Escape / Backspace    scrap the take
  H                     back to the start pose, while paused
  N                     a new layout, while paused
  W / E                 drag the camera block / turn it

The camera block is the scene camera, ``pov`` in the model. Its pose and
``fovy`` go into each episode's ``meta["camera"]``, and it stays put while a
take records. The SpaceMouse is read through spacenavd's socket.

Each gripper floats free and is welded, softly, to a mocap target the input
moves, so the desk, the tray and the bricks stop it; the input is held within
``LEASH`` of a gripper they hold back. The finger pads grip like the
specialist's.
"""

import argparse
import json
import socket
import struct
import threading
import time
from dataclasses import asdict
from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response
from websockets.sync.server import ServerConnection, serve

from specialist_sim import episode, rotation
from specialist_sim.camera.render import parts
from specialist_sim.env import IMPRATIO, PHYSICS_DT, ROWWISE, SOLIMP, SOLREF, Objects
from specialist_sim.episode import Episode, Rows
from specialist_sim.gripper import DRAWN, GRIPPING, HANDS, OPEN, SHUT
from specialist_sim.handheld.server import _packed
from specialist_sim.tasks import desk
from specialist_sim.tasks.sort_lego import SortLego
from specialist_sim.tasks.sort_lego.initial import home as start_pose

HERE = Path(__file__).resolve().parent
UMI = HERE / "umi_gripper" / "umi_gripper.xml"
PAGE = HERE / "c_page.html"
_POSE_JOINTS = (
  "gripper_joint_x",
  "gripper_joint_y",
  "gripper_joint_z",
  "gripper_joint_rx",
  "gripper_joint_ry",
  "gripper_joint_rz",
)
# Each jaw's slide, metres: 0 stands them 83 mm apart, wide open, and this
# brings them together.
JAW_SHUT = 0.0417
# The GoPro's lens on the UMI base, where the Menagerie model's camera sits. Its
# frame, x right, y down and z forward, is the base's own.
GOPRO = (0.0, -0.092, 0.04)
# The fingers' pads, the specialist pads' friction: sliding, torsional, rolling.
PAD_FRICTION = (1.0, 0.005, 0.0001)
# The weld from each input target to its gripper, softer than any contact, so
# the table and the bricks win against it.
WELD_SOLREF = (0.02, 1.0)
# How far the input may lead a held-back gripper, metres and radians.
LEASH = (0.02, 0.2)
NOTICE = 2.0
RED, GREY = "rgba(190, 25, 20, 0.88)", "rgba(30, 30, 30, 0.8)"
GREEN, AMBER = "rgba(25, 135, 60, 0.9)", "rgba(200, 120, 0, 0.9)"
PERIOD = ROWWISE.row_dt
DRIVEN = ("right",)
RIGHT = HANDS.index("right")

# The scene camera's vertical field of view, degrees, and the frame it is meant for.
FOVY = 60.0
RESOLUTION = (640, 480)

SPNAV = (Path("/run/spnav.sock"), Path("/var/run/spnav.sock"))
# What spacenavd reports at a full push or twist.
FULL = 350.0
DEADZONE = 0.15
# The hand's speed and turn rate at a full push, m/s and rad/s.
SPEED = 0.12
TURN = 0.75
# Below the dead zone a push does nothing; above it a push goes as its share of
# the rest to this power, gentle when small and full at full.
CURVE = 2.0
# A push this many times stronger than the twist drives alone, and the same for
# a twist, so pushing does not tilt the gripper by accident. 0 lets both through.
DOMINANT = 2.0
# What the puck moves in: "gripper", the puck as the gripper's handle, or "room".
FRAME = "gripper"
# The point the gripper turns about, in the hand frame: the base, where the handle is.
GRASP = np.array([0.0, 0.0, 0.0])
# spacenavd's axes, x right and y up, written in the frame the puck moves. On
# this puck a push away from you arrives as +z and runs along the gripper's
# fingers (the room's +x when the frame is the room). A push right is +x and
# runs to the gripper's right, so the left column is -x. Up is +y. Twists use
# the same rows; the last TURNS entry keeps roll the way it was before the
# forward column was flipped. Spinning the whole mouse 180 degrees on the desk
# swaps forward and sideways relative to you; the program cannot see that turn.
AXES = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
TURNS = np.array([1.0, 1.0, -1.0])
# How long a push is trusted without a fresh report, seconds.
STALE = 0.2
# Where the right hand may go, in the room frame.
REACH = np.array([[-0.45, -0.6, desk.TOP + 0.02], [0.35, 0.6, desk.TOP + 0.6]])


def _physics(spec: mujoco.MjSpec) -> None:
  """The room's solver, so an attached gripper does not bring its own."""
  spec.option.timestep = PHYSICS_DT
  spec.option.integrator = int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
  spec.option.cone = int(mujoco.mjtCone.mjCONE_ELLIPTIC)
  spec.option.impratio = IMPRATIO
  spec.option.noslip_iterations = 0


def _umi() -> mujoco.MjSpec:
  """One UMI gripper. Its base floats free and weightless, for a weld to pull it
  to the input, and the jaws stay on their slide. The pose slides from the
  Menagerie model are gone, and so is the jaws' return spring, which held a
  shut servo 14 mm apart. The fingers' colliders are gripping pads."""
  spec = mujoco.MjSpec.from_file(str(UMI))
  _physics(spec)
  for name in _POSE_JOINTS:
    spec.delete(spec.joint(name))
    spec.delete(spec.actuator(f"{name}_act"))
  for side in ("left", "right"):
    spec.joint(f"{side}_finger_joint").stiffness = [0.0, 0.0, 0.0]
  for geom in spec.geoms:
    if geom.group == 2:
      geom.group = DRAWN
  for side in ("left", "right"):
    for geom in spec.body(f"{side}_finger_holder").geoms:
      if geom.contype or geom.conaffinity:
        geom.condim = GRIPPING
        geom.friction = list(PAD_FRICTION)
        geom.priority = 1
  base = spec.bodies[1]
  base.name = "base"
  base.pos = [0.0, 0.0, 0.0]
  base.quat = [1.0, 0.0, 0.0, 0.0]
  base.add_freejoint(name="free")
  base.add_site(name="gopro", pos=list(GOPRO))
  for body in spec.bodies[1:]:
    body.gravcomp = 1.0
  return spec


def _aimed(pose: np.ndarray) -> np.ndarray:
  """The UMI pose, ``(7,)``, that stands in for a hand pose.

  The hand's x is its fingers and its z is up. The UMI body's z runs out along
  the jaws and its -y faces the camera, so that side stays up.
  """
  stand = rotation.to_matrix(pose[3:7])
  fingers, across, up = stand[:, 0], stand[:, 1], stand[:, 2]
  axes = np.column_stack([-across, -up, fingers])
  return np.concatenate([pose[:3], rotation.from_matrix(axes)])


def _hand(pose: np.ndarray) -> np.ndarray:
  """The hand pose, ``(7,)``, a UMI body pose stands for. The inverse of ``_aimed``."""
  stand = rotation.to_matrix(pose[3:7])
  axes = np.column_stack([stand[:, 2], -stand[:, 0], -stand[:, 1]])
  return np.concatenate([pose[:3], rotation.from_matrix(axes)])


def _leashed(command: np.ndarray, stands: np.ndarray) -> np.ndarray:
  """``command``, a hand pose ``(7,)``, drawn back to within ``LEASH`` of where
  the hand ``stands``."""
  reach, turn = LEASH
  lead = command[:3] - stands[:3]
  far = float(np.linalg.norm(lead))
  at = stands[:3] + lead * min(1.0, reach / far) if far > 0.0 else command[:3]
  twist = rotation.log(rotation.multiply(command[3:7], rotation.conjugate(stands[3:7])))
  angle = float(np.linalg.norm(twist))
  if angle > turn:
    quat = rotation.multiply(rotation.exp(twist * turn / angle), stands[3:7])
  else:
    quat = command[3:7]
  return np.concatenate([at, quat])


def _jaw(opening: float) -> float:
  """Each jaw's slide, metres, for an opening on the shut-to-open scale."""
  open_by = np.clip((opening - SHUT) / (OPEN - SHUT), 0.0, 1.0)
  return float((1.0 - open_by) * JAW_SHUT)


def _opening(jaw: float) -> float:
  """The shut-to-open number for a jaw slide in metres."""
  return float(SHUT + (1.0 - np.clip(jaw / JAW_SHUT, 0.0, 1.0)) * (OPEN - SHUT))


def looking(at: np.ndarray, target: np.ndarray) -> np.ndarray:
  """A camera pose, ``(7,)``, at ``at`` looking at ``target``: its -z ahead and
  its y as near up as that allows, as MuJoCo and three.js both aim a camera."""
  back = at - target
  back /= np.linalg.norm(back)
  right = np.cross([0.0, 0.0, 1.0], back)
  right /= np.linalg.norm(right)
  up = np.cross(back, right)
  return np.concatenate([at, rotation.from_matrix(np.column_stack([right, up, back]))])


class Rig:
  """The sort-lego room, two UMI grippers and the scene camera, stepped one
  recorded row at a time."""

  def __init__(self, task: SortLego) -> None:
    self.task = task
    spec = task.spec()
    task.lighting.stand(spec)
    _physics(spec)
    for hand in HANDS:
      spec.attach(_umi(), prefix=f"{hand}_", frame=spec.worldbody.add_frame())
      spec.worldbody.add_body(name=f"{hand}_target", mocap=True)
      spec.add_equality(
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1=f"{hand}_target",
        name2=f"{hand}_base",
        data=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        solref=list(WELD_SOLREF),
      )
    spec.worldbody.add_body(name="pov", mocap=True).add_camera(name="pov", fovy=FOVY)
    self.model = spec.compile()
    colliding = (self.model.geom_contype != 0) | (self.model.geom_conaffinity != 0)
    self.model.geom_solref[colliding] = SOLREF
    self.model.geom_solimp[colliding] = SOLIMP
    self.data = mujoco.MjData(self.model)
    self._mocap = np.array(
      [self.model.body(f"{hand}_target").mocapid[0] for hand in HANDS]
    )
    self._free = [self.model.joint(f"{hand}_free") for hand in HANDS]
    self._pov = int(self.model.body("pov").mocapid[0])
    self._fingers = {
      hand: [
        self.model.joint(f"{hand}_{side}_finger_joint").qposadr[0]
        for side in ("left", "right")
      ]
      for hand in HANDS
    }
    self._servo = [self.model.actuator(f"{hand}_fingers_actuator").id for hand in HANDS]
    names = [
      mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_MESH, i) or ""
      for i in range(self.model.nmesh)
    ]
    pads = [name.endswith(("left_finger", "right_finger")) for name in names]
    self._pad = np.array(
      [
        0 <= self.model.geom_dataid[g] < len(pads)
        and self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        and pads[self.model.geom_dataid[g]]
        and self.model.geom_contype[g] != 0
        for g in range(self.model.ngeom)
      ]
    )
    self._bricks = [self.model.body(name).id for name in self._brick_names()]
    self._brick_q = np.array(
      [
        self.model.joint(f"brick_{i}_joint").qposadr[0]
        for i in range(len(self._bricks))
      ]
    )
    of = np.full(self.model.nbody, -1)
    of[self._bricks] = np.arange(len(self._bricks))
    self._object_of = of[self.model.body_rootid[self.model.geom_bodyid]]
    self._ends = np.zeros((self.model.ngeom, self.model.ngeom), np.bool_)
    for body, fails in task.fails.items():
      ends = [
        self.model.geom(g).name.startswith(fails) for g in range(self.model.ngeom)
      ]
      self._ends[np.ix_(self.model.geom_bodyid == self.model.body(body).id, ends)] = (
        True
      )
    self.command = np.zeros((len(HANDS), 8))
    self.laid = np.zeros((len(self._bricks), 7))
    self.seed = 0

  def _brick_names(self) -> list[str]:
    names = []
    index = 0
    while True:
      try:
        self.model.body(f"brick_{index}")
      except KeyError:
        return names
      names.append(f"brick_{index}")
      index += 1

  def look(self, pose: np.ndarray) -> None:
    """Stand the scene camera at ``pose``, ``(7,)``."""
    self.data.mocap_pos[self._pov] = pose[:3]
    self.data.mocap_quat[self._pov] = pose[3:7]

  def lay(self, seed: int, *, keep_hands: bool) -> None:
    """Lay ``seed``, skipping any that would start a brick inside a gripper."""
    laid = seed
    for tries in range(50):
      hands, bricks = self.task.draw(np.random.default_rng(laid), DRIVEN)
      if not keep_hands:
        self.command = hands.copy()
      self._write_bricks(bricks)
      self._apply()
      mujoco.mj_forward(self.model, self.data)
      if not self._touching():
        break
      laid = seed + tries + 1
    self.laid = bricks
    self.seed = laid
    self._settle()

  def rest(self) -> None:
    """Stand the driven hand on the pose a layout starts it at."""
    self.command[RIGHT] = start_pose("right")
    self._apply()

  def _write_bricks(self, bricks: np.ndarray) -> None:
    for index, pose in enumerate(bricks):
      at = int(self._brick_q[index])
      self.data.qpos[at : at + 7] = pose
      dof = int(self.model.joint(f"brick_{index}_joint").dofadr[0])
      self.data.qvel[dof : dof + 6] = 0.0

  def _apply(self) -> None:
    """Put each gripper and its target on its command, still, and send the jaws there."""
    for index, hand in enumerate(HANDS):
      pose = _aimed(self.command[index, :7])
      self.data.mocap_pos[self._mocap[index]] = pose[:3]
      self.data.mocap_quat[self._mocap[index]] = pose[3:]
      free = self._free[index]
      self.data.qpos[free.qposadr[0] : free.qposadr[0] + 7] = pose
      self.data.qvel[free.dofadr[0] : free.dofadr[0] + 6] = 0.0
      jaw = _jaw(self.command[index, 7])
      self.data.ctrl[self._servo[index]] = jaw
      for at in self._fingers[hand]:
        self.data.qpos[at] = jaw

  def _settle(self) -> None:
    for _ in range(round(self.task.settle / PHYSICS_DT)):
      self._apply()
      mujoco.mj_step(self.model, self.data)

  def step(self) -> None:
    """One recorded row: each gripper is pulled to its command, the room runs,
    and a command a gripper could not follow is held within ``LEASH`` of it."""
    for index in range(len(HANDS)):
      pose = _aimed(self.command[index, :7])
      self.data.mocap_pos[self._mocap[index]] = pose[:3]
      self.data.mocap_quat[self._mocap[index]] = pose[3:]
      self.data.ctrl[self._servo[index]] = _jaw(self.command[index, 7])
    mujoco.mj_step(self.model, self.data, nstep=round(PERIOD / PHYSICS_DT))
    stands = self.state()
    for index in range(len(HANDS)):
      self.command[index, :7] = _leashed(self.command[index, :7], stands[index, :7])

  def state(self) -> np.ndarray:
    """Both hands as they stand, ``(hands, 8)``, in the task's hand frame."""
    out = np.zeros((len(HANDS), 8))
    for index, hand in enumerate(HANDS):
      body = self.model.body(f"{hand}_base").id
      pose = np.concatenate([self.data.xpos[body], self.data.xquat[body]])
      out[index, :7] = _hand(pose)
      jaw = float(np.mean([self.data.qpos[at] for at in self._fingers[hand]]))
      out[index, 7] = _opening(jaw)
    return out

  def _touching(self) -> bool:
    one, other = self.data.contact.geom.T
    if len(one) == 0:
      return False
    objects = self._object_of >= 0
    return bool(
      (objects[one] & self._pad[other] | objects[other] & self._pad[one]).any()
    )

  def objects(self) -> Objects:
    held = np.zeros((1, len(self._bricks)), np.bool_)
    failed = np.zeros(1, np.bool_)
    if self.data.ncon:
      one, other = self.data.contact.geom.T
      touched = np.concatenate(
        [self._object_of[other][self._pad[one]], self._object_of[one][self._pad[other]]]
      )
      held[0, touched[touched >= 0]] = True
      failed[0] = self._ends[one, other].any() | self._ends[other, one].any()
    poses = np.concatenate(
      [self.data.xpos[self._bricks], self.data.xquat[self._bricks]], axis=-1
    )
    return Objects(
      poses=poses[None],
      velocity=self.data.cvel[self._bricks][None],
      held=held,
      laid=self.laid[None],
      failed=failed,
    )


class SpaceMouse:
  """A SpaceMouse through spacenavd's socket, read from a thread of its own.

  spacenavd's first protocol sends eight int32 a packet: 0 then the six axes
  and a period for a push, 1 or 2 then the button for a press or a release.
  """

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._motion = np.zeros(6)
    self._at = 0.0
    self._presses: list[int] = []
    self.connected = False
    threading.Thread(target=self._run, name="spacemouse", daemon=True).start()

  def read(self) -> tuple[np.ndarray, list[int]]:
    """The push in hand, ``(6,)`` from -1 to 1, zero once stale, and the buttons
    pressed since the last read."""
    with self._lock:
      motion = self._motion.copy() if time.perf_counter() - self._at < STALE else None
      presses, self._presses = self._presses, []
    if motion is None:
      return np.zeros(6), presses
    return shaped(np.clip(motion / FULL, -1.0, 1.0)), presses

  def _run(self) -> None:
    while True:
      path = next((path for path in SPNAV if path.exists()), None)
      if path is None:
        time.sleep(1.0)
        continue
      try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as link:
          link.connect(str(path))
          self.connected = True
          pending = b""
          while chunk := link.recv(4096):
            pending += chunk
            while len(pending) >= 32:
              packet, pending = pending[:32], pending[32:]
              self._take(struct.unpack("8i", packet))
      except OSError:
        pass
      self.connected = False
      time.sleep(1.0)

  def _take(self, packet: tuple[int, ...]) -> None:
    kind, *rest = packet
    with self._lock:
      if kind == 0:
        self._motion = np.array(rest[:6], np.float64)
        self._at = time.perf_counter()
      elif kind == 1:
        self._presses.append(rest[0])


def shaped(motion: np.ndarray) -> np.ndarray:
  """A push ``(6,)`` from -1 to 1 made easy to drive: each axis starts from
  zero at the dead zone's edge and rises along ``CURVE``, and whichever of the
  push and the twist is ``DOMINANT`` times the other silences it."""
  out = np.sign(motion) * np.clip((np.abs(motion) - DEADZONE) / (1.0 - DEADZONE), 0, 1)
  out = np.sign(out) * np.abs(out) ** CURVE
  push, twist = np.abs(out[:3]).max(), np.abs(out[3:]).max()
  if DOMINANT and push > DOMINANT * twist:
    out[3:] = 0.0
  elif DOMINANT and twist > DOMINANT * push:
    out[:3] = 0.0
  return out


def steer(command: np.ndarray, motion: np.ndarray) -> np.ndarray:
  """A hand ``(8,)`` carried one row along a SpaceMouse push ``(6,)``, kept
  inside ``REACH``. With ``FRAME`` ``"gripper"`` the puck is the gripper's
  handle: a push forward runs along the fingers and a twist turns about
  ``GRASP``, between the jaws. With ``"room"`` it moves along the room's axes and
  turns about the base."""
  out = command.copy()
  move = AXES @ motion[:3] * SPEED * PERIOD
  spin = AXES @ (motion[3:] * TURNS) * TURN * PERIOD
  if FRAME == "gripper":
    stand = rotation.to_matrix(command[3:7])
    pivot = command[:3] + stand @ GRASP
    turned = rotation.multiply(command[3:7], rotation.exp(spin))
    turned /= np.linalg.norm(turned)
    out[:3] = pivot + stand @ move - rotation.to_matrix(turned) @ GRASP
    out[3:7] = turned
  else:
    out[:3] = command[:3] + move
    out[3:7] = rotation.multiply(rotation.exp(spin), command[3:7])
    out[3:7] /= np.linalg.norm(out[3:7])
  out[:3] = np.clip(out[:3], *REACH)
  return out


class Browser:
  """The page, ``c_page.html``, and its socket on one port, served from a thread.

  Page to server: ``command`` (``toggle``, ``drop``, ``layout``) and ``camera``
  (the camera block's pose). Server to page: ``scene`` once a page connects,
  ``frame`` at each ``show``. Poses are ``[x, y, z, w, x, y, z]``.
  """

  def __init__(
    self,
    model: mujoco.MjModel,
    geom_xpos: np.ndarray,
    geom_xmat: np.ndarray,
    focus: np.ndarray,
    camera: np.ndarray,
    port: int,
  ) -> None:
    self._drawn = parts(model)
    self._moving = [
      row for row, part in enumerate(self._drawn) if model.body_weldid[part.body] != 0
    ]
    geoms: list[dict[str, Any]] = []
    for part in self._drawn:
      if model.geom_type[part.geom] == mujoco.mjtGeom.mjGEOM_MESH:
        geoms.append(
          {
            "kind": "mesh",
            "vertices": _packed(part.vertices),
            "faces": _packed(part.faces.astype(np.uint32).ravel()),
          }
        )
      else:
        geoms.append({"kind": "box", "size": part.size.tolist()})
      geoms[-1]["color"] = part.albedo.tolist()
    self._scene = {
      "type": "scene",
      "geoms": geoms,
      "moving": self._moving,
      "poses": _packed(self._poses(geom_xpos, geom_xmat, range(len(self._drawn)))),
      "focus": focus.tolist(),
      "fovy": FOVY,
      "aspect": RESOLUTION[0] / RESOLUTION[1],
    }
    self._lock = threading.Lock()
    self._commands: list[str] = []
    self._camera = camera.copy()
    self.locked = False
    self._frame = ""
    self._version = 0
    server = serve(self._talk, "0.0.0.0", port, process_request=_page)
    threading.Thread(target=server.serve_forever, name="page", daemon=True).start()

  def _poses(
    self, geom_xpos: np.ndarray, geom_xmat: np.ndarray, rows: range | list[int]
  ) -> np.ndarray:
    out = np.empty((len(rows), 7), np.float32)
    for at, row in enumerate(rows):
      geom = self._drawn[row].geom
      out[at, :3] = geom_xpos[geom]
      out[at, 3:] = rotation.from_matrix(geom_xmat[geom])
    return out

  def poll(self) -> tuple[list[str], np.ndarray]:
    """The commands since the last poll, oldest first, and the camera's pose."""
    with self._lock:
      commands, self._commands = self._commands, []
      return commands, self._camera.copy()

  def show(
    self, geom_xpos: np.ndarray, geom_xmat: np.ndarray, status: dict[str, Any]
  ) -> None:
    with self._lock:
      message = {
        "type": "frame",
        "poses": _packed(self._poses(geom_xpos, geom_xmat, self._moving)),
        "camera": self._camera.tolist(),
        "status": status,
      }
      self._frame = json.dumps(message)
      self._version += 1

  def _read(self, message: dict[str, Any]) -> None:
    with self._lock:
      if message["type"] == "command":
        self._commands.append(str(message["name"]))
      elif message["type"] == "camera" and not self.locked:
        pose = np.asarray(message["pose"], np.float64)
        if pose.shape == (7,) and np.isfinite(pose).all():
          pose[3:] /= np.linalg.norm(pose[3:])
          self._camera = pose

  def _talk(self, connection: ServerConnection) -> None:
    with self._lock:
      connection.send(json.dumps({**self._scene, "camera": self._camera.tolist()}))
    shown = -1
    try:
      while True:
        try:
          self._read(json.loads(connection.recv(timeout=0.005)))
        except TimeoutError:
          pass
        with self._lock:
          frame, version = self._frame, self._version
        if version != shown and frame:
          shown = version
          connection.send(frame)
    except ConnectionClosed:
      return


def _page(connection: ServerConnection, request: Request) -> Response | None:
  """The page on a plain request, the socket on an upgrade."""
  if request.headers.get("Upgrade", "").lower() == "websocket":
    return None
  response = connection.respond(HTTPStatus.OK, PAGE.read_text())
  del response.headers["Content-Type"]
  response.headers["Content-Type"] = "text/html; charset=utf-8"
  response.headers["Cache-Control"] = "no-store"
  return response


def _row(rig: Rig, stamp: float) -> Rows:
  return Rows(
    timestamp=np.array([stamp]),
    state=rig.state()[None],
    setpoint=rig.command.copy()[None],
    qpos=rig.data.qpos.copy()[None],
  )


def run(
  task: SortLego,
  out: Path,
  port: int,
  cut: float,
  seed: int,
  keep_empty: bool,
  longest: float,
) -> None:
  """Serve the page and record into ``out``. A take stops and is kept after
  ``longest`` seconds."""
  rig = Rig(task)
  rig.lay(seed, keep_hands=False)
  focus = task.focus
  camera = looking(focus + np.array([-0.6, 0.35, 0.45]), focus)
  rig.look(camera)
  mujoco.mj_forward(rig.model, rig.data)
  page = Browser(rig.model, rig.data.geom_xpos, rig.data.geom_xmat, focus, camera, port)
  mouse = SpaceMouse()
  print(f"open http://localhost:{port}")
  print(f"episodes go to {out}")

  taken: list[Rows] | None = None
  recording = False
  name = ""
  kept, total = 0, 0.0
  notice = ("", GREY, 0.0)
  done = False
  streak = 0
  dwell = max(1, round(task.dwell / PERIOD))

  def notify(headline: str, color: str) -> None:
    nonlocal notice
    notice = (headline, color, time.perf_counter() + NOTICE)

  def save(rows: list[Rows], headline: str, color: str, *, force: bool = False) -> None:
    nonlocal kept, total
    verdict = rig.task.judge(rig.objects())
    if rows and (force or keep_empty or verdict.progress[0] > 0):
      counts = {key: int(value[0]) for key, value in verdict.counts.items()}
      meta = {
        "task": f"{type(rig.task).__module__}:{type(rig.task).__qualname__}",
        "fields": asdict(rig.task),
        "gripper": "umi",
        "hands": list(HANDS),
        "driven": list(DRIVEN),
        "input": "spacemouse",
        "opening": [SHUT, OPEN],
        "jaw_shut": JAW_SHUT,
        "camera": {
          "name": "pov",
          "pose": camera.tolist(),
          "fovy": FOVY,
          "resolution": list(RESOLUTION),
        },
        "seed": int(rig.seed),
        "score": counts,
      }
      episode.save(out, Episode(name, episode.joined(rows), meta))
      kept += 1
      total += len(rows) * PERIOD
      notify(f"{headline} #{kept}", color)
      print(f"kept {name}, progress {verdict.progress[0]:.2f}")
    elif rows:
      notify("Not kept: nothing sorted", GREY)

  def relay() -> None:
    nonlocal done, streak
    rig.lay(rig.seed + 1, keep_hands=True)
    done = False
    streak = 0

  def stop() -> None:
    """Stop capturing. The rows stay until D saves them or Escape scraps them."""
    nonlocal recording, done
    recording = False
    page.locked = False
    done = False
    notify("Stopped", AMBER)

  due = time.perf_counter()
  while True:
    commands, camera = page.poll()
    rig.look(camera)
    for command in commands:
      if command == "toggle" and taken is None:
        taken, streak = [], 0
        recording = True
        page.locked = True
        notify("Recording", RED)
      elif command == "toggle" and recording:
        stop()
      elif command == "toggle":
        notify("D saves, Esc scraps", GREY)
      elif command == "save" and taken:
        save(taken, "Kept", GREEN, force=True)
        taken, recording = None, False
        page.locked = False
        relay()
      elif command == "drop" and taken is not None:
        if taken:
          notify("Discarded", GREY)
        taken, recording = None, False
        page.locked = False
        relay()
      elif command == "layout" and taken is None:
        relay()
      elif command == "home" and not recording:
        rig.rest()
        notify("Home", GREY)

    motion, presses = mouse.read()
    rig.command[RIGHT] = steer(rig.command[RIGHT], motion)
    for button in presses:
      rig.command[RIGHT, 7] = SHUT if button == 0 else OPEN

    if done and taken is None:
      relay()
    rig.step()
    verdict = rig.task.judge(rig.objects())
    streak = streak + 1 if verdict.progress[0] >= 1.0 else 0
    done = bool(verdict.failed[0] or streak >= dwell)
    if recording:
      if not taken:
        name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
      taken.append(_row(rig, len(taken) * PERIOD))
      if done or len(taken) >= round(longest / PERIOD):
        if done and streak < dwell:
          taken[:] = taken[: -round(cut / PERIOD) or None]
        stop()

    headline, color, until = notice
    if time.perf_counter() >= until:
      if recording:
        headline, color = "Recording", RED
      elif taken:
        headline, color = "Stopped", AMBER
      else:
        headline, color = "Paused", GREY
    status = {
      "headline": headline,
      "color": color,
      "recording": recording,
      "seconds": 0.0 if taken is None else len(taken) * PERIOD,
      "longest": longest,
      "detail": f"{kept} kept · {total / 60:.1f} min · seed {rig.seed}",
      "progress": float(verdict.progress[0]),
      "device": "SpaceMouse connected"
      if mouse.connected
      else "SpaceMouse: no spacenavd",
    }
    page.show(rig.data.geom_xpos, rig.data.geom_xmat, status)
    due += PERIOD
    wait = due - time.perf_counter()
    if wait > 0:
      time.sleep(wait)
    elif wait < -0.1:
      due = time.perf_counter()


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--out", type=Path, default=Path("recordings/umi"))
  parser.add_argument("--port", type=int, default=8012)
  parser.add_argument("--mode", choices=("drop", "pile"), default="drop")
  parser.add_argument("--bricks", type=int, default=None)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--cut", type=float, default=1.0)
  parser.add_argument(
    "--keep-empty",
    action="store_true",
    help="keep a stopped take even when no brick was sorted",
  )
  parser.add_argument(
    "--longest", type=float, default=60.0, help="seconds a take may run"
  )
  args = parser.parse_args()
  run(
    SortLego(mode=args.mode, bricks=args.bricks),
    args.out.expanduser(),
    args.port,
    args.cut,
    args.seed,
    args.keep_empty,
    args.longest,
  )


if __name__ == "__main__":
  main()
