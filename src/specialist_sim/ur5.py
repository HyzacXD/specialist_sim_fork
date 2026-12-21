"""A UR5 carrying a gripper. ``UR5`` arms the right hand and the left waits aside.

``UR5Left`` is that mount mirrored to the left of the tray. ``UR5Pair`` arms
both, at the near end of each side of the tray and clear of each other. On the
wider desk the column sits on the top. Both wrists use the same flange: the
hand sits on the last joint's axis, so that joint yaws the gripper.

The arm is the UR5 from the ROS-Industrial ``ur_description`` (the classic
chain, with its visual meshes). ``tool0`` is the hand's base tag, so a
commanded pose is an inverse-kinematics target and the joint servos track
that solution. A hand this rig does not arm is fixed where an undriven hand waits.
"""

from pathlib import Path
from typing import ClassVar

import mujoco
import numpy as np
from mujoco.batch import Batch

from specialist_sim import rotation
from specialist_sim.arrays import Float64Array
from specialist_sim.gripper import ACROSS, DRAWN, HANDS
from specialist_sim.tasks.sort_lego.initial import aside

# The flattened Universal Robots UR5 description, meshes beside it.
_URDF = Path(__file__).resolve().parent / "assets" / "ur5" / "ur5.urdf"

_JOINTS = (
  "shoulder_pan_joint",
  "shoulder_lift_joint",
  "elbow_joint",
  "wrist_1_joint",
  "wrist_2_joint",
  "wrist_3_joint",
)
# Stiffness, damping, and the torque limit, in the joint order above.
_GAINS = (
  (600.0, 60.0, 150.0),
  (600.0, 60.0, 150.0),
  (400.0, 40.0, 150.0),
  (80.0, 8.0, 28.0),
  (80.0, 8.0, 28.0),
  (80.0, 8.0, 28.0),
)
# How fast a joint target is allowed to move, radians per second.
_JOINT_SPEED = 3.0

# Seeds for the reset solve: elbow up, in front of the desk, wrist pitched down.
_SEEDS = np.array(
  [
    [0.4, -1.3, 1.7, -1.9, -1.57, 0.0],
    [0.0, -1.6, 1.9, -1.8, -1.57, 0.4],
    [1.0, -1.2, 1.5, -1.8, -1.57, -0.4],
    [-0.4, -1.4, 1.8, -2.0, -1.57, 0.8],
    [0.6, -0.8, 1.2, -1.9, -1.57, 0.0],
    [0.3, -2.0, 2.2, -1.6, -1.57, 0.0],
    [0.8, -1.0, 0.6, -1.2, -1.57, 1.0],
    [0.0, -1.2, -1.4, -1.2, 1.57, 0.0],
  ]
)


# In front of the desk (its near edge is x = -0.30), shoulder just above the top.
_FRONT = -0.48
_HEIGHT = 0.75
# The near end of each side of the tray, just clear of it. Further out to the
# side and the arm cannot get into the bin. The wider desk still runs under
# these, so the column sits on that top instead of passing through it.
_BESIDE_X = -0.50
_BESIDE_Y = 0.32


def _column(spec: mujoco.MjSpec, pos: Float64Array) -> tuple[float, float]:
  """The pedestal's half-height and its center, in the mount's frame.

  The column runs from the floor up to the base. A base standing on the desk
  starts at the desktop instead, so the column sits on the top.
  """
  floor = 0.0
  for geom in spec.geoms:
    if geom.name != "desk_top":
      continue
    center = np.asarray(geom.pos, np.float64)
    half = np.asarray(geom.size, np.float64)
    if np.all(np.abs(pos[:2] - center[:2]) <= half[:2]):
      floor = float(center[2] + half[2]) + 0.002
      break
  span = max(float(pos[2]) - floor, 0.02)
  return span / 2, -span / 2


def _beside(hand: str) -> tuple[Float64Array, Float64Array]:
  """This hand's base nearer the tray, position then ``wxyz``.

  The right yaw is the single arm's quarter turn. The left is that mount
  mirrored across the desk's center line.
  """
  side = ACROSS[hand]
  return (
    np.array([_BESIDE_X, side * _BESIDE_Y, _HEIGHT]),
    rotation.exp(np.array([0.0, 0.0, -side * np.pi / 2])),
  )


def _flange_turn(hand: str) -> Float64Array:
  """A quarter turn about z, the same on both hands.

  The last joint spins about the wrist's Y. This turn lays the fingers on
  that axis, and the hand is placed on the axis, so the joint yaws the
  gripper instead of swinging it around the wrist.
  """
  del hand
  return rotation.exp(np.array([0.0, 0.0, np.pi / 2]))


class UR5:
  """The right gripper on a UR5 standing in front of the desk's right side.

  ``BASE`` is the base link's pose in the room, position then ``wxyz``. Move
  ``BASE`` to remount the single right arm. ``UR5Left`` and ``UR5Pair`` stand
  beside the tray instead.
  """

  armed: ClassVar[tuple[str, ...]] = ("right",)
  # Yawed a quarter turn so the wrist reaches the tray and both bins.
  BASE: ClassVar[tuple[Float64Array, Float64Array]] = (
    np.array([_FRONT, -0.20, _HEIGHT]),
    rotation.exp(np.array([0.0, 0.0, np.pi / 2])),
  )

  @classmethod
  def mount(cls, hand: str) -> tuple[Float64Array, Float64Array]:
    """The base link's pose for one armed hand, position then ``wxyz``."""
    return cls.BASE

  @classmethod
  def attach(cls, spec: mujoco.MjSpec, hand: str) -> mujoco.MjsBody:
    if hand not in cls.armed:
      parked = aside(hand)
      return spec.worldbody.add_body(
        name=f"{hand}_gripper_park", pos=parked[:3].tolist(), quat=parked[3:7].tolist()
      )
    prefix = f"{hand}_gripper_"
    pos, quat = cls.mount(hand)
    mount = spec.worldbody.add_body(
      name=f"{prefix}mount", pos=pos.tolist(), quat=quat.tolist()
    )
    half, center = _column(spec, pos)
    mount.add_geom(
      name=f"{prefix}pedestal",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, center],
      size=[0.07, half],
      rgba=[0.35, 0.35, 0.38, 1.0],
      group=DRAWN,
      contype=0,
      conaffinity=0,
    )
    arm = mujoco.MjSpec.from_file(str(_URDF))
    # The description's fixed ``base`` frame would take the gripper's body name.
    arm.body("base").name = "ur_base"
    limits = {}
    for joint in arm.joints:
      # The URDF importer already stores a hinge range in radians, and compile
      # keeps it. ``add_joint`` is the call that wants degrees.
      limits[joint.name] = (float(joint.range[0]), float(joint.range[1]))
      joint.limited = True
    # The importer keeps the collision meshes, and neighbouring links overlap,
    # so those contacts fling the wrist. Draw them, but don't let them collide.
    # The ee frame's box is only a placeholder.
    for geom in arm.geoms:
      geom.contype = 0
      geom.conaffinity = 0
      if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
        geom.group = DRAWN
        geom.rgba = [0.45, 0.48, 0.52, 1.0]
      else:
        geom.group = 3
    # The flange sits on the wrist's +Y, which is the last joint's axis.
    # Keep the hand on that axis: a turn that only reorients it would leave
    # the gripper out to the side, and the joint would orbit the hand.
    tool = arm.body("tool0")
    turn = _flange_turn(hand)
    tool.quat = rotation.multiply(turn, np.asarray(tool.quat, np.float64)).tolist()
    fingers = rotation.rotate(
      np.asarray(tool.quat, np.float64), np.array([1.0, 0.0, 0.0])
    )
    tool.pos = (0.0823 * fingers).tolist()
    spec.attach(arm, prefix=prefix, frame=mount.add_frame())
    for name, (kp, kv, cap) in zip(_JOINTS, _GAINS, strict=True):
      low, high = limits[name]
      spec.add_actuator(
        name=f"{prefix}{name}",
        target=f"{prefix}{name}",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        gainprm=[kp] + [0.0] * 9,
        biastype=mujoco.mjtBias.mjBIAS_AFFINE,
        biasprm=[0.0, -kp, -kv] + [0.0] * 7,
        forcelimited=True,
        forcerange=[-cap, cap],
        ctrllimited=True,
        ctrlrange=[low, high],
      )
    for name in (
      "ur_base",
      "base_link",
      "shoulder_link",
      "upper_arm_link",
      "forearm_link",
      "wrist_1_link",
      "wrist_2_link",
      "wrist_3_link",
      "ee_link",
      "tool0",
    ):
      spec.body(f"{prefix}{name}").gravcomp = 1.0
    return spec.body(f"{prefix}tool0")

  def __init__(self, model: mujoco.MjModel) -> None:
    self._model = model
    self._data = mujoco.MjData(model)
    self._armed = [hand in type(self).armed for hand in HANDS]
    self._qadr = np.full((len(HANDS), len(_JOINTS)), -1)
    self._dof = np.full((len(HANDS), len(_JOINTS)), -1)
    self._act = np.full((len(HANDS), len(_JOINTS)), -1)
    self._flange = np.full(len(HANDS), -1)
    self._lower = np.zeros((len(HANDS), len(_JOINTS)))
    self._upper = np.zeros((len(HANDS), len(_JOINTS)))
    for index, hand in enumerate(HANDS):
      if not self._armed[index]:
        continue
      prefix = f"{hand}_gripper_"
      for joint, name in enumerate(_JOINTS):
        hinge = model.joint(f"{prefix}{name}")
        self._qadr[index, joint] = hinge.qposadr[0]
        self._dof[index, joint] = hinge.dofadr[0]
        self._lower[index, joint] = hinge.range[0]
        self._upper[index, joint] = hinge.range[1]
        self._act[index, joint] = model.actuator(f"{prefix}{name}").id
      self._flange[index] = model.body(f"{prefix}tool0").id

  def place(self, qpos: Float64Array, index: int, pose: Float64Array) -> None:
    if not self._armed[index]:
      return
    qpos[self._qadr[index]] = self._solve(
      qpos, index, pose, (*_SEEDS, qpos[self._qadr[index]])
    )

  def command(
    self, setpoint: Float64Array, twist: Float64Array, seconds: float, sim: Batch
  ) -> None:
    del twist
    step = _JOINT_SPEED * seconds
    for index, armed in enumerate(self._armed):
      if not armed:
        continue
      addr = self._qadr[index]
      goal = np.stack(
        [
          self._solve(
            sim.qpos[env],
            index,
            setpoint[env, index],
            (sim.qpos[env, addr],),
            iterations=12,
          )
          for env in range(setpoint.shape[0])
        ]
      )
      sim.ctrl[:, self._act[index]] = sim.qpos[:, addr] + np.clip(
        goal - sim.qpos[:, addr], -step, step
      )

  def _solve(
    self,
    qpos: Float64Array,
    index: int,
    pose: Float64Array,
    seeds: tuple[Float64Array, ...],
    iterations: int = 40,
  ) -> Float64Array:
    """Joint angles putting this hand's flange on ``pose``, ``(7,)``."""
    best = np.asarray(seeds[0], np.float64)
    best_cost = np.inf
    for seed in seeds:
      found, cost = self._iterate(
        qpos, index, pose, np.asarray(seed, np.float64), iterations
      )
      if cost < best_cost:
        best, best_cost = found, cost
    return best

  def _iterate(
    self,
    qpos: Float64Array,
    index: int,
    pose: Float64Array,
    seed: Float64Array,
    iterations: int,
  ) -> tuple[Float64Array, float]:
    data = self._data
    data.qpos[:] = qpos
    addr = self._qadr[index]
    data.qpos[addr] = np.clip(seed, self._lower[index], self._upper[index])
    body = int(self._flange[index])
    dof = self._dof[index]
    jacp, jacr = np.zeros((3, self._model.nv)), np.zeros((3, self._model.nv))
    target = np.array(pose[3:7], np.float64, copy=True)
    target /= max(float(np.linalg.norm(target)), 1e-12)
    current = np.empty(4)
    difference = np.empty(4)
    rot_err = np.empty(3)
    for _ in range(iterations):
      mujoco.mj_kinematics(self._model, data)
      # The Jacobian reads the motion axes, which kinematics alone does not fill.
      mujoco.mj_comPos(self._model, data)
      pos_err = pose[:3] - data.xpos[body]
      current = np.empty(4)
      mujoco.mju_negQuat(current, data.xquat[body])
      difference = np.empty(4)
      mujoco.mju_mulQuat(difference, target, current)
      rot_err = np.empty(3)
      mujoco.mju_quat2Vel(rot_err, difference, 1.0)
      if (
        float(np.linalg.norm(pos_err)) < 1e-4 and float(np.linalg.norm(rot_err)) < 1e-3
      ):
        break
      mujoco.mj_jacBody(self._model, data, jacp, jacr, body)
      jac = np.vstack((jacp[:, dof], jacr[:, dof]))
      err = np.concatenate((pos_err, rot_err))
      damping = 1e-3 * np.eye(6)
      delta = jac.T @ np.linalg.solve(jac @ jac.T + damping, err)
      norm = float(np.linalg.norm(delta))
      if norm > 0.4:
        delta *= 0.4 / norm
      data.qpos[addr] = np.clip(
        data.qpos[addr] + delta, self._lower[index], self._upper[index]
      )
    mujoco.mj_kinematics(self._model, data)
    mujoco.mj_comPos(self._model, data)
    pos = float(np.linalg.norm(pose[:3] - data.xpos[body]))
    mujoco.mju_negQuat(current, data.xquat[body])
    mujoco.mju_mulQuat(difference, target, current)
    mujoco.mju_quat2Vel(rot_err, difference, 1.0)
    found = data.qpos[addr].copy()
    # The last joint is the gripper's yaw. One full turn leaves the hand in
    # the same place, so take the turn nearest the seed instead of the one
    # that sits against the stop.
    period = 2.0 * np.pi
    found[5] -= period * np.round((found[5] - seed[5]) / period)
    found[5] = np.clip(found[5], self._lower[index, 5], self._upper[index, 5])
    return found, pos + 0.05 * float(np.linalg.norm(rot_err))


class _Beside(UR5):
  """Bases off to either side of the tray. The left one is the right mount
  mirrored. The flange is the same on both."""

  @classmethod
  def mount(cls, hand: str) -> tuple[Float64Array, Float64Array]:
    return _beside(hand)


class UR5Left(_Beside):
  """The left gripper on a UR5 beside the tray. The right waits aside."""

  armed: ClassVar[tuple[str, ...]] = ("left",)


class UR5Pair(_Beside):
  """A UR5 on each side, in closer to the tray than the single arm."""

  armed: ClassVar[tuple[str, ...]] = ("left", "right")
