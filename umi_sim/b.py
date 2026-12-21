"""The LEGO desk in the handheld page, with a UMI gripper on each controller.

The room, the tray, the bins, the layout and the keep/drop rules are the
sort-lego recorder. The page it serves is that recorder's page. What it writes
is that recorder's episode: ``timestamp``, ``state``, ``setpoint``, ``qpos``
and a JSON ``meta``. A hand in ``state`` is the same eight numbers, the pose
the task gives a hand and its opening from shut to open. The opening drives
the UMI jaws from 0 to 83 mm apart.

  uv run --extra handheld python umi_sim/b.py --out ~/recordings/umi

Open http://localhost:8012. Enter VR or Enter AR on the headset. The left
controller starts and the right one ends: trigger closes, X records, Y
recenters, A keeps, B drops. A desktop tab shows the same scene.
"""

import argparse
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

from specialist_sim import episode, rotation
from specialist_sim.env import IMPRATIO, PHYSICS_DT, ROWWISE, SOLIMP, SOLREF, Objects
from specialist_sim.episode import Episode, Rows
from specialist_sim.gripper import DRAWN, HANDS, OPEN, SHUT
from specialist_sim.handheld import server, xr
from specialist_sim.handheld.server import Page
from specialist_sim.handheld.xr import Inputs
from specialist_sim.tasks.sort_lego import SortLego

UMI = Path(__file__).resolve().parent / "umi_gripper" / "umi_gripper.xml"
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
NOTICE = 2.0
RED, GREY = "rgba(190, 25, 20, 0.88)", "rgba(30, 30, 30, 0.8)"
GREEN, AMBER = "rgba(25, 135, 60, 0.9)", "rgba(200, 120, 0, 0.9)"
PERIOD = ROWWISE.row_dt


def _physics(spec: mujoco.MjSpec) -> None:
  """The room's solver, so an attached gripper does not bring its own."""
  spec.option.timestep = PHYSICS_DT
  spec.option.integrator = int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
  spec.option.cone = int(mujoco.mjtCone.mjCONE_ELLIPTIC)
  spec.option.impratio = IMPRATIO
  spec.option.noslip_iterations = 0


def _umi() -> mujoco.MjSpec:
  """One UMI gripper. Its base is mocap, so a controller can place it, and the
  jaws stay on their slide. The pose slides from the Menagerie model are gone."""
  spec = mujoco.MjSpec.from_file(str(UMI))
  _physics(spec)
  for name in _POSE_JOINTS:
    spec.delete(spec.joint(name))
    spec.delete(spec.actuator(f"{name}_act"))
  for geom in spec.geoms:
    if geom.group == 2:
      geom.group = DRAWN
  base = spec.bodies[1]
  base.name = "base"
  base.pos = [0.0, 0.0, 0.0]
  base.quat = [1.0, 0.0, 0.0, 0.0]
  base.mocap = True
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


def _jaw(opening: float) -> float:
  """Each jaw's slide, metres, for an opening on the shut-to-open scale."""
  open_by = np.clip((opening - SHUT) / (OPEN - SHUT), 0.0, 1.0)
  return float((1.0 - open_by) * JAW_SHUT)


def _opening(jaw: float) -> float:
  """The shut-to-open number for a jaw slide in metres."""
  return float(SHUT + (1.0 - np.clip(jaw / JAW_SHUT, 0.0, 1.0)) * (OPEN - SHUT))


class Rig:
  """The sort-lego room and two UMI grippers, stepped one recorded row at a time."""

  def __init__(self, task: SortLego) -> None:
    self.task = task
    spec = task.spec()
    task.lighting.stand(spec)
    _physics(spec)
    for hand in HANDS:
      spec.attach(_umi(), prefix=f"{hand}_", frame=spec.worldbody.add_frame())
    self.model = spec.compile()
    colliding = (self.model.geom_contype != 0) | (self.model.geom_conaffinity != 0)
    self.model.geom_solref[colliding] = SOLREF
    self.model.geom_solimp[colliding] = SOLIMP
    self.data = mujoco.MjData(self.model)
    self._mocap = np.array(
      [self.model.body(f"{hand}_base").mocapid[0] for hand in HANDS]
    )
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
    self._scratch = mujoco.MjData(self.model)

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

  def lay(self, seed: int, *, keep_hands: bool) -> None:
    """Lay ``seed``, skipping any that would start a brick inside a gripper."""
    laid = seed
    for tries in range(50):
      hands, bricks = self.task.draw(np.random.default_rng(laid), HANDS)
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

  def _write_bricks(self, bricks: np.ndarray) -> None:
    for index, pose in enumerate(bricks):
      at = int(self._brick_q[index])
      self.data.qpos[at : at + 7] = pose
      dof = int(self.model.joint(f"brick_{index}_joint").dofadr[0])
      self.data.qvel[dof : dof + 6] = 0.0

  def _apply(self) -> None:
    """Put each gripper on its command and send the jaws there."""
    for index, hand in enumerate(HANDS):
      pose = _aimed(self.command[index, :7])
      self.data.mocap_pos[self._mocap[index]] = pose[:3]
      self.data.mocap_quat[self._mocap[index]] = pose[3:]
      jaw = _jaw(self.command[index, 7])
      self.data.ctrl[self._servo[index]] = jaw
      for at in self._fingers[hand]:
        self.data.qpos[at] = jaw

  def _settle(self) -> None:
    for _ in range(round(self.task.settle / PHYSICS_DT)):
      self._apply()
      mujoco.mj_step(self.model, self.data)

  def step(self) -> None:
    """One recorded row: the grippers hold their command, the room runs."""
    substeps = round(PERIOD / PHYSICS_DT)
    for _ in range(substeps):
      for index in range(len(HANDS)):
        pose = _aimed(self.command[index, :7])
        self.data.mocap_pos[self._mocap[index]] = pose[:3]
        self.data.mocap_quat[self._mocap[index]] = pose[3:]
        self.data.ctrl[self._servo[index]] = _jaw(self.command[index, 7])
      mujoco.mj_step(self.model, self.data)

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
  cert: Path | None,
  key: Path | None,
  cut: float,
  seed: int,
) -> None:
  """Serve the page and record into ``out``."""
  rig = Rig(task)
  rig.lay(seed, keep_hands=False)
  page = Page(
    rig.model, rig.data.geom_xpos, rig.data.geom_xmat, task.focus, port, cert, key
  )
  print(f"the headset opens http://localhost:{port}")
  print(f"episodes go to {out}")
  server.keep_reversed(port)

  anchor = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
  centered = False
  newest: Inputs | None = None
  older: Inputs | None = None
  taken: list[Rows] | None = None
  name = ""
  kept, total = 0, 0.0
  notice = ("", GREY, 0.0)
  done = False
  streak = 0
  dwell = max(1, round(task.dwell / PERIOD))

  def notify(headline: str, color: str) -> None:
    nonlocal notice
    notice = (headline, color, time.perf_counter() + NOTICE)

  def save(rows: list[Rows], headline: str, color: str) -> None:
    nonlocal kept, total
    verdict = rig.task.judge(rig.objects())
    if rows and verdict.progress[0] > 0:
      counts = {key: int(value[0]) for key, value in verdict.counts.items()}
      meta = {
        "task": f"{type(rig.task).__module__}:{type(rig.task).__qualname__}",
        "fields": asdict(rig.task),
        "gripper": "umi",
        "hands": list(HANDS),
        "opening": [SHUT, OPEN],
        "jaw_shut": JAW_SHUT,
        "seed": int(rig.seed),
        "score": counts,
      }
      episode.save(out, Episode(name, episode.joined(rows), meta))
      kept += 1
      total += len(rows) * PERIOD
      notify(f"{headline} #{kept}", color)
      print(f"kept {name}, progress {verdict.progress[0]:.2f}")
    elif rows:
      notify("Not kept", GREY)

  due = time.perf_counter()
  while True:
    poll = page.poll()
    inputs = poll.inputs
    if inputs is not None and (newest is None or inputs.at != newest.at):
      older, newest = newest, inputs
    if inputs is not None and not centered:
      anchor, centered = xr.facing(inputs.head, task.focus), True
    for command in poll.commands:
      if command == "record" and taken is None:
        taken = []
        streak = 0
      elif command in ("keep", "drop") and taken is not None:
        if command == "keep":
          save(taken, "Kept", GREEN)
        elif taken:
          notify("Dropped", GREY)
        taken = None if command == "keep" else []
        rig.lay(rig.seed + 1, keep_hands=True)
        done = False
        streak = 0
      elif command == "recenter" and inputs is not None:
        anchor = xr.facing(inputs.head, task.focus)

    if inputs is not None:
      now = time.perf_counter()
      for index, hand in enumerate(HANDS):
        if hand in inputs.hands:
          placed = xr.to_room(anchor, xr.carried(inputs, older, hand, now))
          rig.command[index] = xr.target(placed, inputs.hands[hand].trigger)
    if done:
      rig.lay(rig.seed + 1, keep_hands=True)
      done = False
      streak = 0
    rig.step()
    verdict = rig.task.judge(rig.objects())
    streak = streak + 1 if verdict.progress[0] >= 1.0 else 0
    done = bool(verdict.failed[0] or streak >= dwell)
    if taken is not None:
      if not taken:
        name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
      taken.append(_row(rig, len(taken) * PERIOD))
      if done:
        if streak >= dwell:
          save(taken, "Success", GREEN)
        else:
          save(taken[: -round(cut / PERIOD) or None], "Failed", AMBER)
        taken = []

    headline, color, until = notice
    if time.perf_counter() >= until:
      headline, color = "Paused", GREY
      if taken is not None:
        headline, color = f"REC {len(taken) * PERIOD:5.1f} s", RED
    status = {
      "headline": headline,
      "color": color,
      "detail": f"{kept} kept · {total / 60:.1f} min",
      "progress": float(verdict.progress[0]),
      "buttons": "X record · Y recenter" if taken is None else "A keep · B drop",
      "ended": until,
    }
    page.show(rig.data.geom_xpos, rig.data.geom_xmat, anchor, status)
    due += PERIOD
    wait = due - time.perf_counter()
    if wait > 0:
      time.sleep(wait)
    elif wait < -0.1:
      due = time.perf_counter()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, default=Path("recordings/umi"))
  parser.add_argument("--port", type=int, default=8012)
  parser.add_argument("--mode", choices=("drop", "pile"), default="drop")
  parser.add_argument("--bricks", type=int, default=None)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--cut", type=float, default=1.0)
  parser.add_argument("--cert", type=Path, default=None)
  parser.add_argument("--key", type=Path, default=None)
  args = parser.parse_args()
  run(
    SortLego(mode=args.mode, bricks=args.bricks),
    args.out,
    args.port,
    args.cert,
    args.key,
    args.cut,
    args.seed,
  )


if __name__ == "__main__":
  main()
