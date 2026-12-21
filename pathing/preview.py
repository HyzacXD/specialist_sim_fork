"""The room and the planted stages, for the editor's 3D view.

Geoms are packed the way the desktop page packs them: boxes by their half
sizes, meshes as base64 float32 vertices and uint32 faces, poses as one
base64 float32 array of ``(n, 7)`` position then quaternion. A marker is where
a stage plants the fingertips, plus the target pose the drag math inverts.
"""

import base64
import dataclasses
from typing import Any

import mujoco
import numpy as np

from pathing.plan import (
  Plan,
  aims,
  blend,
  goal_of,
  hand_order,
  heading,
  jaw_yaw,
  min_jerk,
  settle,
  travel_time,
)
from pathing.targets import catalog, describe, find, top_half, with_lock_color
from pathing.tasks import score_line
from specialist_sim import rotation
from specialist_sim.env import Env
from specialist_sim.gripper import DRAWN, HANDS, OPEN, SHUT, states


def preview(env: Env[Any], plan: Plan, reach: float, seed: int = 0) -> dict[str, Any]:
  """The current room, the bodies a stage can name, and one marker per stage."""
  geoms, poses = _geoms(env)
  verdict = env.task.judge(env.objects())
  counts = {key: int(value[0]) for key, value in verdict.counts.items()}
  progress = float(np.asarray(verdict.progress)[0])
  return {
    "reach": round(float(reach), 4),
    "focus": [round(float(value), 4) for value in env.task.focus],
    "geoms": geoms,
    "poses": _pack(poses),
    "bodies": catalog(env),
    "markers": _markers(env, plan, reach, seed),
    "score": score_line(counts, progress),
    "counts": counts,
    "realized": _realized(env.task),
    "schedule": _times(env, plan, reach, seed),
  }


def _seated(env: Env[Any], stage: Any, marker: Any) -> Any:
  """``stage`` with a ``seat`` read from the marker's top face, as the player seats it."""
  if stage.seat is None or marker is None:
    return stage
  return dataclasses.replace(
    stage, z=top_half(env, marker, np.asarray(marker.pose, np.float64)) + stage.seat
  )


def _markers(
  env: Env[Any], plan: Plan, reach: float, seed: int
) -> list[dict[str, Any]]:
  """Where each stage plants the fingertips, walking locks the way the player does.

  One pass of a repeating run. The offsets are the same on the next object.
  """
  posed = np.asarray(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
  hand_xy = {name: np.array(posed[HANDS.index(name), :2], np.float64) for name in HANDS}
  rows: list[dict[str, Any]] = []
  for run_i, run in enumerate(plan.runs):
    locked = None
    xy = np.array(hand_xy[run.hand], np.float64)
    for stage_i, stage in enumerate(run.stages):
      home = posed[HANDS.index(run.hand)]
      marker = (
        find(env, with_lock_color(env, stage, locked), xy, set(), locked)
        if aims(stage)
        else None
      )
      row: dict[str, Any] = {
        "run": run_i,
        "stage": stage_i,
        "name": stage.name,
        "hand": run.hand,
        "frame": stage.frame,
      }
      if marker is None and stage.frame == "target":
        row["missing"] = True
        rows.append(row)
        continue
      if marker is not None and stage.select != "same":
        locked = marker
      target = None if marker is None else np.array(marker.pose, np.float64)
      goal = goal_of(_seated(env, stage, marker), target, reach, None, home)
      drawn = settle(stage, plan, seed, run_i, stage_i)
      sampled = goal_of(_seated(env, drawn, marker), target, reach, None, home)
      if stage.frame == "target" and target is not None:
        pose = target
      else:
        pose = np.concatenate([goal[:3], goal[3:7]])
      lock = "start" if stage.frame == "home" else "world"
      if marker is not None:
        lock = describe(env, marker)
      row.update(
        {
          "missing": False,
          "lock": lock,
          "label": stage.frame == "target" and stage.select != "same",
          "world": [round(float(value), 4) for value in goal[:3]],
          "target": [round(float(value), 4) for value in pose[:3]],
          "targetYaw": round(float(heading(pose[3:7])), 5),
          "yaw": stage.yaw,
          "yawOffset": float(stage.yaw_offset),
          "opening": stage.opening,
          "varied": _spread(stage),
          "drawn": [
            round(float(drawn.x), 4),
            round(float(drawn.y), 4),
            round(float(drawn.z), 4),
            round(float(drawn.yaw_offset), 2),
          ],
          "sample": [round(float(value), 4) for value in sampled[:3]],
        }
      )
      rows.append(row)
      xy = np.array(goal[:2], np.float64)
    hand_xy[run.hand] = xy
  return rows


class _Span:
  """One stage's move, from ``t0``, then a hold at ``goal``."""

  def __init__(
    self, t0: float, travel: float, hold: float, start: np.ndarray, goal: np.ndarray
  ) -> None:
    self.t0 = t0
    self.travel = travel
    self.hold = hold
    self.start = start
    self.goal = goal

  def end(self) -> float:
    return self.t0 + self.travel + self.hold


def _times(env: Env[Any], plan: Plan, reach: float, seed: int) -> list[dict[str, Any]]:
  """When each run starts and when its stages finish, in seconds.

  The same walk as the markers: a run keeps the body it locks, and the hand
  moves from its pose at the run's start. A later start samples that motion,
  so a run that begins early has less left to travel. One pass of a repeat.
  """
  posed = np.asarray(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
  rate = abs(float(OPEN) - float(SHUT)) / max(float(plan.grip_time), 1e-6)
  spans: dict[str, list[_Span]] = {hand: [] for hand in HANDS}
  rows: list[dict[str, Any]] = []
  for hand in HANDS:
    home = np.array(posed[HANDS.index(hand)], np.float64)
    for run_i in hand_order(plan, hand):
      run = plan.runs[run_i]
      begin = _free(spans[hand]) if run.start is None else float(run.start)
      pose = _pose_at(spans[hand], home, begin, plan.motion)
      locked = None
      clock = begin
      for stage_i, stage in enumerate(run.stages):
        marker = (
          find(env, with_lock_color(env, stage, locked), pose[:2], set(), locked)
          if aims(stage)
          else None
        )
        if marker is None and stage.frame == "target":
          break
        if marker is not None and stage.select != "same":
          locked = marker
        target = None if marker is None else np.array(marker.pose, np.float64)
        goal = goal_of(
          _seated(env, settle(stage, plan, seed, run_i, stage_i), marker),
          target,
          reach,
          jaw_yaw(pose[3:7]),
          home,
        )
        travel = travel_time(pose, goal, plan.speed, plan.turn, rate)
        spans[hand].append(_Span(clock, travel, plan.hold, pose, goal))
        clock += travel + plan.hold
        pose = goal
      rows.append(
        {
          "run": run_i,
          "hand": hand,
          "start": round(begin, 3),
          "end": round(clock, 3),
        }
      )
  rows.sort(key=lambda row: int(row["run"]))
  return rows


def _spread(stage: Any) -> bool:
  """Whether ``stage`` draws x, y, z, or yaw instead of using the number as written."""
  return any(
    (
      stage.x_half,
      stage.y_half,
      stage.z_half,
      stage.yaw_half,
      stage.x_name,
      stage.y_name,
      stage.z_name,
      stage.yaw_name,
    )
  )


def _free(spans: list[_Span]) -> float:
  """When this hand finishes the runs already timed."""
  if len(spans) == 0:
    return 0.0
  return spans[-1].end()


def _pose_at(
  spans: list[_Span], home: np.ndarray, clock: float, motion: str
) -> np.ndarray:
  """Where the hand is at ``clock``, from the stages timed so far."""
  pose = np.array(home, np.float64)
  for span in spans:
    if clock >= span.end() - 1e-9:
      pose = span.goal
      continue
    if clock <= span.t0:
      return pose
    if clock >= span.t0 + span.travel:
      return np.array(span.goal, np.float64)
    fraction = 0.0 if span.travel < 1e-8 else (clock - span.t0) / span.travel
    if motion == "ease":
      fraction = min_jerk(fraction)
    return blend(span.start, span.goal, fraction)
  return pose


def geom_poses(env: Env[Any]) -> np.ndarray:
  """The drawn geoms' poses, ``(n, 7)`` float32, in the same order as a preview."""
  poses = [_pose(env, geom) for geom in _drawn(env)]
  if len(poses) == 0:
    return np.zeros((0, 7), np.float32)
  return np.asarray(poses, np.float32)


def _realized(task: Any) -> dict[str, Any]:
  """The knobs this seed actually used, after it redrew the bins."""
  raw: dict[str, Any] = {}
  for item in dataclasses.fields(task):
    if item.name == "pinned":
      continue
    value = getattr(task, item.name)
    if isinstance(value, float):
      value = round(value, 4)
    raw[item.name] = value
  return raw


def _drawn(env: Env[Any]) -> list[int]:
  """Geom ids the desktop view draws, boxes and meshes, fasteners left out."""
  model = env.model
  rgba = _colors(model)
  found = []
  for geom in range(model.ngeom):
    name = model.geom(geom).name
    if model.geom_group[geom] != DRAWN or rgba[geom, 3] < 0.5:
      continue
    if "screw" in name or "hex_nut" in name:
      continue
    kind = int(model.geom_type[geom])
    if kind in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH):
      found.append(geom)
  return found


def _pose(env: Env[Any], geom: int) -> np.ndarray:
  mat = env.sim.geom_xmat[0, geom].reshape(3, 3)
  return np.concatenate(
    [
      env.sim.geom_xpos[0, geom],
      rotation.from_matrix(np.ascontiguousarray(mat)),
    ]
  )


def _geoms(env: Env[Any]) -> tuple[list[dict[str, Any]], np.ndarray]:
  model = env.model
  geoms: list[dict[str, Any]] = []
  poses = []
  rgba = _colors(model)
  for geom in _drawn(env):
    kind = int(model.geom_type[geom])
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
      geoms.append(
        {
          "kind": "box",
          "size": np.asarray(model.geom_size[geom], np.float64).tolist(),
          "color": rgba[geom, :3].tolist(),
        }
      )
    elif kind == mujoco.mjtGeom.mjGEOM_MESH:
      mesh = int(model.geom_dataid[geom])
      start = int(model.mesh_vertadr[mesh])
      count = int(model.mesh_vertnum[mesh])
      face_at = int(model.mesh_faceadr[mesh])
      face_n = int(model.mesh_facenum[mesh])
      vertices = np.asarray(model.mesh_vert[start : start + count], np.float32)
      faces = np.asarray(model.mesh_face[face_at : face_at + face_n], np.uint32).ravel()
      geoms.append(
        {
          "kind": "mesh",
          "vertices": _pack(vertices),
          "faces": _pack(faces),
          "color": rgba[geom, :3].tolist(),
        }
      )
    else:
      continue
    poses.append(_pose(env, geom))
  stacked = np.asarray(poses, np.float32) if poses else np.zeros((0, 7), np.float32)
  return geoms, stacked


def _colors(model: mujoco.MjModel) -> np.ndarray:
  """Every geom's color, ``(ngeom, 4)``. A default rgba inherits its material."""
  out = np.array(model.geom_rgba, np.float32)
  material = model.geom_matid
  inherits = (material >= 0) & np.all(out == np.array([0.5, 0.5, 0.5, 1.0]), axis=1)
  out[inherits] = model.mat_rgba[material[inherits]]
  return out


def _pack(array: np.ndarray) -> str:
  return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode()
