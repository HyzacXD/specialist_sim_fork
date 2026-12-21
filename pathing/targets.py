"""Find the body or geom a stage names, in the room as it stands.

An ``object`` is a free body the task judges. An ``anchor`` is any other named
body, or, when no body matches, a named geom such as the pick-place tape.
Color is read off the most saturated geom on that body: red and blue are the
bricks and the bins.
"""

from dataclasses import dataclass, replace
from typing import Any

import mujoco
import numpy as np

from pathing.plan import Stage
from specialist_sim import rotation
from specialist_sim.env import Env

# A gripper's bodies are not places a stage can land.
_GRIPPERS = ("left_gripper", "right_gripper")


@dataclass(frozen=True)
class Marker:
  """One body or geom the player has locked onto."""

  kind: str
  """``body`` or ``geom``."""
  index: int
  """The model id."""
  pose: np.ndarray
  """Position then quaternion, ``(7,)``."""


def find(
  env: Env[Any],
  stage: Stage,
  hand_xy: np.ndarray,
  tried: set[tuple[str, int]],
  locked: Marker | None,
) -> Marker | None:
  """The marker ``stage`` picks, or ``None`` when nothing matches.

  ``same`` keeps ``locked`` and refreshes its pose. Anything already in
  ``tried`` is skipped, and so is a candidate inside a ``clear_of`` radius.
  ``nearest`` is the closest in the floor plane to ``hand_xy``. ``top`` is
  the highest candidate (the top of a pile first), nearest hand breaking ties.
  """
  if stage.select == "same":
    if locked is None:
      return None
    return Marker(locked.kind, locked.index, live_pose(env, locked))
  found = [
    item for item in _candidates(env, stage) if (item.kind, item.index) not in tried
  ]
  found = [item for item in found if _clear(env, item, stage)]
  if len(found) == 0:
    return None
  if stage.select == "first":
    return found[0]
  if stage.select == "top":
    return max(
      found,
      key=lambda item: (
        float(item.pose[2]),
        -float(np.linalg.norm(item.pose[:2] - hand_xy)),
      ),
    )
  return min(found, key=lambda item: float(np.linalg.norm(item.pose[:2] - hand_xy)))


def with_lock_color(env: Env[Any], stage: Stage, locked: Marker | None) -> Stage:
  """A stage whose color ``same`` is the color of the object already locked.

  That is how a later stage aims at the bin matching the brick this run picked
  up, without the plan naming red or blue ahead of time.
  """
  if stage.color != "same" or locked is None:
    return stage
  color = _marker_color(env, locked)
  if color is None:
    return stage
  return replace(stage, color=color)


def holding(env: Env[Any], hand: str, marker: Marker | None) -> bool:
  """Whether ``hand``'s pads are touching the body ``marker`` locked."""
  if marker is None or marker.kind != "body":
    return False
  return gripped(env).get(hand) == describe(env, marker)


def aloft(env: Env[Any], hand: str, marker: Marker | None, lift: float) -> bool:
  """Whether ``hand``'s pads hold the object ``marker`` locked at least ``lift``
  meters over where the episode laid it."""
  if not holding(env, hand, marker):
    return False
  assert marker is not None
  bodies = [int(body) for body in env._object_bodies]
  if marker.index not in bodies:
    return False
  slot = bodies.index(marker.index)
  objects = env.objects()
  return float(objects.poses[0, slot, 2] - objects.laid[0, slot, 2]) >= lift


def gripped(env: Env[Any]) -> dict[str, str]:
  """The object each hand's pads are touching, keyed by ``left`` or ``right``."""
  if int(np.asarray(env.sim.ncon).reshape(-1)[0]) == 0:
    return {}
  one, other = env.sim.get_data(0, env._scratch).contact.geom.T
  found: dict[str, str] = {}
  objects = [int(body) for body in env._object_bodies]
  pairs = list(zip(one, other, strict=True)) + list(zip(other, one, strict=True))
  for pad, geom in pairs:
    if not bool(env._pad[int(pad)]):
      continue
    slot = int(env._object_of[int(geom)])
    if slot < 0:
      continue
    body_name = env.model.body(int(env.model.geom_bodyid[int(pad)])).name
    if body_name.startswith("left_"):
      hand = "left"
    elif body_name.startswith("right_"):
      hand = "right"
    else:
      continue
    if hand in found:
      continue
    found[hand] = describe(env, Marker("body", objects[slot], np.zeros(7)))
  return found


def describe(env: Env[Any], marker: Marker) -> str:
  """``brick_0 (red)``, the name of what ``marker`` locked, with its color."""
  if marker.kind == "geom":
    name = env.model.geom(marker.index).name
    rgb = np.asarray(env.model.geom_rgba[marker.index, :3], np.float64)
  else:
    name = env.model.body(marker.index).name
    rgb = _body_rgb(env.model, marker.index)
  color = color_of(rgb)
  if color is None:
    return name
  return f"{name} ({color})"


def live_pose(env: Env[Any], marker: Marker) -> np.ndarray:
  """``marker`` as the room stands now, ``(7,)``."""
  if marker.kind == "geom":
    mat = env.sim.geom_xmat[0, marker.index].reshape(3, 3)
    return np.concatenate(
      [
        env.sim.geom_xpos[0, marker.index],
        rotation.from_matrix(np.ascontiguousarray(mat)),
      ]
    )
  bodies = [int(body) for body in env._object_bodies]
  if marker.index in bodies:
    return np.array(env.objects().poses[0, bodies.index(marker.index)], np.float64)
  return np.concatenate([env.sim.xpos[0, marker.index], env.sim.xquat[0, marker.index]])


def is_object(env: Env[Any], marker: Marker) -> bool:
  """Whether ``marker`` is one of the task's free objects."""
  return marker.kind == "body" and marker.index in {
    int(body) for body in env._object_bodies
  }


def catalog(env: Env[Any]) -> list[dict[str, object]]:
  """Named bodies and leftover geoms, so the editor can show what a seed contains."""
  rows: list[dict[str, object]] = []
  objects = {int(body) for body in env._object_bodies}
  poses = env.objects().poses[0]
  slots = {int(body): poses[slot] for slot, body in enumerate(env._object_bodies)}
  for body in range(env.model.nbody):
    name = env.model.body(body).name
    if name == "" or name == "world" or name.startswith(_GRIPPERS):
      continue
    pose = (
      slots[body]
      if body in slots
      else np.concatenate([env.sim.xpos[0, body], env.sim.xquat[0, body]])
    )
    rows.append(
      {
        "name": name,
        "kind": "object" if body in objects else "anchor",
        "color": color_of(_body_rgb(env.model, body)),
        "x": round(float(pose[0]), 4),
        "y": round(float(pose[1]), 4),
        "z": round(float(pose[2]), 4),
      }
    )
  known = {str(row["name"]) for row in rows}
  for geom in range(env.model.ngeom):
    name = env.model.geom(geom).name
    if (
      name == ""
      or name.startswith(_GRIPPERS)
      or any(name.startswith(prefix) for prefix in known)
    ):
      continue
    pos = env.sim.geom_xpos[0, geom]
    rows.append(
      {
        "name": name,
        "kind": "geom",
        "color": color_of(np.asarray(env.model.geom_rgba[geom, :3], np.float64)),
        "x": round(float(pos[0]), 4),
        "y": round(float(pos[1]), 4),
        "z": round(float(pos[2]), 4),
      }
    )
  return rows


def top_half(env: Env[Any], marker: Marker, pose: np.ndarray) -> float:
  """How far above ``pose``'s origin the marker's collision geoms reach.

  ``pose`` is the marker at ``(7,)``. A box geom contributes its center's
  height over the origin plus its half sizes turned by its world turn, so a
  brick flat reaches half its height over its middle and on its side half
  its width: which face is up sets the reach. Falls back to every geom of
  the body when none is a colliding box.
  """
  if marker.kind == "geom":
    geoms = [marker.index]
  else:
    geoms = [
      int(geom)
      for geom in np.flatnonzero(env.model.geom_bodyid == marker.index)
      if int(env.model.geom_contype[int(geom)]) != 0
    ]
    if len(geoms) == 0:
      geoms = [
        int(geom) for geom in np.flatnonzero(env.model.geom_bodyid == marker.index)
      ]
  boxes = [
    geom for geom in geoms if int(env.model.geom_type[geom]) == int(mujoco.mjtGeom.mjGEOM_BOX)
  ]
  if len(boxes) > 0:
    geoms = boxes
  body = rotation.to_matrix(np.asarray(pose[3:7], np.float64))
  top = 0.0
  for geom in geoms:
    turned = body @ rotation.to_matrix(np.asarray(env.model.geom_quat[geom], np.float64))
    centre = body @ np.asarray(env.model.geom_pos[geom], np.float64)
    half = np.asarray(env.model.geom_size[geom], np.float64)
    reach = float(centre[2] + np.abs(turned[2, :]) @ half)
    top = max(top, reach)
  return float(top)


def marker_color(env: Env[Any], marker: Marker) -> str | None:
  """``red`` or ``blue`` for ``marker``, or ``None``."""
  return _marker_color(env, marker)


def _marker_color(env: Env[Any], marker: Marker) -> str | None:
  """``red`` or ``blue`` for ``marker``, when its geoms read as one of those."""
  if marker.kind == "geom":
    rgb = np.asarray(env.model.geom_rgba[marker.index, :3], np.float64)
  else:
    rgb = _body_rgb(env.model, marker.index)
  return color_of(rgb)


def color_of(rgb: np.ndarray | None) -> str | None:
  """``red`` or ``blue`` when ``rgb`` reads as one of those, else ``None``."""
  if rgb is None:
    return None
  red, green, blue = (float(channel) for channel in rgb[:3])
  if red > 0.45 and red > green + 0.25 and red > blue + 0.25:
    return "red"
  if blue > 0.45 and blue > red + 0.2 and blue > green + 0.15:
    return "blue"
  return None


def _candidates(env: Env[Any], stage: Stage) -> list[Marker]:
  if stage.kind == "object":
    return _objects(env, stage)
  bodies = _anchors(env, stage)
  if len(bodies) > 0:
    return bodies
  return _geoms(env, stage)


def _objects(env: Env[Any], stage: Stage) -> list[Marker]:
  poses = env.objects().poses[0]
  found = []
  for slot, body in enumerate(env._object_bodies):
    body = int(body)
    if not _named(env.model.body(body).name, stage.target):
      continue
    if not _colored(color_of(_body_rgb(env.model, body)), stage.color):
      continue
    found.append(Marker("body", body, np.array(poses[slot], np.float64)))
  return found


def _anchors(env: Env[Any], stage: Stage) -> list[Marker]:
  found = []
  for body in range(env.model.nbody):
    name = env.model.body(body).name
    if name == "" or name == "world" or name.startswith(_GRIPPERS):
      continue
    if not _named(name, stage.target):
      continue
    if not _colored(color_of(_body_rgb(env.model, body)), stage.color):
      continue
    pose = np.concatenate([env.sim.xpos[0, body], env.sim.xquat[0, body]])
    found.append(Marker("body", body, pose))
  return found


def _geoms(env: Env[Any], stage: Stage) -> list[Marker]:
  found = []
  for geom in range(env.model.ngeom):
    name = env.model.geom(geom).name
    if name == "" or name.startswith(_GRIPPERS) or not _named(name, stage.target):
      continue
    rgb = np.asarray(env.model.geom_rgba[geom, :3], np.float64)
    if not _colored(color_of(rgb), stage.color):
      continue
    mat = env.sim.geom_xmat[0, geom].reshape(3, 3)
    pose = np.concatenate(
      [env.sim.geom_xpos[0, geom], rotation.from_matrix(np.ascontiguousarray(mat))]
    )
    found.append(Marker("geom", geom, pose))
  return found


def _clear(env: Env[Any], marker: Marker, stage: Stage) -> bool:
  for item in stage.clear_of:
    place = _by_name(env, item.name)
    if place is None:
      continue
    if float(np.linalg.norm(marker.pose[:2] - place[:2])) < item.radius:
      return False
  return True


def _by_name(env: Env[Any], name: str) -> np.ndarray | None:
  """The floor position of the body or geom ``name`` equals, ``(2,)``."""
  for body in range(env.model.nbody):
    if env.model.body(body).name == name:
      return np.array(env.sim.xpos[0, body, :2], np.float64)
  for geom in range(env.model.ngeom):
    if env.model.geom(geom).name == name:
      return np.array(env.sim.geom_xpos[0, geom, :2], np.float64)
  return None


def _body_rgb(model: mujoco.MjModel, body: int) -> np.ndarray | None:
  geoms = np.flatnonzero(model.geom_bodyid == body)
  if len(geoms) == 0:
    return None
  rgba = np.asarray(model.geom_rgba[geoms, :3], np.float64)
  score = rgba.max(axis=1) - rgba.min(axis=1)
  return rgba[int(np.argmax(score))]


def _named(name: str, target: str) -> bool:
  """Whether ``name`` contains ``target``. An empty ``target`` matches every name."""
  return target == "" or target in name


def _colored(found: str | None, wanted: str | None) -> bool:
  return wanted is None or found == wanted
