"""Write c.py's UMI episodes as the state layers sim-state writes, each hand's
frames traced from the GoPro on its UMI gripper. It needs a GPU.

An episode holds no video. Like sim-state, this stands the recorded room again
row by row from ``qpos``, bricks and grippers both, and ray-traces the frames a lens on that gripper would have caught.

  uv run --all-extras python umi_sim/c_rec.py ~/recordings/umi/*.npz --output-dir ~/dataset_umi

``--lens x3`` (the default) puts the specialist's rear lens, its fisheye and its
disc, where the GoPro is, so the frames match what the policy was trained on
except for where the camera sits. ``--lens gopro`` traces UMI's own GoPro
calibration instead, the middle square of its 2.7K frame.
"""

import argparse
import hashlib
import importlib
import inspect
import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import c
import mujoco
import numpy as np
from rerun.chunk import Chunk
from rerun.urdf import UrdfTree
from specialist_camera import MASK_RADIUS
from specialist_dataset import schema
from specialist_dataset.layer import (
  FINGER_JOINTS,
  clock,
  encode,
  hand_chunks,
  write_layer,
)

from specialist_sim import episode
from specialist_sim.arrays import Float64Array, UInt8Array
from specialist_sim.camera.lens import Lens, Rays
from specialist_sim.camera.render import Renderer
from specialist_sim.gripper import HANDS
from specialist_sim.scripts.state import LENS_WIDTH, exposures, twist
from specialist_sim.take import SIDE

HERE = Path(__file__).resolve().parent
URDF = HERE / "umi_gripper" / "umi_gripper.urdf"
# Scenes traced per launch batch.
BATCH = 32

# UMI's GoPro 9 with the Max Lens Mod at 2.7K 4:3, a Kannala-Brandt fisheye,
# from universal_manipulation_interface's gopro_intrinsics_2_7k.json.
GOPRO_SIZE = (2704, 2028)
GOPRO_F = 796.8544625226342
GOPRO_ASPECT = 1.0029788958491257
GOPRO_C = (1354.4265245977356, 1011.4847310011687)
GOPRO_K = (
  -0.02196117964405394,
  -0.018959717016668237,
  0.001693880829392453,
  -0.00016807228608000285,
)


@dataclass(frozen=True)
class GoPro(Lens):
  """UMI's GoPro: the middle square of its frame, the Kannala-Brandt model
  unprojected by Newton's method. ``mask_radius`` keeps a disc as ``Lens`` does."""

  def rays(self, size: int, supersample: int = 1) -> Rays:
    fine = size * supersample
    rows, cols = np.indices((fine, fine))
    points = np.stack([cols.ravel(), rows.ravel()], axis=1) + 0.5
    width, height = GOPRO_SIZE
    u = (width - height) / 2.0 + points[:, 0] / fine * height
    v = points[:, 1] / fine * height
    x = (u - GOPRO_C[0]) / GOPRO_F
    y = (v - GOPRO_C[1]) / (GOPRO_F * GOPRO_ASPECT)
    distorted = np.hypot(x, y)
    theta = distorted.copy()
    k1, k2, k3, k4 = GOPRO_K
    for _ in range(20):
      t2 = theta * theta
      f = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - distorted
      slope = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
      theta = theta - f / slope
    t2 = theta * theta
    residual = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - distorted
    valid = (np.abs(residual) < 1e-6) & (theta >= 0.0) & (theta < np.pi) & (slope > 0)
    scale = np.where(
      distorted > 1e-12, np.sin(theta) / np.maximum(distorted, 1e-12), 1.0
    )
    bearings = np.stack([x * scale, y * scale, np.cos(theta)], axis=1)
    pixels = points // supersample
    if self.mask_radius is not None:
      valid &= (
        np.linalg.norm(pixels + 0.5 - size / 2.0, axis=1) <= self.mask_radius * size
      )
    return Rays(
      bearings=np.asarray(bearings[valid], np.float32),
      pixel=(pixels[valid] @ [1, size]).astype(np.int32),
    )


def lens(kind: str) -> Lens:
  """The lens ``kind`` names, seated where the GoPro is on the UMI base."""
  seat = {"pos": c.GOPRO, "quat": (1.0, 0.0, 0.0, 0.0), "mask_radius": MASK_RADIUS}
  return GoPro(**seat) if kind == "gopro" else Lens(**seat)


def rig(meta: dict[str, Any]) -> c.Rig:
  """The room ``meta`` was recorded in."""
  module, name = meta["task"].split(":")
  task = getattr(importlib.import_module(module), name)(**meta["fields"])
  return c.Rig(task)


def housing(model: mujoco.MjModel, hand: str) -> list[int]:
  """The geoms of ``hand``'s GoPro, which its own lens looks out of."""
  mesh = model.mesh(f"{hand}_gopro").id
  return [
    g
    for g in range(model.ngeom)
    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[g] == mesh
  ]


def trace(room: c.Rig, renderer: Renderer, qpos: Float64Array) -> UInt8Array:
  """The renderer's one view of the room at each of ``qpos``, ``(m, size, size,
  3)``. The grippers ride free joints, so ``qpos`` places them too."""
  model, data = room.model, mujoco.MjData(room.model)
  frames = []
  for start in range(0, len(qpos), BATCH):
    batch = range(start, min(start + BATCH, len(qpos)))
    poses = [
      np.empty((len(batch), n, k))
      for n, k in (
        (model.ngeom, 3),
        (model.ngeom, 9),
        (model.nsite, 3),
        (model.nsite, 9),
      )
    ]
    for k, row in enumerate(batch):
      data.qpos[:] = qpos[row]
      mujoco.mj_kinematics(model, data)
      for into, value in zip(
        poses,
        (data.geom_xpos, data.geom_xmat, data.site_xpos, data.site_xmat),
        strict=True,
      ):
        into[k] = value
    frames.append(renderer.render(*poses, [0])[0][:, 0])
  return np.concatenate(frames)


def finger_chunks(
  hand: str, tree: UrdfTree, t: Float64Array, jaws: Float64Array
) -> list[Chunk]:
  """Each finger's joint edge from its slide, ``(n, 2)`` metres, left then right."""
  joints = {joint.name: joint for joint in tree.joints()}
  index = clock(t, np.arange(len(t)))
  return [
    Chunk.from_columns(
      schema.state_finger(hand, name),
      indexes=index,
      columns=joints[name].compute_transform_columns(jaws[:, k].tolist(), clamp=False),
    )
    for k, name in enumerate(FINGER_JOINTS)
  ]


def revision(model: mujoco.MjModel, meta: dict[str, Any], kind: str) -> str:
  """A hash of what decides the frames: the model's numbers, the episode's meta,
  the lens, this script and c.py, and MuJoCo."""
  digest = hashlib.sha256(kind.encode())
  for name in sorted(dir(model)):
    value = getattr(model, name)
    if isinstance(value, np.ndarray) and not name.endswith("_pathadr"):
      digest.update(name.encode())
      digest.update(np.ascontiguousarray(value).tobytes())
  digest.update(json.dumps(meta, sort_keys=True).encode())
  for module in (c, inspect.getmodule(revision)):
    digest.update(inspect.getsource(module).encode())
  digest.update(URDF.read_bytes())
  digest.update(mujoco.__version__.encode())
  return digest.hexdigest()[:12]


def write(
  path: Path,
  dataset: Path,
  hands: tuple[str, ...],
  scale: int,
  supersample: int,
  kind: str,
) -> Path:
  """The state layer of ``hands`` the episode at ``path`` makes under ``dataset``."""
  recorded = episode.load(path)
  if recorded.meta.get("gripper") != "umi":
    raise ValueError(f"{path} was not recorded by c.py; use sim-state for it")
  state, qpos, n = recorded.rows.state, recorded.rows.qpos, len(recorded.rows.state)
  room = rig(recorded.meta)
  if room.model.nq != qpos.shape[1]:
    raise ValueError(
      f"{path} holds {qpos.shape[1]} positions, the room {room.model.nq}"
    )
  f_row = 1.0 / c.PERIOD
  rng = np.random.default_rng(zlib.crc32(recorded.name.encode()))
  offset = np.concatenate([[0.0], rng.uniform(-0.5, 0.5, len(hands) - 1)])
  shutter, label, capture = exposures(offset, n, f_row)
  lin_vel, ang_vel = twist(state, f_row)
  width = LENS_WIDTH // scale
  t = np.arange(n) / f_row
  chunks = []
  for k, hand in enumerate(hands):
    slot, i = f"cam{k:02d}", HANDS.index(hand)
    site = room.model.site(f"{hand}_gopro").id
    renderer = Renderer(
      room.model, [(site, lens(kind), housing(room.model, hand))], width, supersample
    )
    blobs = [encode(frame) for frame in trace(room, renderer, qpos[capture[k]])]
    tree = UrdfTree.from_file_path(str(URDF), frame_prefix=f"{slot}_")
    q = state[:, i, [4, 5, 6, 3]]
    fingers = {schema.state_finger(hand, name) for name in FINGER_JOINTS}
    chunks += [
      chunk
      for chunk in hand_chunks(
        hand,
        slot,
        tree,
        (shutter[k], label, capture[k]),
        blobs,
        np.arange(n),
        (
          t,
          state[:, i, :3],
          np.where(q[:, 3:] < 0.0, -q, q),
          lin_vel[:, i],
          ang_vel[:, i],
        ),
        state[:, i, 7],
        width,
      )
      if chunk.entity_path.strip("/") not in fingers
    ]
    chunks += finger_chunks(hand, tree, t, qpos[:, room._fingers[hand]])
  account = {
    "config": schema.state_layer(scale, f_row),
    "f_row": f_row,
    "scale": scale,
    "mask_radius": MASK_RADIUS,
    "side": SIDE,
    "supersample": supersample,
    "task": recorded.meta["task"],
    "revision": revision(room.model, recorded.meta, kind),
    "gripper": "umi",
    "lens": kind,
  }
  out = schema.layer_rrd(dataset, schema.state_layer(scale, f_row), recorded.name)
  write_layer(out, recorded.name, account, chunks)
  return out


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("episodes", type=Path, nargs="+")
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--hands", choices=("left", "right", "both"), default="right")
  parser.add_argument("--image-size", type=int, default=360)
  parser.add_argument("--supersample", type=int, default=8)
  parser.add_argument("--lens", choices=("x3", "gopro"), default="x3")
  args = parser.parse_args()
  hands = HANDS if args.hands == "both" else (args.hands,)
  scale = LENS_WIDTH // args.image_size
  for path in args.episodes:
    print(write(path, args.output_dir, hands, scale, args.supersample, args.lens))


if __name__ == "__main__":
  main()
