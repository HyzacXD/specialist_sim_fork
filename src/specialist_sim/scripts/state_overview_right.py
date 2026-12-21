"""Write one-handed episodes as state layers with two cameras. It needs a GPU.

The right wrist is cam00, and the overview is cam02. The left wrist is left
out, and the left gripper is left out of both views.
``rrd_export_right`` keeps the right gripper's state from these files.

  uv run --extra dataset python -m specialist_sim.scripts.state_overview_right \\
    ~/recordings/NAME/*.npz --output-dir ~/dataset_sim
"""

import argparse
import math
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import mujoco
import numpy as np
import rerun as rr
from rerun.chunk import Chunk
from rerun.urdf import UrdfTree
from specialist_camera import MASK_RADIUS
from specialist_dataset import schema
from specialist_dataset.layer import clock, encode, hand_chunks, write_layer
from specialist_description import get_urdf_path

from specialist_sim import episode, rotation
from specialist_sim.arrays import Float64Array, Int64Array
from specialist_sim.camera.lens import Lens, Mei
from specialist_sim.camera.render import Renderer
from specialist_sim.camera.shutter import CAMERA_HZ
from specialist_sim.env import make
from specialist_sim.eval import revision
from specialist_sim.gripper import HANDS
from specialist_sim.take import SIDE
from specialist_sim.tasks.sort_to_random.task import OVERVIEW, OVERVIEW_FOV

# Pixels across a capture's decoded rear lens; --image-size divides it.
LENS_WIDTH = 2880
URDF = get_urdf_path("specialist_handheld")
# The overview stays on cam02, the slot ``rrd_export`` reads as overview.
OVERVIEW_SLOT = "cam02"


def _hide_left(model: mujoco.MjModel) -> None:
  """Leave the left gripper out of a trace. A transparent geom is not drawn."""
  for geom in range(model.ngeom):
    if model.geom(geom).name.startswith("left_gripper_"):
      model.geom_rgba[geom, 3] = 0.0


def exposures(
  offset: Float64Array, rows: int, f_row: float
) -> tuple[Float64Array, Int64Array, Int64Array]:
  """The frames lenses at ``offset`` frames expose inside ``rows`` rows: shutter
  times ``(lenses, m)``, shared label rows ``(m,)`` and capture rows ``(lenses, m)``."""
  frame = np.arange(math.ceil(rows / f_row * CAMERA_HZ) + 1)
  times = (frame + offset[:, None]) / CAMERA_HZ
  label = np.rint(frame / CAMERA_HZ * f_row).astype(np.int64)
  capture = np.rint(times * f_row).astype(np.int64)
  kept = ((times >= 0.0) & (capture < rows)).all(axis=0)
  return times[:, kept], label[kept], capture[:, kept]


def twist(state: Float64Array, f_row: float) -> tuple[Float64Array, Float64Array]:
  """Each hand's world-frame velocity and rotation rate at every row by central
  difference, one-sided at the two ends."""
  behind, ahead = np.clip(np.arange(len(state)) + [[-1], [1]], 0, len(state) - 1)
  span = ((ahead - behind) / f_row)[:, None, None]
  turn = rotation.multiply(
    state[ahead, :, 3:7], rotation.conjugate(state[behind, :, 3:7])
  )
  return (state[ahead, :, :3] - state[behind, :, :3]) / span, rotation.log(turn) / span


def _pinhole() -> Lens:
  """The desktop page's 55 degree view, x right, y down, z forward, no disc mask."""
  fy = 0.5 / float(np.tan(np.deg2rad(OVERVIEW_FOV) / 2.0))
  return Lens(
    params=Mei(fx=fy, fy=fy, cx=0.5, cy=0.5),
    pos=(0.0, 0.0, 0.0),
    quat=(1.0, 0.0, 0.0, 0.0),
    mask_radius=None,
  )


def _overview(
  meta: dict[str, Any],
  qpos: Float64Array,
  n: int,
  f_row: float,
  rng: np.random.Generator,
  width: int,
  supersample: int,
) -> list[Chunk]:
  """cam02's frames of the overview camera, one chunk a frame, and its pose."""
  env = make(meta, image_hands=())
  model = env.model
  _hide_left(model)
  site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, OVERVIEW)
  if site < 0:
    raise ValueError(f"the episode has no {OVERVIEW} camera; use sim-state for it")
  offset = np.array([float(rng.uniform(-0.5, 0.5))])
  shutter, label, capture = exposures(offset, n, f_row)
  data = mujoco.MjData(model)
  renderer = Renderer(model, [(site, _pinhole(), ())], width, supersample)
  blobs: list[bytes] = []
  for q in qpos[capture[0]]:
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    image, _bodies = renderer.render(
      data.geom_xpos[None],
      data.geom_xmat[None],
      data.site_xpos[None],
      data.site_xmat[None],
      [0],
    )
    blobs.append(encode(image[0, 0]))
  quat = np.asarray(model.site_quat[site], dtype=float)
  pose = Chunk.from_columns(
    schema.camera(OVERVIEW_SLOT),
    indexes=[],
    columns=rr.Transform3D.columns(
      translation=[[float(part) for part in model.site_pos[site]]],
      quaternion=[[float(quat[1]), float(quat[2]), float(quat[3]), float(quat[0])]],
      parent_frame=[schema.WORLD_FRAME],
      child_frame=[OVERVIEW_SLOT],
    ),
  )
  return [
    pose,
    *[
      Chunk.from_columns(
        schema.video(OVERVIEW_SLOT, SIDE),
        indexes=clock(shutter[0, i : i + 1], label[i : i + 1]),
        columns=[
          *rr.EncodedImage.columns(blob=[blob], media_type=["image/jpeg"]),
          *cast("Any", rr.AnyValues).columns(**{schema.CAPTURE_ROW: capture[0, i : i + 1]}),
        ],
      )
      for i, blob in enumerate(blobs)
    ],
  ]


def write(
  path: Path, dataset: Path, hands: tuple[str, ...], scale: int, supersample: int
) -> Path:
  """The right wrist and the overview camera, under ``dataset``."""
  recorded = episode.load(path)
  state, qpos, n = recorded.rows.state, recorded.rows.qpos, len(recorded.rows.state)
  described = make(recorded.meta)
  f_row = 1.0 / described.cfg.clock.row_dt
  rng = np.random.default_rng(zlib.crc32(recorded.name.encode()))
  offset = np.concatenate([[0.0], rng.uniform(-0.5, 0.5, len(hands) - 1)])
  shutter, label, capture = exposures(offset, n, f_row)
  lin_vel, ang_vel = twist(state, f_row)
  width = LENS_WIDTH // scale
  chunks = []
  for k, hand in enumerate(hands):
    slot, i = f"cam{k:02d}", HANDS.index(hand)
    rig = replace(described.cfg.lenses.get(hand, Lens()), mask_radius=MASK_RADIUS)
    env = make(
      recorded.meta,
      image_size=width,
      supersample=supersample,
      image_hands=(hand,),
      lenses={**described.cfg.lenses, hand: rig},
    )
    _hide_left(env.model)
    seen = env.hands[HANDS.index(hand)]
    env._renderer = Renderer(
      env.model,
      [(seen.lens_site, env._lenses[hand], seen.housing)],
      width,
      supersample,
    )
    blobs = [encode(env.trace(q[None])[0][0, 0]) for q in qpos[capture[k]]]
    q = state[:, i, [4, 5, 6, 3]]
    chunks += hand_chunks(
      hand,
      slot,
      UrdfTree.from_file_path(str(URDF), frame_prefix=f"{slot}_"),
      (shutter[k], label, capture[k]),
      blobs,
      np.arange(n),
      (
        np.arange(n) / f_row,
        state[:, i, :3],
        np.where(q[:, 3:] < 0.0, -q, q),
        lin_vel[:, i],
        ang_vel[:, i],
      ),
      state[:, i, 7],
      width,
    )
  chunks += _overview(recorded.meta, qpos, n, f_row, rng, width, supersample)
  account = {
    "config": schema.state_layer(scale, f_row),
    "f_row": f_row,
    "scale": scale,
    "mask_radius": MASK_RADIUS,
    "side": SIDE,
    "supersample": supersample,
    "task": recorded.meta["task"],
    "revision": revision(described),
  }
  out = schema.layer_rrd(dataset, schema.state_layer(scale, f_row), recorded.name)
  write_layer(out, recorded.name, account, chunks)
  return out


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("episodes", type=Path, nargs="+")
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--image-size", type=int, default=360)
  parser.add_argument("--supersample", type=int, default=8)
  args = parser.parse_args()
  hands = ("right",)
  scale = LENS_WIDTH // args.image_size
  for path in args.episodes:
    print(write(path, args.output_dir, hands, scale, args.supersample))


if __name__ == "__main__":
  main()
