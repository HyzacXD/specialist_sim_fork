"""Compare dataset images vs live-rendered eval images at the same pose.

Replays episode 0's recorded actions in the eval env, captures the live
wrist image + hand state around frame 1000, and compares against the
dataset frame (pixel diff, best-shift via phase correlation, hand pose
alignment). A systematic image gap would miscalibrate visual servoing.

Usage (repo root, lerobot venv):
  PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.image_gap_check
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from top1_moe_act import bridge

bridge()

from specialist_sim.embodiment import Floating
from specialist_sim.env import Cfg, Env
from specialist_sim.scripts.eval import _Overview, _build_task, _clock

ROOT = Path("lerobotdata/sortpile_rightov")
SEED = 1772266559
EPISODE = 0
FRAME = 1000


def _col(table, name):
  c = table.column(name).combine_chunks()
  return np.asarray(c.flatten()).reshape(len(c), -1) if hasattr(c, "flatten") else np.asarray(c).reshape(-1, 1)


def shift_estimate(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
  """Integer pixel shift of b relative to a maximising correlation (via FFT)."""
  fa = np.fft.rfft2(a - a.mean())
  fb = np.fft.rfft2(b - b.mean())
  corr = np.fft.irfft2(fa * np.conj(fb), s=a.shape)
  dy, dx = np.unravel_index(np.argmax(corr), corr.shape)
  if dy > a.shape[0] // 2:
    dy -= a.shape[0]
  if dx > a.shape[1] // 2:
    dx -= a.shape[1]
  return int(dy), int(dx)


def main() -> None:
  from lerobot.datasets.lerobot_dataset import LeRobotDataset

  ds = LeRobotDataset("local/sortpile_rightov", root=ROOT)
  first = int(ds.meta.episodes[EPISODE]["dataset_from_index"])
  item = ds[first + FRAME]
  ds_wrist = (item["observation.images.right"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
  ds_over = (item["observation.images.overview"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
  ds_state = item["observation.state"].numpy()
  print(f"dataset frame {FRAME}: state xyz={ds_state[:3].round(3)} wrist mean={ds_wrist.mean():.1f}")

  files = sorted((ROOT / "data").glob("chunk-*/file-*.parquet"))
  table = pa.concat_tables(pq.read_table(p, columns=["episode_index", "action"]) for p in files)
  ep_col = _col(table, "episode_index").reshape(-1)
  actions = _col(table, "action").astype(np.float64)
  rows = np.flatnonzero(ep_col == EPISODE)

  task = _build_task("sort_pile", None, None)
  env = Env(task, Cfg(clock=_clock(30.0, 1), embodiment=Floating, driven=("right",),
                        image_hands=("right",), image_size=360, supersample=2,
                        camera_latency=0.0, autoreset=False))
  overview = _Overview(360, 2)
  env.reset([SEED])
  captures = {}
  for step in range(FRAME + 3):
    obs, _info = env.step(actions[rows[step]][None, None, :].astype(np.float64))
    if step in (FRAME - 1, FRAME, FRAME + 1):
      # hand state at capture: last row of observation.state
      hand = np.asarray(obs.state[0, -1, 0], dtype=np.float64)
      captures[step] = (
        np.asarray(obs.image[0, 0]).copy(),
        overview.frame(env)[0].copy(),
        hand,
      )
      print(f"live step {step}: hand xyz={hand[:3].round(3)} (dataset {ds_state[:3].round(3)}) "
            f"xyz_diff_mm={np.linalg.norm(hand[:3]-ds_state[:3])*1000:.1f}")
  for step, (wrist, over, _hand) in captures.items():
    for name, live, ref in (("wrist", wrist, ds_wrist), ("overview", over, ds_over)):
      diff = np.abs(live.astype(np.float64) - ref.astype(np.float64)).mean()
      dy, dx = shift_estimate(
        live[..., 0].astype(np.float64), ref[..., 0].astype(np.float64)
      )
      print(f"step {step} {name}: mean_abs_diff={diff:.2f} best_shift_dy_dx=({dy},{dx})")
  Path("top1_moe_act/modelv3/diag_gap").mkdir(parents=True, exist_ok=True)
  from PIL import Image

  Image.fromarray(ds_wrist).save("top1_moe_act/modelv3/diag_gap/dataset_wrist.png")
  Image.fromarray(captures[FRAME][0]).save("top1_moe_act/modelv3/diag_gap/live_wrist.png")
  Image.fromarray(ds_over).save("top1_moe_act/modelv3/diag_gap/dataset_overview.png")
  Image.fromarray(captures[FRAME][1]).save("top1_moe_act/modelv3/diag_gap/live_overview.png")
  print("saved comparison pngs to top1_moe_act/modelv3/diag_gap/")


if __name__ == "__main__":
  main()
