"""Open-loop replay: execute one dataset episode's recorded actions in the
eval env plumbing and report the sort outcome. If this sorts 10/10, action
semantics / env / reset plumbing are correct and policy failure is a
learning/precision problem. Run with the SIM venv (.venv, has mujoco+pyarrow):

  PYTHONPATH=.:src .venv/bin/python -m top1_moe_act.modelv3.replay_check [EPISODE]
"""

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from top1_moe_act import bridge

bridge()

from specialist_sim.embodiment import Floating
from specialist_sim.env import Cfg, Env
from specialist_sim.scripts.eval import _build_task, _clock

ROOT = Path("lerobotdata/sortpile_rightov")
SEEDS = {0: 1772266559}  # episode 0 identity verified by caller if overridden


def _col(table: pa.Table, name: str) -> np.ndarray:
  column = table.column(name).combine_chunks()
  if hasattr(column, "flatten"):
    return np.asarray(column.flatten()).reshape(len(column), -1)
  return np.asarray(column).reshape(-1, 1)


def main() -> None:
  episode = int(sys.argv[1]) if len(sys.argv) > 1 else 0
  files = sorted((ROOT / "data").glob("chunk-*/file-*.parquet"))
  table = pa.concat_tables(pq.read_table(p, columns=["episode_index", "action", "observation.state"]) for p in files)
  ep = _col(table, "episode_index").reshape(-1)
  action = _col(table, "action").astype(np.float64)
  state = _col(table, "observation.state").astype(np.float64)
  rows = np.flatnonzero(ep == episode)
  print(f"episode {episode}: {len(rows)} frames; first state xyz={state[rows[0], :3].round(3)} opening={state[rows[0],7]:.3f}")
  # Identify the recording by matching first state pose within tolerance
  seed = None
  for path in sorted(Path("recordings/sortpile/merged").glob("*.npz")):
    name_seed = int(path.stem.rsplit("_seed", 1)[1])
    # cheap check: recording first right-hand pose vs dataset first state
    from specialist_sim import episode as epmod

    rec = epmod.load(path)
    rec_first = rec.rows.state[0, 1]  # right hand
    if np.allclose(rec_first[:3], state[rows[0], :3], atol=2e-3) and np.allclose(rec_first[7], state[rows[0], 7], atol=2e-3):
      seed = name_seed
      fields = rec.meta.get("fields") or {}
      print(f"matched recording {path.name} seed={seed} fields={fields}")
      break
  if seed is None:
    raise SystemExit("no recording matches episode first state; mapping unknown")
  task = _build_task("sort_pile", None, None)
  env = Env(task, Cfg(clock=_clock(30.0, 1), embodiment=Floating, driven=("right",),
                        image_hands=("right",), image_size=360, supersample=2,
                        camera_latency=0.0, autoreset=False))
  _, info = env.reset([seed])
  for step, row in enumerate(rows):
    _, info = env.step(action[row][None, None, :])
    if info["success"][0] or info["done"][0]:
      print(f"ended at step {step} success={bool(info['success'][0])}")
      break
  print("final info:", {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in info.items() if k in ("success", "done", "progress", "unstable")})


if __name__ == "__main__":
  main()
