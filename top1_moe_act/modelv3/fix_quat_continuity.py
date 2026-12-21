"""Make state/action quaternion signs temporally continuous, per episode.

The export folds quaternions to qw>=0 row-by-row (state_overview_right), so
whenever the gripper yaws through 180deg the representative flips sign
mid-trajectory (q and -q are the same rotation: execution is unaffected, but
the convention is discontinuous and mismatches the continuous MuJoCo xquat
signs the eval env feeds the policy). This pass flips signs so consecutive
frames have dot(q_t, q_{t-1}) >= 0: the same rotations, a smooth convention.

Only the parquet tables are rewritten (videos untouched); a backup of the
original chunks is kept next to this script's output log.

Usage (repo root, lerobot venv):
  PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.fix_quat_continuity \
    lerobotdata/sortpile_rightov
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _fixed_column(table: pa.Table, name: str, episodes: np.ndarray) -> np.ndarray:
  column = table.column(name).combine_chunks()
  flat = np.asarray(column.flatten()).reshape(len(column), -1).astype(np.float64)
  out = flat.copy()
  quat = out[:, 3:7]
  for episode in np.unique(episodes):
    rows = np.flatnonzero(episodes == episode)
    q = quat[rows]
    # Forward pass against the already-fixed previous frame is exact:
    # flipping q_t negates both neighbouring dots, so parity carries.
    previous = q[0].copy()
    for t in range(1, len(q)):
      if float(np.dot(previous, q[t])) < 0:
        q[t] = -q[t]
      previous = q[t].copy()
    quat[rows] = q
  return out.astype(np.float32)


def main() -> None:
  root = Path(sys.argv[1] if len(sys.argv) > 1 else "lerobotdata/sortpile_rightov")
  data = root / "data"
  files = sorted(data.glob("chunk-*/file-*.parquet"))
  backup = Path("top1_moe_act/modelv3/backup_parquet") / root.name
  backup.mkdir(parents=True, exist_ok=True)
  for path in files:
    shutil.copy2(path, backup / path.name)
  print(f"backed up {len(files)} chunks to {backup}")
  total_flips = 0
  for path in files:
    table = pq.read_table(path)
    episodes = np.asarray(table.column("episode_index").combine_chunks()).reshape(-1)
    frame_index = np.asarray(table.column("frame_index").combine_chunks()).reshape(-1)
    # process in (episode, frame) order; parquet rows are already so grouped,
    # but sort defensively and scatter back
    order = np.lexsort((frame_index, episodes))
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    for name in ("observation.state", "action"):
      fixed_sorted = _fixed_column(table, name, episodes[order])[inverse]
      original = np.asarray(
        table.column(name).combine_chunks().flatten()
      ).reshape(len(table), -1)
      changed = int(np.count_nonzero(np.any(original != fixed_sorted, axis=-1)))
      total_flips += changed
      print(f"{path.name} {name}: {changed} frames sign-flipped vs folded")
      flat = pa.array(fixed_sorted.reshape(-1), type=pa.float32())
      column = pa.FixedSizeListArray.from_arrays(flat, len(original[0]))
      table = table.set_column(table.schema.get_field_index(name), name, column)
    pq.write_table(table, path)
  print(f"done: {total_flips} frame-columns sign-flipped (state+action summed per chunk pass)")


if __name__ == "__main__":
  main()
