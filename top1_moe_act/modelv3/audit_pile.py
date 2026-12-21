"""Check the 8-dim right-only pile dataset before training (modelv3).

``top1_moe_act.audit`` assumes 16-dim two-hand actions and raises IndexError
on this dataset; this is its single-hand pile equivalent, kept inside
modelv3 (the v1 audit is outside the edit allowlist). Per episode it reads
``observation.expert_id`` and the 8-dim actions and reports:

* label runs: must start at pickup (0) and strictly alternate
  pickup -> {left bin 1, right bin 2} -> pickup ..., no run shorter than
  ``--min-run`` frames (flicker);
* the right gripper's opening at each switch (closed on a brick when
  leaving pickup for a bin, open by the time it returns to pickup);
* quaternion sign flips and turns faster than ``--max-turn`` rad/frame.

Plus aggregate expert-id counts and episode-length range. ``--frames DIR``
saves all cameras side by side at -15/0/+15 frames around each switch for
the first episodes. Exits 1 if any audited episode has problems.

Usage (repo root, lerobot venv):
  PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.audit_pile \\
    lerobotdata/sortpile_rightov --episodes 10 --frames top1_moe_act/modelv3/audit_frames
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from top1_moe_act import bridge

bridge()

from top1_moe_act.modelv3.phase import FEATURE, PILE_NAMES, PICKUP

QUAT = slice(3, 7)
OPENING = 7


def _column(table: pa.Table, name: str) -> np.ndarray:
  column = table.column(name).combine_chunks()
  if pa.types.is_fixed_size_list(column.type) or pa.types.is_list(column.type):
    flat = np.asarray(column.flatten())
    return flat.reshape(len(column), -1)
  return np.asarray(column)


def _runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
  edges = np.flatnonzero(np.diff(labels)) + 1
  starts = np.concatenate([[0], edges])
  ends = np.concatenate([edges, [len(labels)]])
  return [(int(a), int(b - a), int(labels[a])) for a, b in zip(starts, ends, strict=True)]


def _turns(quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  dot = np.sum(quat[1:] * quat[:-1], axis=-1)
  norms = np.linalg.norm(quat[1:], axis=-1) * np.linalg.norm(quat[:-1], axis=-1)
  cos = np.clip(np.abs(dot) / np.maximum(norms, 1e-12), 0.0, 1.0)
  return dot < 0, 2.0 * np.arccos(cos)


def audit_episode(labels: np.ndarray, action: np.ndarray, min_run: int, max_turn: float):
  problems: list[str] = []
  runs = _runs(labels)
  experts = [expert for _, _, expert in runs]
  if experts[0] != PICKUP:
    problems.append(f"starts as {PILE_NAMES[experts[0]]}, not pickup")
  for index, expert in enumerate(experts):
    if index % 2 == 0 and expert != PICKUP:
      problems.append(f"run {index} is {PILE_NAMES[expert]}, expected pickup (alternation)")
      break
    if index % 2 == 1 and expert == PICKUP:
      problems.append(f"run {index} is pickup, expected a bin (alternation)")
      break
  if not any(expert != PICKUP for expert in experts):
    problems.append("never leaves pickup")
  short = [(start, length) for start, length, _ in runs[1:-1] if length < min_run]
  if short:
    problems.append(f"flickers: runs of {', '.join(f'{n} at {s}' for s, n in short)} frames")
  switches = [start for start, _, _ in runs[1:]]
  openings = [float(action[start, OPENING]) for start in switches]
  flip, turn = _turns(action[:, QUAT])
  flips = int(flip.sum())
  worst = float(turn.max(initial=0.0))
  if flips:
    problems.append(f"quaternion flips sign at frames {(np.flatnonzero(flip) + 1).tolist()[:5]}")
  if worst > max_turn:
    jumps = (np.flatnonzero(turn > max_turn) + 1).tolist()[:5]
    problems.append(f"turns {np.degrees(worst):.0f} deg in a frame at {jumps}")
  measured = {
    "frames": len(labels),
    "runs": [[start, expert] for start, _, expert in runs],
    "switch_openings_right": openings,
    "sign_flips": flips,
    "max_turn_deg": float(np.degrees(worst)),
  }
  return problems, measured


def _cameras(root: Path) -> list[str]:
  info = json.loads((root / "meta" / "info.json").read_text())
  keys = [k for k, v in info["features"].items() if v["dtype"] in ("video", "image")]
  order = {"left": 0, "right": 1, "overview": 2}
  return sorted(keys, key=lambda key: order.get(key.rsplit(".", 1)[-1], 9))


def _save_frames(root: Path, out: Path, episode: int, index: int, start: int, around: int) -> None:
  import torch
  from lerobot.datasets.lerobot_dataset import LeRobotDataset
  from PIL import Image

  dataset = LeRobotDataset(f"local/{root.name}", root=root)
  keys = _cameras(root)
  last = int(dataset.meta.episodes[episode]["dataset_to_index"]) - 1
  first = int(dataset.meta.episodes[episode]["dataset_from_index"])
  out.mkdir(parents=True, exist_ok=True)
  for offset in (-around, 0, around):
    global_index = min(max(index + offset, first), last)
    item = dataset[global_index]
    tiles = [item[key] for key in keys]
    row = torch.cat(tiles, dim=-1).clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
    name = f"ep{episode:03d}_switch{start:04d}_{offset:+d}.png"
    Image.fromarray(row).save(out / name)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("dataset", type=Path)
  parser.add_argument("--episodes", type=int, default=10, help="how many, from the first; 0 for all")
  parser.add_argument("--min-run", type=int, default=5)
  parser.add_argument("--max-turn", type=float, default=0.35, help="radians a frame")
  parser.add_argument("--frames", type=Path, default=None)
  parser.add_argument("--around", type=int, default=15)
  parser.add_argument("--json", type=Path, default=None)
  args = parser.parse_args()

  root = args.dataset.expanduser()
  info = json.loads((root / "meta" / "info.json").read_text())
  feature = info["features"].get(FEATURE)
  problems = []
  if feature is None:
    raise SystemExit(f"no {FEATURE} feature in {root}")
  if feature["dtype"] != "int64" or list(feature["shape"]) != [1]:
    problems.append(f"{FEATURE} is {feature['dtype']} {feature['shape']}, expected int64 [1]")

  files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
  table = pa.concat_tables(
    pq.read_table(path, columns=["episode_index", "index", FEATURE, "action"]) for path in files
  )
  episodes = _column(table, "episode_index")
  labels_all = _column(table, FEATURE).reshape(-1).astype(np.int64)
  action_all = _column(table, "action").astype(np.float64)
  counts = np.bincount(labels_all, minlength=3)
  lengths = np.bincount(episodes.reshape(-1).astype(np.int64))
  chosen = np.unique(episodes).tolist()
  if args.episodes:
    chosen = chosen[: args.episodes]
  failed = 0
  report: dict = {
    "feature_problems": problems,
    "total_episodes": int(info["total_episodes"]),
    "total_frames": int(info["total_frames"]),
    "expert_counts": {PILE_NAMES[i]: int(counts[i]) for i in range(3)},
    "expert_frac": {PILE_NAMES[i]: float(counts[i] / counts.sum()) for i in range(3)},
    "episode_len_min": int(lengths.min()),
    "episode_len_max": int(lengths.max()),
    "episode_len_mean": float(lengths.mean()),
    "episodes": {},
  }
  for episode in chosen:
    rows = np.flatnonzero(episodes.reshape(-1) == episode)
    found, measured = audit_episode(
      labels_all[rows], action_all[rows], args.min_run, args.max_turn
    )
    report["episodes"][str(episode)] = {**measured, "problems": found}
    if found:
      failed += 1
      print(f"episode {episode}: {'; '.join(found)}")
    if args.frames is not None:
      for start, expert in measured["runs"][1:]:
        _save_frames(root, args.frames, int(episode), int(rows[0]) + int(start), int(start), args.around)
  route = " > ".join(
    f"{PILE_NAMES[expert]}@{start}"
    for start, expert in next(iter(report["episodes"].values()), {}).get("runs", [])
  )
  print(
    f"dataset {root}  episodes {report['total_episodes']} frames {report['total_frames']}  "
    f"expert {report['expert_counts']}  len mean {report['episode_len_mean']:.0f} "
    f"range {report['episode_len_min']}-{report['episode_len_max']}"
  )
  print(f"audited {len(chosen)} episodes, {failed} failed; episode0 route: {route}")
  if problems:
    print(f"feature problems: {problems}")
  if args.json is not None:
    args.json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.json}")
  raise SystemExit(1 if failed or problems else 0)


if __name__ == "__main__":
  main()
