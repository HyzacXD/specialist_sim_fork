"""Check a labeled LeRobot dataset before training on it (moe.txt Stage 2).

Per episode it reads ``observation.expert_id`` and the actions and reports:

* the label runs, which should be one switch, 0 to 1 (uncrossed) or 0 to 2
  (crossed), no flicker shorter than ``--min-run`` frames, never both sort
  classes in one episode;
* both grippers' opening at the switch, which should be closed on a brick;
* action quaternions whose sign flips between frames (q and -q, the same pose
  but a jump for an L1 loss), and turns faster than ``--max-turn`` radians a
  frame, the 180 degree wrap the yaw fold is meant to remove.

``--frames DIR`` saves the left and right wrist frames side by side at, before
and after each switch, to check both bricks and both boxes are in view. Exits 1
when any episode fails.

  PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.audit \\
    datasets/NAME --episodes 10 --frames /tmp/audit
"""

from top1_moe_act import bridge

bridge()

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from top1_moe_act.phase import FEATURE, NAMES, PICKUP

HAND = 8
QUAT = slice(3, 7)
OPENING = 7


def _column(table: pa.Table, name: str) -> np.ndarray:
  column = table.column(name).combine_chunks()
  if pa.types.is_fixed_size_list(column.type) or pa.types.is_list(column.type):
    flat = np.asarray(column.flatten())
    return flat.reshape(len(column), -1)
  return np.asarray(column)


def _runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
  """``(first frame, length, expert)`` for each run of equal labels."""
  edges = np.flatnonzero(np.diff(labels)) + 1
  starts = np.concatenate([[0], edges])
  ends = np.concatenate([edges, [len(labels)]])
  return [(int(a), int(b - a), int(labels[a])) for a, b in zip(starts, ends, strict=True)]


def _turns(quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Sign flips and the turn in radians between consecutive unit quaternions."""
  dot = np.sum(quat[1:] * quat[:-1], axis=-1)
  norms = np.linalg.norm(quat[1:], axis=-1) * np.linalg.norm(quat[:-1], axis=-1)
  cos = np.clip(np.abs(dot) / np.maximum(norms, 1e-12), 0.0, 1.0)
  return dot < 0, 2.0 * np.arccos(cos)


def audit_episode(
  labels: np.ndarray, action: np.ndarray, min_run: int, max_turn: float
) -> tuple[list[str], dict[str, Any]]:
  """The problems with one episode, and what was measured."""
  problems: list[str] = []
  runs = _runs(labels)
  experts = [expert for _, _, expert in runs]
  if experts[0] != PICKUP:
    problems.append(f"starts as {NAMES[experts[0]]}, not pickup")
  sorts = {expert for expert in experts if expert != PICKUP}
  if len(sorts) > 1:
    problems.append("has both sort classes")
  if not sorts:
    problems.append("never leaves pickup")
  short = [(start, length) for start, length, _ in runs[1:-1] if length < min_run]
  if short:
    problems.append(f"flickers: runs of {', '.join(f'{n} at {s}' for s, n in short)} frames")
  switches = [start for start, _, _ in runs[1:]]
  openings: list[list[float]] = []
  for start in switches:
    openings.append([float(action[start, hand * HAND + OPENING]) for hand in range(2)])
  flips: dict[str, int] = {}
  worst: dict[str, float] = {}
  for hand, name in enumerate(("left", "right")):
    quat = action[:, hand * HAND + QUAT.start : hand * HAND + QUAT.stop]
    flip, turn = _turns(quat)
    flips[name] = int(flip.sum())
    worst[name] = float(turn.max(initial=0.0))
    if flips[name]:
      problems.append(f"{name} quaternion flips sign at frames {(np.flatnonzero(flip) + 1).tolist()[:5]}")
    if worst[name] > max_turn:
      jumps = (np.flatnonzero(turn > max_turn) + 1).tolist()[:5]
      problems.append(f"{name} turns {np.degrees(worst[name]):.0f} deg in a frame at {jumps}")
  return problems, {
    "frames": len(labels),
    "runs": [[start, expert] for start, _, expert in runs],
    "switch_openings": openings,
    "sign_flips": flips,
    "max_turn_deg": {name: float(np.degrees(value)) for name, value in worst.items()},
  }


def _feature(root: Path) -> list[str]:
  info = json.loads((root / "meta" / "info.json").read_text())
  feature = info["features"].get(FEATURE)
  if feature is None:
    return [f"no {FEATURE} feature; record with a tagged plan and export with --recordings"]
  problems = []
  if feature["dtype"] != "int64":
    problems.append(f"{FEATURE} is {feature['dtype']}, not int64")
  if list(feature["shape"]) != [1]:
    problems.append(f"{FEATURE} has shape {feature['shape']}, not (1,)")
  return problems


def _cameras(root: Path) -> list[str]:
  info = json.loads((root / "meta" / "info.json").read_text())
  keys = [key for key, value in info["features"].items() if value["dtype"] in ("video", "image")]
  order = {"left": 0, "right": 1}
  return sorted(keys, key=lambda key: order.get(key.rsplit(".", 1)[-1], 2))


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
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("dataset", type=Path, help="a LeRobot dataset folder")
  parser.add_argument("--episodes", type=int, default=10, help="how many, from the first; 0 for all")
  parser.add_argument("--min-run", type=int, default=5, help="the shortest run that is not flicker")
  parser.add_argument("--max-turn", type=float, default=0.35, help="radians a frame")
  parser.add_argument("--frames", type=Path, default=None, help="where to save the switch frames")
  parser.add_argument("--around", type=int, default=15, help="frames before and after a switch to save")
  parser.add_argument("--json", type=Path, default=None, help="where to write the report")
  args = parser.parse_args()

  root = args.dataset.expanduser()
  problems = _feature(root)
  for problem in problems:
    print(f"dataset  {problem}")
  if problems and any("no " in problem for problem in problems):
    raise SystemExit(1)
  files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
  table = pa.concat_tables(
    pq.read_table(path, columns=["episode_index", "index", FEATURE, "action"]) for path in files
  )
  episodes = _column(table, "episode_index")
  labels = _column(table, FEATURE).reshape(-1)
  action = _column(table, "action").astype(np.float64)
  index = _column(table, "index")
  chosen = np.unique(episodes)
  if args.episodes:
    chosen = chosen[: args.episodes]
  failed = 0
  counts = np.zeros(len(NAMES), np.int64)
  report: dict[str, Any] = {"feature_problems": problems, "episodes": {}}
  for episode in chosen.tolist():
    rows = np.flatnonzero(episodes == episode)
    rows = rows[np.argsort(index[rows])]
    found, measured = audit_episode(labels[rows], action[rows], args.min_run, args.max_turn)
    counts += np.bincount(labels[rows], minlength=len(NAMES))
    route = " > ".join(f"{NAMES[expert]}@{start}" for start, expert in measured["runs"])
    shut = "  ".join(
      f"opening at switch L {left:.3f} R {right:.3f}" for left, right in measured["switch_openings"]
    )
    turn = measured["max_turn_deg"]
    status = "ok  " if not found else "FAIL"
    print(
      f"{status} episode {episode:4d}  {measured['frames']:5d} frames  {route}  {shut}  "
      f"max turn L {turn['left']:.1f} R {turn['right']:.1f} deg"
    )
    for problem in found:
      print(f"       {problem}")
    failed += bool(found)
    report["episodes"][str(episode)] = {**measured, "problems": found}
    if args.frames is not None:
      for start, _ in measured["runs"][1:]:
        _save_frames(root, args.frames, episode, int(index[rows[start]]), start, args.around)
  share = counts / max(1, counts.sum())
  print(
    f"{len(chosen)} episodes  {failed} failed  frames "
    + "  ".join(f"{name} {count} ({fraction:.0%})" for name, count, fraction in zip(NAMES, counts, share, strict=True))
  )
  if args.frames is not None:
    print(f"switch frames in {args.frames}")
  if args.json is not None:
    report["class_frames"] = dict(zip(NAMES, counts.tolist(), strict=True))
    args.json.write_text(json.dumps(report, indent=2))
  if failed or problems:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
