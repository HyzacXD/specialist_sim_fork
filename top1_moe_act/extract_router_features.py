"""Extract frozen per-frame router features for temporal-head training.

Runs a checkpoint's frozen encoder over a LeRobot dataset **in episode
order** and caches, per episode, exactly what the (memoryless) router MLP
consumes each frame, plus the old router's own probabilities as a baseline:

    summary   (T, 2048) float16  concat[h_router.flatten(0,1) (1536), state_tok (512)]
    old_probs (T, 3)    float32  softmax of the checkpoint router's logits
    labels    (T,)      int64    observation.expert_id
    weights   (T,)      float32  transition weights, 1 + peak * exp(-dist/scale)

``dist`` is a frame's distance to the nearest label change, so frames near
a phase flip weigh up to ``1 + peak`` while mid-segment frames weigh ~1.
The temporal head trains on these sequences; the base model never moves.

Frames are the dataset's own (30 fps export), which is also the rate the
eval runner steps at, so a recurrent head trained here sees the same step
cadence at inference.

Example (full extraction from a finetuned checkpoint)::

    PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.extract_router_features \
      lerobotdata/twohandedsortv9 \
      --checkpoint top1_moe_act/runs/twohandedsortv9_final/checkpoints/last \
      --split-from top1_moe_act/runs/twohandedsortv9_final/run.json \
      --out top1_moe_act/router_features/v9_from_<ckpt>

``--split-from`` tags each episode train/val using that run's
train_episodes/val_episodes lists (the head must not train on val episodes).
Without it every episode is tagged ``all``.
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from top1_moe_act.runner import load

STATE = "observation.state"
EXPERT = "observation.expert_id"


def transition_weights(labels: np.ndarray, peak: float = 4.0, scale_frames: float = 30.0) -> np.ndarray:
  """Per-frame loss weights: ``1 + peak * exp(-dist_to_flip / scale_frames)``."""
  weights = np.ones(len(labels), dtype=np.float64)
  changes = np.flatnonzero(np.diff(labels) != 0) + 1  # first index of each new segment
  if len(changes) == 0:
    return weights.astype(np.float32)
  frames = np.arange(len(labels))
  slot = np.searchsorted(changes, frames)
  dist = np.full(len(labels), np.inf)
  before = slot < len(changes)
  dist[before] = np.minimum(dist[before], np.abs(frames[before] - changes[slot[before]]))
  after = slot > 0
  dist[after] = np.minimum(dist[after], np.abs(frames[after] - changes[slot[after] - 1]))
  weights += peak * np.exp(-dist / scale_frames)
  return weights.astype(np.float32)


def _split_tags(total: int, split_from: Path | None) -> list[str]:
  if split_from is None:
    return ["all"] * total
  run = json.loads(Path(split_from).read_text())
  train = set(run.get("train_episodes") or [])
  val = set(run.get("val_episodes") or [])
  return ["train" if ep in train else "val" if ep in val else "other" for ep in range(total)]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("dataset", type=Path, help="LeRobot dataset folder with observation.expert_id")
  parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint folder (config.json + model.pt)")
  parser.add_argument("--out", type=Path, required=True, help="output folder for episode_XXXX.npz + manifest.json")
  parser.add_argument("--split-from", type=Path, default=None, help="run.json whose train/val episode lists tag the split")
  parser.add_argument("--limit-episodes", type=int, default=0, help="extract only the first N episodes (0 = all)")
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--device", default=None)
  parser.add_argument("--overwrite", action="store_true", help="allow writing into a non-empty output folder")
  args = parser.parse_args()
  if args.batch_size < 1:
    raise SystemExit("--batch-size starts at 1")

  from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

  root = args.dataset.expanduser().resolve()
  out = args.out.expanduser()
  if out.exists() and any(out.iterdir()) and not args.overwrite:
    raise SystemExit(f"{out} is not empty; pass --overwrite to replace its episode files")
  out.mkdir(parents=True, exist_ok=True)

  repo_id = f"local/{root.name}"
  meta = LeRobotDatasetMetadata(repo_id, root=root)
  if EXPERT not in meta.features:
    raise SystemExit(f"{root} has no {EXPERT}; the temporal head needs phase labels")
  total = int(meta.total_episodes)
  episodes = list(range(args.limit_episodes or total))
  tags = _split_tags(total, args.split_from)

  device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
  model = load(args.checkpoint.expanduser(), device)
  model.eval()
  cameras = list(model.cfg.camera_keys)

  started = time.time()
  entries = []
  for order, ep in enumerate(episodes):
    # One dataset view per episode: items arrive in frame order, no action
    # delta timestamps (extraction is per-frame, not chunked).
    dataset = LeRobotDataset(repo_id, root=root, episodes=[ep])
    summaries, probs, labels = [], [], []
    with torch.no_grad():
      for start in range(0, len(dataset), args.batch_size):
        items = [dataset[i] for i in range(start, min(start + args.batch_size, len(dataset)))]
        batch = {STATE: torch.stack([item[STATE] for item in items])}
        for key in cameras:
          batch[key] = torch.stack([item[key] for item in items])
        batch = {
          key: value.to(device) if isinstance(value, torch.Tensor) else value
          for key, value in batch.items()
        }
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
        with autocast:
          encoded = model.encode(batch)
        readouts = encoded.h_router.transpose(0, 1).flatten(1)
        summaries.append(torch.cat([readouts, encoded.state_tok], dim=-1).float().cpu().numpy())
        probs.append(encoded.route_logits.float().softmax(dim=-1).cpu().numpy())
        labels.extend(int(item[EXPERT].flatten()[0]) for item in items)
    summary = np.concatenate(summaries).astype(np.float16)
    old_probs = np.concatenate(probs).astype(np.float32)
    label_arr = np.asarray(labels, dtype=np.int64)
    weights = transition_weights(label_arr)
    assert len(label_arr) == len(summary) == len(old_probs)
    name = f"episode_{ep:04d}.npz"
    np.savez(
      out / name,
      summary=summary,
      old_probs=old_probs,
      labels=label_arr,
      weights=weights,
    )
    entries.append({"episode": ep, "file": name, "frames": int(len(label_arr)), "split": tags[ep]})
    print(
      f"[{order + 1}/{len(episodes)}] episode {ep} ({tags[ep]}) frames={len(label_arr)} "
      f"elapsed={time.time() - started:.0f}s",
      flush=True,
    )

  manifest = {
    "dataset": str(root),
    "checkpoint": str(args.checkpoint.expanduser().resolve()),
    "device": str(device),
    "created": datetime.now(timezone.utc).isoformat(),
    "layout": "summary = concat[h_router.transpose(0,1).flatten(1) (1536), state_tok (512)]",
    "summary_dim": int(model.cfg.num_router_tokens * model.cfg.d_model + model.cfg.d_model),
    "transition_weight": {"peak_add": 4.0, "scale_frames": 30.0},
    "episodes": entries,
    "total_frames": int(sum(entry["frames"] for entry in entries)),
  }
  (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  print(f"wrote {len(entries)} episodes, {manifest['total_frames']} frames to {out} in {time.time() - started:.0f}s")


if __name__ == "__main__":
  main()
