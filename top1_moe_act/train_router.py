"""Train a temporal router head on cached frozen-router features.

The head replaces the memoryless router MLP: it reads the same per-frame
2048-dim summary the MLP consumed (router readouts ++ state token, see
``extract_router_features.py``) **in sequence**, keeps a GRU hidden state
across frames, and emits the same 3-class logits. The base model is never
touched -- training runs entirely on cached episode sequences. The output
readout is GRU -> Linear(hidden->readout) + GELU -> Linear(readout->3);
``--readout-dim 0`` removes the middle layer (the original head shape).

Training uses random windows with a burn-in prefix (hidden state warm-up,
excluded from the loss) and the cached per-frame transition weights, so
frames near label flips dominate the loss instead of easy mid-segment
frames. Augmentation zeroing the state-token slice mimics the router's
state dropout and discourages the hand-height shortcut.

Example::

    PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.train_router \
      top1_moe_act/router_features/v9_from_ck140 \
      --out top1_moe_act/router_features/v9_from_ck140/router_head.pt

Saves a ``router_head.pt`` with ``{"arch", "state_dict", "metrics"}`` --
enough for the runner integration to reconstruct the head later.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

STATE_SLICE_START = 1536  # summary layout: [h_router.flatten (1536) | state_tok (512)]


class TemporalRouterHead(nn.Module):
  """2048 -> proj -> GRU -> [Linear -> GELU] -> linear 3, rolling hidden state.

  ``readout_dim > 0`` inserts a hidden layer between the GRU and the output
  (``hidden_dim -> readout_dim -> num_experts``); ``readout_dim == 0`` is the
  original direct readout. The default 0 keeps heads saved before the layer
  existed loadable: ``TemporalRouterHead(**saved_arch)`` reconstructs either
  shape exactly, which is what the runner integration will rely on.
  """

  def __init__(
    self,
    input_dim: int = 2048,
    hidden_dim: int = 256,
    num_layers: int = 2,
    num_experts: int = 3,
    dropout: float = 0.1,
    readout_dim: int = 0,
  ) -> None:
    super().__init__()
    self.input_dim = input_dim
    self.hidden_dim = hidden_dim
    self.num_layers = num_layers
    self.num_experts = num_experts
    self.readout_dim = readout_dim
    self.proj = nn.Linear(input_dim, hidden_dim)
    self.gru = nn.GRU(
      hidden_dim,
      hidden_dim,
      num_layers=num_layers,
      batch_first=True,
      dropout=dropout if num_layers > 1 else 0.0,
    )
    if readout_dim > 0:
      self.readout = nn.Sequential(nn.Linear(hidden_dim, readout_dim), nn.GELU())
      out_dim = readout_dim
    else:
      self.readout = nn.Identity()
      out_dim = hidden_dim
    self.out = nn.Linear(out_dim, num_experts)

  def arch(self) -> dict:
    return {
      "input_dim": self.input_dim,
      "hidden_dim": self.hidden_dim,
      "num_layers": self.num_layers,
      "num_experts": self.num_experts,
      "readout_dim": self.readout_dim,
    }

  def init_hidden(self, batch: int, device: torch.device) -> torch.Tensor:
    return torch.zeros(self.num_layers, batch, self.hidden_dim, device=device)

  def forward(
    self, x: torch.Tensor, hidden: torch.Tensor | None = None
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """``x``: (B, T, input_dim) -> (logits (B, T, num_experts), hidden)."""
    y, hidden = self.gru(self.proj(x), hidden)
    return self.out(self.readout(y)), hidden

  def step(
    self, x_t: torch.Tensor, hidden: torch.Tensor | None = None
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """One frame: ``x_t`` (B, input_dim) -> (logits (B, num_experts), hidden)."""
    logits, hidden = self.forward(x_t.unsqueeze(1), hidden)
    return logits.squeeze(1), hidden


def _load_cache(features_dir: Path) -> tuple[list[dict], dict]:
  manifest = json.loads((features_dir / "manifest.json").read_text())
  episodes = []
  for entry in manifest["episodes"]:
    data = np.load(features_dir / entry["file"])
    episodes.append(
      {
        "episode": entry["episode"],
        "split": entry.get("split", "all"),
        "summary": data["summary"],
        "old_probs": data["old_probs"],
        "labels": data["labels"],
        "weights": data["weights"],
      }
    )
  return episodes, manifest


def _assign_split(episodes: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
  """Manifest train/val tags if both exist, else a deterministic split of the cache."""
  train = [ep for ep in episodes if ep["split"] == "train"]
  val = [ep for ep in episodes if ep["split"] == "val"]
  if train and val:
    return train, val
  order = np.random.default_rng(seed).permutation(len(episodes))
  held = 0 if len(episodes) < 2 or val_fraction <= 0 else max(1, math.ceil(len(episodes) * val_fraction))
  held = min(held, len(episodes) - 1)
  val_idx = {int(i) for i in order[:held]}
  return (
    [ep for i, ep in enumerate(episodes) if i not in val_idx],
    [ep for i, ep in enumerate(episodes) if i in val_idx],
  )


def _windows(
  episodes: list[dict],
  window: int,
  per_episode: int,
  rng: random.Random,
  state_dropout: float,
  device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
  """Random fixed-length windows as (summary, labels, weights) ready batches of one."""
  out = []
  for ep in episodes:
    summary, labels, weights = ep["summary"], ep["labels"], ep["weights"]
    for _ in range(per_episode):
      if len(labels) > window:
        start = rng.randrange(len(labels) - window + 1)
        seg = slice(start, start + window)
      else:
        seg = slice(0, len(labels))
      x = torch.from_numpy(np.asarray(summary[seg], dtype=np.float32))
      if state_dropout > 0:
        keep = (torch.rand(len(x), 1) >= state_dropout).float()
        x[:, STATE_SLICE_START:] *= keep
      out.append(
        (
          x.to(device),
          torch.from_numpy(np.asarray(labels[seg])).to(device),
          torch.from_numpy(np.asarray(weights[seg], dtype=np.float32)).to(device),
        )
      )
  return out


def _pad_batch(
  windows: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Pad windows in a batch to a common length; padding gets weight 0."""
  width = max(len(w[1]) for w in windows)
  dim = windows[0][0].shape[1]
  device = windows[0][0].device
  x = torch.zeros(len(windows), width, dim, device=device)
  y = torch.zeros(len(windows), width, dtype=torch.long, device=device)
  w = torch.zeros(len(windows), width, device=device)
  for i, (xs, ys, ws) in enumerate(windows):
    x[i, : len(ys)] = xs
    y[i, : len(ys)] = ys
    w[i, : len(ys)] = ws
  return x, y, w


@torch.no_grad()
def _evaluate(
  head: TemporalRouterHead,
  episodes: list[dict],
  manifest: dict,
  device: torch.device,
  burn_in: int,
) -> dict:
  """Full-episode metrics for the head and the cached old-router baseline."""
  head.eval()
  tw = manifest.get("transition_weight") or {}
  peak = float(tw.get("peak_add", 4.0))
  scale = float(tw.get("scale_frames", 30.0))
  trans_threshold = 1.0 + peak * math.exp(-1.0)  # dist <= scale_frames
  stats = {"head_correct": 0, "old_correct": 0, "trans_head_correct": 0, "trans_old_correct": 0, "n": 0, "trans_n": 0}
  per_class = {c: [0, 0] for c in range(head.num_experts)}  # head: [correct, total]
  for ep in episodes:
    x = torch.from_numpy(np.asarray(ep["summary"], dtype=np.float32)).unsqueeze(0).to(device)
    logits, _ = head(x)
    pred = logits.argmax(dim=-1).squeeze(0).cpu().numpy()
    old = ep["old_probs"].argmax(axis=1)
    labels = ep["labels"]
    scored = np.arange(len(labels)) >= min(burn_in, len(labels) - 1) if len(labels) > 1 else np.ones(len(labels), bool)
    trans = ep["weights"] >= trans_threshold
    for mask, prefix in [(scored, ""), (scored & trans, "trans_")]:
      stats[f"{prefix}head_correct"] += int((pred[mask] == labels[mask]).sum())
      stats[f"{prefix}old_correct"] += int((old[mask] == labels[mask]).sum())
      stats[f"{prefix}n" if prefix else "n"] = stats.get(f"{prefix}n", 0) + int(mask.sum())
    for c in range(head.num_experts):
      sel = scored & (labels == c)
      per_class[c][0] += int((pred[sel] == c).sum())
      per_class[c][1] += int(sel.sum())
  n = max(stats["n"], 1)
  trans_n = max(stats["trans_n"], 1)
  return {
    "head_acc": stats["head_correct"] / n,
    "old_acc": stats["old_correct"] / n,
    "head_transition_acc": stats["trans_head_correct"] / trans_n,
    "old_transition_acc": stats["trans_old_correct"] / trans_n,
    "head_per_class_acc": {str(c): (v[0] / v[1] if v[1] else None) for c, v in per_class.items()},
    "frames": int(stats["n"]),
    "transition_frames": int(stats["trans_n"]),
    "episodes": len(episodes),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("features", type=Path, help="extraction folder (manifest.json + episode_XXXX.npz)")
  parser.add_argument("--out", type=Path, required=True, help="where to save router_head.pt")
  parser.add_argument("--epochs", type=int, default=30)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--weight-decay", type=float, default=1e-4)
  parser.add_argument("--hidden-dim", type=int, default=256)
  parser.add_argument("--num-layers", type=int, default=2)
  parser.add_argument(
    "--readout-dim", type=int, default=128,
    help="hidden width between GRU and output (0 = direct readout, original head)",
  )
  parser.add_argument("--window", type=int, default=384, help="training window frames (~12.8s at 30 fps)")
  parser.add_argument("--burn-in", type=int, default=64, help="prefix frames excluded from the loss")
  parser.add_argument("--batch-size", type=int, default=16, help="windows per step")
  parser.add_argument("--windows-per-episode", type=int, default=4)
  parser.add_argument("--val-fraction", type=float, default=0.1, help="used only when the cache has no train/val tags")
  parser.add_argument("--state-dropout", type=float, default=0.3, help="per-step probability of zeroing the state-token slice")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--device", default=None)
  args = parser.parse_args()
  if args.epochs < 1 or args.batch_size < 1 or args.window < 2 or args.readout_dim < 0:
    raise SystemExit("--epochs/--batch-size start at 1, --window at 2, --readout-dim at 0")

  torch.manual_seed(args.seed)
  random.seed(args.seed)
  np.random.seed(args.seed)
  device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
  rng = random.Random(args.seed)

  episodes, manifest = _load_cache(args.features.expanduser())
  if not episodes:
    raise SystemExit(f"no episodes in {args.features}")
  train_eps, val_eps = _assign_split(episodes, args.val_fraction, args.seed)
  if not val_eps:  # single-episode cache: evaluate on the train episode itself
    val_eps = train_eps
  input_dim = int(manifest.get("summary_dim") or episodes[0]["summary"].shape[1])
  print(
    f"{len(episodes)} cached episodes ({manifest.get('total_frames')} frames): "
    f"{len(train_eps)} train / {len(val_eps)} val; input_dim={input_dim}",
    flush=True,
  )

  head = TemporalRouterHead(
    input_dim=input_dim,
    hidden_dim=args.hidden_dim,
    num_layers=args.num_layers,
    readout_dim=args.readout_dim,
  ).to(device)
  print(f"head params: {sum(p.numel() for p in head.parameters()) / 1e6:.2f}M", flush=True)

  optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
  windows_per_epoch = max(1, len(train_eps) * args.windows_per_episode)
  total_steps = max(1, math.ceil(windows_per_epoch / args.batch_size) * args.epochs)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
  ce = nn.CrossEntropyLoss(reduction="none")

  started = time.time()
  best: dict = {"score": (-1.0, -1.0), "epoch": 0, "metrics": None, "state": None}
  for epoch in range(args.epochs):
    head.train()
    windows = _windows(
      train_eps, args.window, args.windows_per_episode, rng, args.state_dropout, device
    )
    rng.shuffle(windows)
    losses = []
    for start in range(0, len(windows), args.batch_size):
      x, y, w = _pad_batch(windows[start : start + args.batch_size])
      if args.burn_in > 0:
        w = w.clone()
        w[:, : args.burn_in] = 0.0
      logits, _ = head(x)
      loss = (ce(logits.reshape(-1, head.num_experts), y.reshape(-1)) * w.reshape(-1)).sum() / w.sum().clamp_min(1.0)
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
      optimizer.step()
      scheduler.step()
      losses.append(float(loss.detach()))
    metrics = _evaluate(head, val_eps, manifest, device, args.burn_in)
    score = (metrics["head_transition_acc"], metrics["head_acc"])
    print(
      f"epoch {epoch + 1}/{args.epochs} loss={np.mean(losses):.4f} "
      f"val head_acc={metrics['head_acc']:.4f} trans_acc={metrics['head_transition_acc']:.4f} "
      f"(old router {metrics['old_acc']:.4f} / {metrics['old_transition_acc']:.4f}) "
      f"elapsed={time.time() - started:.0f}s",
      flush=True,
    )
    if best["state"] is None or score > best["score"]:
      best = {
        "score": score,
        "epoch": epoch + 1,
        "metrics": metrics,
        "state": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
      }

  head.load_state_dict(best["state"])
  metrics = best["metrics"]
  print(f"best epoch {best['epoch']}/{args.epochs}: trans_acc={metrics['head_transition_acc']:.4f}", flush=True)
  out_path = args.out.expanduser()
  out_path.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
    {
      "arch": head.arch(),
      "state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
      "best_epoch": best["epoch"],
      "metrics": metrics,
      "features": str(args.features.expanduser().resolve()),
      "checkpoint": manifest.get("checkpoint"),
      "train_args": vars(args),
    },
    out_path,
  )
  print(f"saved {out_path}")
  print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
  main()
