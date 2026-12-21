"""Train ``Top1MoEACT`` on a LeRobot dataset that carries ``observation.expert_id``.

Phase 1 keeps DINOv2 frozen and trains everything else with AdamW in bf16.
``--unfreeze-last-blocks 2`` is phase 2: the ViT's last two blocks train at
``--backbone-lr``. ``--resume`` continues a run, or starts phase 2 from it.

Whole episodes are held out for validation. Training dispatches each sample to
its labeled expert. Validation lets the router choose, as inference does, so
its ``loss/l1`` is what a rollout would get. The gate is ``metrics/route_acc``
over 98% on every class; one stuck near 65-70% is telling pickup from sort but
not which box.

  PYTHONPATH=src .venv-lerobot/bin/python -m top1_moe_act.train \\
    lerobotdata/NAME --out top1_moe_act/runs/NAME

Each line of ``<out>/log.jsonl`` is one logged step. Checkpoints are
``<out>/checkpoints/<step>`` and ``<out>/checkpoints/last``, read by
``top1_moe_act.eval``.
"""

import argparse
import json
import math
import random
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from top1_moe_act.modelv3.config import Top1MoEACTConfig, image_size_for
from top1_moe_act.modelv3.loss import compute, per_expert_l1
from top1_moe_act.modelv3.model import ACTION, ACTION_PAD, EXPERT, STATE, Output, Top1MoEACT
from top1_moe_act.modelv3.runner import load, save

_RANK = {"left": 0, "right": 1, "overview": 2}
GATE = 0.98


def _parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("data", type=Path, help="a LeRobot dataset folder with observation.expert_id")
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--repo-id", default=None, help="default: local/<folder name>")
  parser.add_argument("--steps", type=int, default=100_000)
  parser.add_argument("--batch-size", type=int, default=32, help="unused in v2 (windows govern the step size)")
  parser.add_argument("--window-frames", type=int, default=32, help="contiguous frames per training window")
  parser.add_argument("--windows-per-step", type=int, default=2, help="windows per optimizer step")
  parser.add_argument("--burn-in", type=int, default=8, help="leading frames per window excluded from the router loss")
  parser.add_argument("--router-hidden-dim", type=int, default=256)
  parser.add_argument("--router-layers", type=int, default=2)
  parser.add_argument("--router-readout-dim", type=int, default=128)
  parser.add_argument("--num-workers", type=int, default=8)
  parser.add_argument("--val-fraction", type=float, default=0.1)
  parser.add_argument("--val-every", type=int, default=2000)
  parser.add_argument("--val-batches", type=int, default=50)
  parser.add_argument("--save-every", type=int, default=10_000)
  parser.add_argument("--log-every", type=int, default=100)
  parser.add_argument("--chunk-size", type=int, default=100)
  parser.add_argument("--n-action-steps", type=int, default=20)
  parser.add_argument("--use-vae", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--kl-weight", type=float, default=10.0)
  parser.add_argument("--route-weight", type=float, default=0.5)
  parser.add_argument(
    "--route-balance", action="store_true",
    help="modelv3: weight the router cross-entropy by inverse expert frequency "
    "in the dataset (pickup frames dominate pile episodes), weights saved in "
    "the checkpoint config",
  )
  parser.add_argument(
    "--grasp-weight", type=float, default=1.0,
    help="modelv3: action-L1 weight for descend/close frames just before a "
    "pickup->bin switch (and the first lift frames after it). 1.0 (default) "
    "is uniform, matching v2",
  )
  parser.add_argument(
    "--grasp-window-prob", type=float, default=0.0,
    help="modelv3: share of training windows sampled to END just after a "
    "pickup->bin switch (grasp-centred windows) instead of uniformly. "
    "0 (default) is uniform sampling, matching v2",
  )
  parser.add_argument(
    "--router-state-dropout", type=float, default=0,
    help="share of training samples whose state token the router does not get beside the "
    "readouts, so pickup against sort is read from the cameras too. 0 is off",
  )
  parser.add_argument("--lr", type=float, default=1e-4)
  parser.add_argument(
    "--lr-schedule", choices=("constant", "cosine"), default="cosine",
    help="cosine anneals the LR to 0 over the remaining steps; constant keeps --lr throughout",
  )
  parser.add_argument("--backbone-lr", type=float, default=1e-5)
  parser.add_argument("--weight-decay", type=float, default=1e-4)
  parser.add_argument("--grad-clip", type=float, default=10.0)
  parser.add_argument(
    "--state-noise", type=float, default=0.0,
    help="gaussian noise on observation.state while training, in dataset stds, so the "
    "next actions come from the cameras and not from where the hands already are. 0 is off",
  )
  parser.add_argument("--unfreeze-last-blocks", type=int, default=0)
  parser.add_argument("--backbone", default="facebook/dinov2-with-registers-small")
  parser.add_argument(
    "--random-backbone", action="store_true", help="random ViT weights, for a smoke test"
  )
  parser.add_argument("--resume", type=Path, default=None, help="a checkpoint folder")
  parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--device", default=None)
  return parser


def main() -> None:
  args = _parser().parse_args()
  if args.steps < 1 or args.batch_size < 1:
    raise SystemExit("--steps and --batch-size start at 1")
  if args.window_frames < 2 or args.windows_per_step < 1 or not 0 <= args.burn_in < args.window_frames:
    raise SystemExit("--window-frames starts at 2, --windows-per-step at 1, --burn-in within the window")
  if args.state_noise < 0:
    raise SystemExit("--state-noise starts at 0")
  if not 0.0 <= args.grasp_window_prob <= 1.0:
    raise SystemExit("--grasp-window-prob is between 0 and 1")
  from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

  torch.manual_seed(args.seed)
  random.seed(args.seed)
  np.random.seed(args.seed)
  device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
  root = args.data.expanduser().resolve()
  repo_id = args.repo_id or f"local/{root.name}"
  meta = LeRobotDatasetMetadata(repo_id, root=root)
  features = meta.features
  if EXPERT not in features:
    raise SystemExit(
      f"{root} has no {EXPERT}. Play a plan whose stages name an expert "
      "(pathing/plans/sort_to_random.json), export it with rrd_export --recordings, "
      "and pack it with lerobot_export"
    )
  cameras = _cameras(features)
  height, width = features[cameras[0]]["shape"][:2]
  route_weights = _expert_weights(root, 3) if args.route_balance else None
  if route_weights is not None:
    print(f"route-balance weights {route_weights} (pickup, left bin, right bin)", flush=True)
  if args.resume is not None:
    model = load(args.resume, device)
    cfg = model.cfg
    cfg.unfreeze_last_blocks = args.unfreeze_last_blocks
    model.backbone.freeze(args.unfreeze_last_blocks)
    cfg.lr, cfg.backbone_lr, cfg.weight_decay = args.lr, args.backbone_lr, args.weight_decay
    cfg.router_state_dropout = args.router_state_dropout
    model.router.state_dropout = args.router_state_dropout
    if route_weights is not None:
      cfg.route_class_weights = route_weights
  else:
    cfg = Top1MoEACTConfig(
      state_dim=int(features[STATE]["shape"][0]),
      action_dim=int(features[ACTION]["shape"][0]),
      camera_keys=tuple(cameras),
      image_size=image_size_for(int(height), int(width)),
      backbone=args.backbone,
      backbone_pretrained=not args.random_backbone,
      unfreeze_last_blocks=args.unfreeze_last_blocks,
      chunk_size=args.chunk_size,
      n_action_steps=args.n_action_steps,
      use_vae=args.use_vae,
      kl_weight=args.kl_weight,
      route_weight=args.route_weight,
      route_class_weights=route_weights,
      router_state_dropout=args.router_state_dropout,
      router_hidden_dim=args.router_hidden_dim,
      router_layers=args.router_layers,
      router_readout_dim=args.router_readout_dim,
      lr=args.lr,
      backbone_lr=args.backbone_lr,
      weight_decay=args.weight_decay,
    )
    model = Top1MoEACT(cfg)
    model.set_stats(meta.stats)
    model.to(device)
  train_eps, val_eps = _split(meta.total_episodes, args.val_fraction, args.seed)
  deltas = {ACTION: [index / meta.fps for index in range(cfg.chunk_size)]}
  train_set = LeRobotDataset(repo_id, root=root, episodes=train_eps, delta_timestamps=deltas)
  val_set = (
    LeRobotDataset(repo_id, root=root, episodes=val_eps, delta_timestamps=deltas)
    if val_eps
    else None
  )
  all_lengths = [int(n) for n in meta.episodes["length"]]
  frames_per_step = args.window_frames * args.windows_per_step
  switches = (
    _switch_positions(root, train_eps) if args.grasp_window_prob > 0 else None
  )
  train_sampler = _WindowBatchSampler(
    {ep: all_lengths[ep] for ep in train_eps},
    train_eps,
    args.window_frames,
    args.windows_per_step,
    batches=max(1, sum(all_lengths[ep] for ep in train_eps) // frames_per_step),
    seed=args.seed,
    switches=switches,
    grasp_prob=args.grasp_window_prob,
  )
  loader = DataLoader(
    train_set,
    batch_sampler=train_sampler,
    num_workers=args.num_workers,
    pin_memory=device.type == "cuda",
    persistent_workers=args.num_workers > 0,
  )
  optimizer = torch.optim.AdamW(model.parameter_groups(), weight_decay=cfg.weight_decay)
  step = 0
  if args.resume is not None:
    saved = torch.load(args.resume / "model.pt", map_location="cpu", weights_only=False)
    if "optimizer" in saved and args.unfreeze_last_blocks == saved.get("unfreeze_last_blocks", 0):
      optimizer.load_state_dict(saved["optimizer"])
      # The saved optimizer carries the checkpoint's LR, which would
      # silently override --lr/--backbone-lr. Re-apply the args so a
      # finetune can actually turn the learning rate down (or up).
      optimizer.param_groups[0]["lr"] = args.lr
      if len(optimizer.param_groups) > 1:
        optimizer.param_groups[1]["lr"] = args.backbone_lr
    step = int(saved.get("step", 0))
  # Created after any resume LR re-apply above, so its base LRs are the args'.
  scheduler = None
  if args.lr_schedule == "cosine":
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
      optimizer, T_max=max(1, args.steps - step), eta_min=0.0
    )
  args.out.mkdir(parents=True, exist_ok=True)
  (args.out / "run.json").write_text(
    json.dumps(
      {
        "data": str(root),
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "config": cfg.to_dict(),
        "args": {key: str(value) for key, value in vars(args).items()},
      },
      indent=2,
    )
    + "\n"
  )
  trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
  total = sum(p.numel() for p in model.parameters()) / 1e6
  print(
    f"{root.name}  {len(train_eps)} train / {len(val_eps)} val episodes  "
    f"{len(train_set)} frames  cameras {', '.join(cameras)}  image {cfg.image_size}  "
    f"{cfg.encoder_tokens} encoder tokens"
  )
  print(f"{total:.2f}M weights, {trainable:.2f}M trainable  device {device}  bf16 {args.bf16}")
  log = (args.out / "log.jsonl").open("a")
  batches = _forever(loader)
  started = time.perf_counter()
  window: list[dict[str, float]] = []
  model.train()
  while step < args.steps:
    batch = _to(next(batches), device)
    if args.state_noise > 0:
      state = batch[STATE].float()
      batch[STATE] = state + torch.randn_like(state) * model.state_std * args.state_noise
    expert = batch[EXPERT].reshape(-1).long()
    with _autocast(device, args.bf16):
      out = model(batch, phase_gt=expert, n_windows=args.windows_per_step)
      target = model.normalize_action(batch[ACTION].float())
      weights = torch.ones(len(expert), device=device)
      if args.burn_in > 0:
        weights.view(args.windows_per_step, args.window_frames)[:, : args.burn_in] = 0
      action_weights = None
      if args.grasp_weight != 1.0:
        action_weights = _grasp_weights(
          expert, args.windows_per_step, args.window_frames, args.grasp_weight
        )
      loss, metrics = compute(
        out, batch, target, expert, cfg, frame_weights=weights,
        action_frame_weights=action_weights,
      )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    metrics["grad_norm"] = float(
      torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], args.grad_clip
      )
    )
    optimizer.step()
    if scheduler is not None:
      scheduler.step()
    metrics["lr"] = optimizer.param_groups[0]["lr"]
    step += 1
    window.append(metrics)
    if step % args.log_every == 0 or step == 1 or step == args.steps:
      row = {"step": step, **_mean(window), "seconds": time.perf_counter() - started}
      window = []
      _write(log, row)
      print(_line("train", row), flush=True)
    if val_set is not None and (step % args.val_every == 0 or step == args.steps):
      row = {
        "step": step,
        **_validate(
          model, val_set, args, device,
          {ep: all_lengths[ep] for ep in val_eps}, val_eps,
        ),
      }
      _write(log, row)
      print(_line("val", row), flush=True)
      _gate(row, cfg.expert_names)
      model.train()
    if step % args.save_every == 0 or step == args.steps:
      extra = {
        "optimizer": optimizer.state_dict(),
        "step": step,
        "unfreeze_last_blocks": cfg.unfreeze_last_blocks,
      }
      folder = save(args.out / "checkpoints" / f"{step:06d}", model, extra)
      last = args.out / "checkpoints" / "last"
      if last.exists():
        shutil.rmtree(last)
      shutil.copytree(folder, last)
      print(f"saved {folder}", flush=True)
  log.close()


@torch.no_grad()
def _validate(
  model: Top1MoEACT,
  dataset: Any,
  args: argparse.Namespace,
  device: torch.device,
  lengths: dict[int, int],
  episodes: list[int],
) -> dict[str, float]:
  """Router-dispatched losses over window batches from validation episodes.

  Windows start with a cold GRU hidden state, as at a rollout's start;
  burn-in frames are included in these metrics (monitoring only, slightly
  pessimistic). There is no cameras-only blind metric in v2: the GRU's
  hidden state makes a memoryless zero-state pass meaningless.
  """
  cfg = model.cfg
  model.eval()
  sampler = _WindowBatchSampler(
    lengths, episodes, args.window_frames, args.windows_per_step, args.val_batches, seed=999
  )
  loader = DataLoader(
    dataset,
    batch_sampler=sampler,
    num_workers=args.num_workers,
    pin_memory=device.type == "cuda",
    persistent_workers=args.num_workers > 0,
  )
  sums: dict[str, float] = {}
  counts: dict[str, int] = {}
  confusion = np.zeros((cfg.num_experts, cfg.num_experts), np.int64)
  for raw in loader:
    batch = _to(raw, device)
    expert = batch[EXPERT].reshape(-1).long()
    with _autocast(device, args.bf16):
      encoded = model.encode(batch, n_windows=args.windows_per_step)
      route_idx = model.route(encoded.route_logits, None)
      out = Output(
        model.decode(encoded.enc_memory, route_idx), encoded.route_logits, route_idx,
        encoded.mu, encoded.log_var, encoded.router_hidden,
      )
      target = model.normalize_action(batch[ACTION].float())
      _loss, metrics = compute(out, batch, target, expert, cfg)
      metrics |= per_expert_l1(out, target, batch.get(ACTION_PAD), cfg.expert_names)
    for key, value in metrics.items():
      if key.startswith("loss/"):
        sums[key] = sums.get(key, 0.0) + value
        counts[key] = counts.get(key, 0) + 1
    guess = out.route_logits.argmax(-1).cpu().numpy()
    np.add.at(confusion, (expert.cpu().numpy(), guess), 1)
  row = {f"val/{key}": sums[key] / counts[key] for key in sums}
  seen = confusion.sum()
  if seen:
    row["val/metrics/route_acc"] = float(np.trace(confusion) / seen)
  for index, name in enumerate(cfg.expert_names):
    labeled = confusion[index].sum()
    row[f"val/count/{name}"] = float(labeled)
    if labeled:
      row[f"val/metrics/route_acc_{name}"] = float(confusion[index, index] / labeled)
  row["val/confusion"] = confusion.tolist()  # type: ignore[assignment]
  return row


def _gate(row: dict[str, Any], names: tuple[str, ...]) -> None:
  accuracies = [row.get(f"val/metrics/route_acc_{name}") for name in names]
  if any(value is None for value in accuracies):
    missing = [name for name, value in zip(names, accuracies, strict=True) if value is None]
    print(f"route gate  no validation samples of {', '.join(missing)}")
    return
  if all(value >= GATE for value in accuracies):
    print(f"route gate  passed: every class over {GATE:.0%}")
  else:
    low = [f"{name} {value:.1%}" for name, value in zip(names, accuracies, strict=True) if value < GATE]
    print(f"route gate  not yet: {', '.join(low)}")


def _grasp_weights(expert: torch.Tensor, windows: int, frames: int, weight: float) -> torch.Tensor:
  """Per-frame action weights: ``weight`` on the 15 frames before a
  pickup->bin switch (descend+close) and the switch frame through +2 lift
  frames, 1 elsewhere (modelv3 ``--grasp-weight``)."""
  ex = expert.reshape(windows, frames)
  out = torch.ones(windows, frames, device=expert.device, dtype=torch.float32)
  switches = ((ex[:, 1:] != ex[:, :-1]) & (ex[:, :-1] == 0)).nonzero()
  for win, idx in switches.tolist():
    at = idx + 1  # first bin-labelled frame in this window
    out[win, max(0, at - 15) : min(frames, at + 3)] = weight
  return out.reshape(-1)


def _expert_weights(root: Path, classes: int) -> tuple[float, ...]:
  """Inverse-frequency router weights from the dataset parquet (modelv3).

  Mean-normalized so the overall router-loss scale matches the unweighted
  ``--route-weight``: ``w_i = N / (classes * count_i)``, then scaled to
  mean 1. Raises (never silently unbalances) if a class is absent.
  """
  import pyarrow.parquet as pq

  files = sorted(root.glob("data/chunk-*/file-*.parquet"))
  if not files:
    raise SystemExit(f"route-balance: no parquet under {root / 'data'}")
  counts = np.zeros(classes, np.int64)
  for path in files:
    column = pq.read_table(path, columns=[EXPERT])[EXPERT].to_numpy().reshape(-1)
    counts += np.bincount(column.astype(np.int64), minlength=classes)[:classes]
  if (counts == 0).any():
    raise SystemExit(f"route-balance: expert counts {counts.tolist()} include an empty class")
  weights = counts.sum() / (classes * counts.astype(np.float64))
  weights = weights / weights.mean()
  print(f"route-balance counts {counts.tolist()}", flush=True)
  return tuple(float(weight) for weight in weights)


def _switch_positions(root: Path, episodes: list[int]) -> dict[int, list[int]]:
  """Local frame indices of pickup->bin switches per episode (modelv3)."""
  import pyarrow.parquet as pq

  files = sorted(root.glob("data/chunk-*/file-*.parquet"))
  wanted = set(episodes)
  switches: dict[int, list[int]] = {ep: [] for ep in episodes}
  cursors: dict[int, int] = {}
  for path in files:
    table = pq.read_table(path, columns=["episode_index", EXPERT])
    ep_col = table.column("episode_index").to_numpy().reshape(-1).astype(np.int64)
    lab_col = table.column(EXPERT).to_numpy().reshape(-1).astype(np.int64)
    # rows are episode-ordered; track per-episode frame counter across chunks
    prev_ep, prev_lab = None, None
    for ep_value, lab in zip(ep_col.tolist(), lab_col.tolist()):
      if ep_value not in wanted:
        continue
      pos = cursors.get(ep_value, 0)
      if prev_ep == ep_value and prev_lab == 0 and lab != 0:
        switches[ep_value].append(pos)
      cursors[ep_value] = pos + 1
      prev_ep, prev_lab = ep_value, lab
  print(f"grasp-window switches: {sum(len(v) for v in switches.values())} over {len(episodes)} eps", flush=True)
  return switches


def _cameras(features: dict[str, Any]) -> list[str]:
  found = [
    key
    for key, feature in features.items()
    if key.startswith("observation.images.") and feature["dtype"] in ("video", "image")
  ]
  if not found:
    raise SystemExit("the dataset has no observation.images.* camera")
  return sorted(found, key=lambda key: (_RANK.get(key.split(".")[-1], 9), key))


class _WindowBatchSampler:
  """Batches of contiguous frame windows, window-major within each batch.

  Windows are sampled uniformly from the given episodes (with replacement
  across steps); each batch yields ``windows`` windows of ``window`` frames
  concatenated in order, which is exactly the layout the GRU router's
  ``n_windows`` expects. Episode frame offsets assume the dataset's rows
  are ordered by the sorted episode list it was built with.
  """

  def __init__(
    self,
    lengths: dict[int, int],
    episodes: list[int],
    window: int,
    windows: int,
    batches: int,
    seed: int,
    switches: dict[int, list[int]] | None = None,
    grasp_prob: float = 0.0,
  ) -> None:
    self.episodes = sorted(episodes)
    self.lengths = lengths
    self.window = window
    self.windows = windows
    self.batches = batches
    self.rng = np.random.default_rng(seed)
    self.switches = switches or {}
    self.grasp_prob = grasp_prob
    self.offsets: dict[int, int] = {}
    start = 0
    for ep in self.episodes:
      self.offsets[ep] = start
      start += lengths[ep]

  def __len__(self) -> int:
    return self.batches

  def __iter__(self):
    for _ in range(self.batches):
      indices: list[int] = []
      for _ in range(self.windows):
        ep = int(self.rng.choice(self.episodes))
        while self.lengths[ep] < self.window:
          ep = int(self.rng.choice(self.episodes))
        if (
          self.grasp_prob > 0
          and self.switches.get(ep)
          and float(self.rng.random()) < self.grasp_prob
        ):
          # grasp-centred window: ends 2 frames after a random switch
          at = int(self.rng.choice(self.switches[ep]))
          first = min(max(0, at - self.window + 3), self.lengths[ep] - self.window)
        else:
          first = int(self.rng.integers(0, self.lengths[ep] - self.window + 1))
        base = self.offsets[ep] + first
        indices.extend(range(base, base + self.window))
      yield indices


def _split(episodes: int, fraction: float, seed: int) -> tuple[list[int], list[int]]:
  """Shuffled episode indices: training, then validation (none for one episode)."""
  order = np.random.default_rng(seed).permutation(episodes).tolist()
  held = 0 if episodes < 2 or fraction <= 0 else max(1, math.ceil(episodes * fraction))
  held = min(held, episodes - 1)
  return sorted(order[held:]), sorted(order[:held])


def _forever(loader: DataLoader) -> Iterator[dict[str, Any]]:
  while True:
    yield from loader


def _to(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
  return {
    key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
    for key, value in batch.items()
  }


def _autocast(device: torch.device, bf16: bool) -> Any:
  return torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda")


def _mean(rows: list[dict[str, float]]) -> dict[str, float]:
  keys = {key for row in rows for key in row if not key.startswith("count/")}
  return {key: float(np.mean([row[key] for row in rows if key in row])) for key in sorted(keys)}


def _line(kind: str, row: dict[str, Any]) -> str:
  shown = ["loss/total", "loss/l1", "loss/kl", "loss/route_ce", "metrics/route_acc"]
  prefix = "val/" if kind == "val" else ""
  parts = [f"{kind} {int(row['step']):7d}"]
  for key in shown:
    value = row.get(prefix + key)
    if value is not None:
      parts.append(f"{key.split('/')[-1]} {value:.4f}")
  if kind == "val":
    for key, value in row.items():
      if key.startswith("val/metrics/route_acc_") or key.startswith("val/loss/l1_"):
        parts.append(f"{key.removeprefix('val/').split('/')[-1]} {value:.3f}")
  return "  ".join(parts)


def _write(handle: Any, row: dict[str, Any]) -> None:
  handle.write(json.dumps(row) + "\n")
  handle.flush()


if __name__ == "__main__":
  main()
