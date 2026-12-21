"""Teacher-forced shadow evaluation: feed recorded dataset frames to the
policy one by one (runner with ensemble, as in rollout) and compare each
executed action against the recorded action: xyz error (mm), rotation error
(deg), opening error. Aggregated overall and by frames-to-grasp-switch.

Usage (repo root, lerobot venv):
  PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.shadow_eval \
    CKPT --episodes 0 1 2 --dataset lerobotdata/sortpile_rightov
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from top1_moe_act.modelv3.runner import MoERunner, load


def quat_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  dot = np.abs(np.sum(a[..., 3:7] * b[..., 3:7], axis=-1))
  return np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--dataset", type=Path, default=Path("lerobotdata/sortpile_rightov"))
  parser.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2])
  parser.add_argument("--coeff", type=float, default=0.1)
  parser.add_argument("--n-action-steps", type=int, default=None, help="if set, no ensemble; execute this many steps per chunk")
  parser.add_argument("--switch-after", type=int, default=5)
  args = parser.parse_args()

  from lerobot.datasets.lerobot_dataset import LeRobotDataset

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  model = load(args.checkpoint, device)
  cfg = model.cfg
  if args.n_action_steps is not None:
    runner = MoERunner(model, args.n_action_steps, flush_on_switch=True, bf16=True,
                       ensemble_coeff=None, switch_after=args.switch_after)
  else:
    runner = MoERunner(model, None, flush_on_switch=True, bf16=True,
                       ensemble_coeff=args.coeff, switch_after=args.switch_after)
  ds = LeRobotDataset(f"local/{args.dataset.name}", root=args.dataset)
  rows_err, rows_ang, rows_open, rows_phase, rows_to_switch = [], [], [], [], []
  for ep in args.episodes:
    first = int(ds.meta.episodes[ep]["dataset_from_index"])
    last = int(ds.meta.episodes[ep]["dataset_to_index"])
    runner.reset([0])
    labels = []
    for index in range(first, last):
      item = ds[index]
      labels.append(int(item["observation.expert_id"].reshape(-1)[0]))
      batch = {"observation.state": item["observation.state"].float().unsqueeze(0)}
      for key in cfg.camera_keys:
        batch[key] = item[key].float().unsqueeze(0)
      with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda:0"):
        pred = runner.step(batch).numpy()[0]
      rec = item["action"].numpy().astype(np.float64)
      rows_err.append(np.linalg.norm(pred[:3] - rec[:3]) * 1000)
      rows_ang.append(float(quat_angle_deg(pred[None], rec[None])[0]))
      rows_open.append(abs(float(pred[7] - rec[7])))
      # frames until next pickup->bin switch (negative after switch: use phase)
      rows_phase.append(labels[-1])
    labels = np.array(labels)
    to_switch = np.full(len(labels), 999)
    nxt = 999
    for i in range(len(labels) - 1, -1, -1):
      if i + 1 < len(labels) and labels[i] == 0 and labels[i + 1] != 0:
        nxt = 0
      to_switch[i] = nxt
      if nxt < 999:
        nxt += 1
    rows_to_switch.extend(to_switch.tolist())
    print(f"episode {ep}: {last-first} frames done")
  err = np.array(rows_err); ang = np.array(rows_ang); opn = np.array(rows_open)
  tts = np.array(rows_to_switch); phase = np.array(rows_phase)
  def show(name, mask):
    if mask.sum() == 0:
      print(f"{name}: n=0"); return
    print(f"{name}: n={int(mask.sum())} xyz_err_mm p50={np.percentile(err[mask],50):.1f} p90={np.percentile(err[mask],90):.1f} | rot_deg p50={np.percentile(ang[mask],50):.1f} p90={np.percentile(ang[mask],90):.1f} | open_err p50={np.percentile(opn[mask],50):.3f}")
  show("ALL", np.ones(len(err), bool))
  show("pickup", phase == 0)
  for lo, hi in [(0, 3), (3, 10), (10, 20), (20, 40), (40, 100)]:
    show(f"pickup {lo}-{hi}f before grasp switch", (phase == 0) & (tts >= lo) & (tts < hi))
  show("bin frames", phase > 0)


if __name__ == "__main__":
  main()
