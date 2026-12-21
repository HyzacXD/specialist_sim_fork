"""Average several modelv3 checkpoints into one ("model soup").

All inputs must share the same config (checked). Floating tensors are
averaged; non-floating buffers (none expected beyond stats) come from the
first checkpoint. Optimizer state is dropped. The result loads with
``top1_moe_act.modelv3.eval`` exactly like a training checkpoint.

Usage (repo root, lerobot venv):
  PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.soup \
    OUT CKPT1 CKPT2 [CKPT3 ...]
"""

import json
import sys
from pathlib import Path

import torch

from top1_moe_act.modelv3.config import Top1MoEACTConfig
from top1_moe_act.modelv3.model import Top1MoEACT
from top1_moe_act.modelv3.runner import save

CONFIG = "config.json"
WEIGHTS = "model.pt"


def main() -> None:
  if len(sys.argv) < 4:
    raise SystemExit("usage: soup.py OUT CKPT1 CKPT2 [CKPT3 ...]")
  out = Path(sys.argv[1])
  folders = [Path(arg) for arg in sys.argv[2:]]
  cfgs = [json.loads((folder / CONFIG).read_text()) for folder in folders]
  if any(cfg != cfgs[0] for cfg in cfgs[1:]):
    raise SystemExit("checkpoint configs differ; a soup needs one config")
  cfg = Top1MoEACTConfig.from_dict(cfgs[0])
  cfg.backbone_pretrained = False
  model = Top1MoEACT(cfg)
  averaged: dict[str, torch.Tensor] = {}
  for folder in folders:
    saved = torch.load(folder / WEIGHTS, map_location="cpu", weights_only=False)
    state = saved["state_dict"]
    for key, value in state.items():
      value = value.detach().clone().float()
      averaged[key] = value if key not in averaged else averaged[key] + value
  for key in averaged:
    averaged[key] = averaged[key] / len(folders)
  first = torch.load(folders[0] / WEIGHTS, map_location="cpu", weights_only=False)["state_dict"]
  for key, value in first.items():
    if not averaged[key].is_floating_point():
      averaged[key] = value.detach().clone()
  model.load_state_dict(averaged)
  save(out, model)
  (out / "soup_info.json").write_text(
    json.dumps({"sources": [str(folder) for folder in folders]}, indent=2) + "\n"
  )
  print(f"soup of {len(folders)} -> {out}")


if __name__ == "__main__":
  main()
