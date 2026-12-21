"""Build random-weight 8-dim modelv3 checkpoints for eval smoke tests.

Usage (repo root, lerobot venv):
  PYTHONPATH=.:src .venv-lerobot/bin/python -m top1_moe_act.modelv3.smoke_make_ckpt

Writes modelv3/smoke/ckpt_r8 (right camera) and modelv3/smoke/ckpt_rov8
(right+overview), both state/action 8-dim, pile expert names.
"""

from pathlib import Path

import torch

from top1_moe_act.modelv3.config import Top1MoEACTConfig
from top1_moe_act.modelv3.model import Top1MoEACT
from top1_moe_act.modelv3.runner import save

HERE = Path(__file__).parent


def make(name: str, cameras: tuple[str, ...]) -> Path:
  torch.manual_seed(0)
  cfg = Top1MoEACTConfig(
    state_dim=8,
    action_dim=8,
    camera_keys=cameras,
    backbone_pretrained=False,
  )
  model = Top1MoEACT(cfg)
  out = save(HERE / "smoke" / name, model)
  print(f"wrote {out} cameras={cameras} experts={cfg.expert_names}")
  return out


if __name__ == "__main__":
  make("ckpt_r8", ("observation.images.right",))
  make("ckpt_rov8", ("observation.images.right", "observation.images.overview"))
