"""``L1 + kl_weight * KL + route_weight * CE``, and what training logs.

The L1 is the mean over the action steps that are not padding past an
episode's end. The KL is ACT's, summed over the latent and averaged over the
batch. The cross-entropy supervises the router against ``observation.expert_id``.
"""

import torch
from torch import Tensor
from torch.nn import functional as F

from top1_moe_act.modelv3.config import Top1MoEACTConfig
from top1_moe_act.modelv3.model import ACTION_PAD, Output


def l1(
  predicted: Tensor, target: Tensor, pad: Tensor | None, frame_weights: Tensor | None = None
) -> Tensor:
  """Mean absolute error over the steps ``pad`` does not mark.

  ``frame_weights`` (per flattened frame, modelv3 ``--grasp-weight``) weights
  whole frames: grasp-critical descend/close frames count more. With weights
  the mean is over total frame weight (pad-masked steps excluded per frame).
  """
  error = (predicted.float() - target.float()).abs()
  if frame_weights is None:
    if pad is None:
      return error.mean()
    keep = (~pad).unsqueeze(-1).to(error.dtype)
    return (error * keep).sum() / (keep.sum() * error.shape[-1]).clamp_min(1.0)
  weights = frame_weights.reshape(-1).to(error.dtype)
  if pad is None:
    per_frame = error.mean(dim=(1, 2))
    return (per_frame * weights).sum() / weights.sum().clamp_min(1.0)
  keep = (~pad).unsqueeze(-1).to(error.dtype)
  w = weights[:, None, None]
  return (error * keep * w).sum() / ((keep * w).sum() * error.shape[-1]).clamp_min(1.0)


def kl(mu: Tensor, log_var: Tensor) -> Tensor:
  return (-0.5 * (1 + log_var - mu.pow(2) - log_var.exp())).sum(-1).mean()


def route_metrics(
  logits: Tensor, expert: Tensor, names: tuple[str, ...], mask: Tensor | None = None
) -> dict[str, float]:
  """Overall and per-class route accuracy, and how many samples of each class.

  With ``mask`` (bool, per flattened frame) only masked frames count, so
  GRU burn-in frames can be excluded from the reported accuracy.
  """
  guess = logits.argmax(dim=-1)
  if mask is not None:
    guess, expert = guess[mask], expert[mask]
  metrics = {"metrics/route_acc": float((guess == expert).float().mean()) if len(guess) else 0.0}
  for index, name in enumerate(names):
    mask = expert == index
    count = int(mask.sum())
    metrics[f"count/{name}"] = float(count)
    if count:
      metrics[f"metrics/route_acc_{name}"] = float((guess[mask] == index).float().mean())
  return metrics


def compute(
  out: Output,
  batch: dict[str, Tensor],
  normalized_target: Tensor,
  expert: Tensor | None,
  cfg: Top1MoEACTConfig,
  frame_weights: Tensor | None = None,
  action_frame_weights: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
  """The total loss and its parts. ``normalized_target`` is ``batch["action"]`` normalized.

  ``frame_weights`` (per flattened frame) weights the router cross-entropy
  only -- the v2 trainer zeroes each window's burn-in prefix there, so the
  GRU is not scored on frames whose hidden state is still cold.
  ``action_frame_weights`` (modelv3) instead weights the action L1 per frame.
  """
  action_l1 = l1(out.actions, normalized_target, batch.get(ACTION_PAD), action_frame_weights)
  total = action_l1
  metrics = {"loss/l1": float(action_l1.detach())}
  if out.mu is not None and out.log_var is not None:
    kl_loss = kl(out.mu, out.log_var)
    total = total + cfg.kl_weight * kl_loss
    metrics["loss/kl"] = float(kl_loss.detach())
  if expert is not None:
    expert = expert.reshape(-1).long()
    per_frame = F.cross_entropy(out.route_logits.float(), expert, reduction="none")
    if cfg.route_class_weights is not None:
      # modelv3 (--route-balance): pickup frames dominate a pile episode, so
      # weight each frame by its expert's inverse-frequency weight; the mean
      # is over total weight, burn-in masking included.
      class_weights = torch.tensor(
        cfg.route_class_weights, dtype=per_frame.dtype, device=per_frame.device
      )
      weights = class_weights[expert]
      if frame_weights is not None:
        weights = weights * frame_weights.reshape(-1).to(per_frame.dtype)
        mask = frame_weights.reshape(-1) > 0
      else:
        mask = None
      ce = (per_frame * weights).sum() / weights.sum().clamp_min(1.0)
    elif frame_weights is not None:
      weights = frame_weights.reshape(-1).to(per_frame.dtype)
      ce = (per_frame * weights).sum() / weights.sum().clamp_min(1.0)
      mask = weights > 0
    else:
      ce = per_frame.mean()
      mask = None
    total = total + cfg.route_weight * ce
    metrics["loss/route_ce"] = float(ce.detach())
    metrics |= route_metrics(out.route_logits.detach(), expert, cfg.expert_names, mask)
  metrics["loss/total"] = float(total.detach())
  return total, metrics


def per_expert_l1(
  out: Output, normalized_target: Tensor, pad: Tensor | None, names: tuple[str, ...]
) -> dict[str, float]:
  """The L1 of the samples each expert decoded."""
  metrics = {}
  for index, name in enumerate(names):
    mask = out.route_idx == index
    if not bool(mask.any()):
      continue
    with torch.no_grad():
      metrics[f"loss/l1_{name}"] = float(
        l1(out.actions[mask], normalized_target[mask], None if pad is None else pad[mask])
      )
  return metrics
