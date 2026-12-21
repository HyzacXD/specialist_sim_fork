"""``Top1MoEACT`` behind lerobot's ``PreTrainedConfig`` and ``PreTrainedPolicy``.

Importing this registers the ``top1_moe_act`` policy type with draccus, so a
config can name it. It is not wired into ``lerobot.policies.factory``, so
``lerobot-train --policy.type=top1_moe_act`` needs the factory taught about it
first; ``top1_moe_act.train`` trains without lerobot's loop.

The model normalizes state and actions itself, from ``dataset_stats``, and
reads raw ``[0, 1]`` images, so ``normalization_mapping`` is identity for every
feature and any pre/post processor must leave them alone. ``forward`` takes
``observation.expert_id`` as the router's label and teacher-forces the dispatch;
``select_action`` routes by argmax, held for ``switch_after`` frames before an
expert changes, and drops an env's queued actions or ensemble when it does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch
from torch import Tensor

try:
  from lerobot.configs import NormalizationMode, PreTrainedConfig
  from lerobot.optim import AdamWConfig
  from lerobot.policies.pretrained import PreTrainedPolicy
except ImportError as error:
  raise ImportError(
    "top1_moe_act.lerobot_wrapper needs lerobot; run it with .venv-lerobot/bin/python"
  ) from error

from top1_moe_act.config import Top1MoEACTConfig, image_size_for
from top1_moe_act.loss import compute
from top1_moe_act.model import ACTION, EXPERT, Top1MoEACT
from top1_moe_act.runner import MoERunner

_SIDES = {"left": 0, "right": 1}


@PreTrainedConfig.register_subclass("top1_moe_act")
@dataclass
class Top1MoEACTPolicyConfig(PreTrainedConfig):
  chunk_size: int = 100
  n_action_steps: int = 20
  flush_on_switch: bool = True
  temporal_ensemble_coeff: float | None = None
  switch_after: int = 1

  backbone: str = "facebook/dinov2-with-registers-small"
  backbone_pretrained: bool = True
  unfreeze_last_blocks: int = 0

  d_model: int = 512
  n_heads: int = 8
  dim_feedforward: int = 2048
  dropout: float = 0.1
  n_encoder_layers: int = 4
  n_decoder_layers: int = 4
  n_vae_encoder_layers: int = 4
  num_router_tokens: int = 3
  num_experts: int = 3
  router_hidden: int = 256
  router_state_dropout: float = 0.5

  use_vae: bool = True
  latent_dim: int = 32
  kl_weight: float = 10.0
  route_weight: float = 0.5

  optimizer_lr: float = 1e-4
  optimizer_lr_backbone: float = 1e-5
  optimizer_weight_decay: float = 1e-4

  normalization_mapping: dict[str, NormalizationMode] = field(
    default_factory=lambda: {
      "VISUAL": NormalizationMode.IDENTITY,
      "STATE": NormalizationMode.IDENTITY,
      "ACTION": NormalizationMode.IDENTITY,
    }
  )

  def __post_init__(self) -> None:
    super().__post_init__()
    if not 1 <= self.n_action_steps <= self.chunk_size:
      raise ValueError(f"n_action_steps is 1 to chunk_size ({self.chunk_size})")

  def get_optimizer_preset(self) -> AdamWConfig:
    return AdamWConfig(lr=self.optimizer_lr, weight_decay=self.optimizer_weight_decay)

  def get_scheduler_preset(self) -> None:
    return None

  def validate_features(self) -> None:
    if not self.image_features:
      raise ValueError("Top1MoEACT reads at least one camera")
    if self.robot_state_feature is None:
      raise ValueError("Top1MoEACT reads observation.state")
    if EXPERT in self.input_features:
      raise ValueError(f"{EXPERT} is the router's label, never an input feature")

  @property
  def observation_delta_indices(self) -> None:
    return None

  @property
  def action_delta_indices(self) -> list[int]:
    return list(range(self.chunk_size))

  @property
  def reward_delta_indices(self) -> None:
    return None

  def to_moe(self) -> Top1MoEACTConfig:
    """The model's own config, sized from the features."""
    self.validate_features()
    keys = sorted(self.image_features, key=lambda key: _SIDES.get(key.rsplit(".", 1)[-1], 2))
    _channels, height, width = self.image_features[keys[0]].shape
    state = self.robot_state_feature
    action = self.action_feature
    assert state is not None and action is not None
    return Top1MoEACTConfig(
      state_dim=int(state.shape[0]),
      action_dim=int(action.shape[0]),
      camera_keys=tuple(keys),
      image_size=image_size_for(int(height), int(width)),
      backbone=self.backbone,
      backbone_pretrained=self.backbone_pretrained,
      unfreeze_last_blocks=self.unfreeze_last_blocks,
      chunk_size=self.chunk_size,
      n_action_steps=self.n_action_steps,
      d_model=self.d_model,
      n_heads=self.n_heads,
      dim_feedforward=self.dim_feedforward,
      dropout=self.dropout,
      n_encoder_layers=self.n_encoder_layers,
      n_decoder_layers=self.n_decoder_layers,
      n_vae_encoder_layers=self.n_vae_encoder_layers,
      num_router_tokens=self.num_router_tokens,
      num_experts=self.num_experts,
      router_hidden=self.router_hidden,
      router_state_dropout=self.router_state_dropout,
      use_vae=self.use_vae,
      latent_dim=self.latent_dim,
      kl_weight=self.kl_weight,
      route_weight=self.route_weight,
      lr=self.optimizer_lr,
      backbone_lr=self.optimizer_lr_backbone,
      weight_decay=self.optimizer_weight_decay,
    )


class Top1MoEACTPolicy(PreTrainedPolicy):
  config_class: ClassVar[type[PreTrainedConfig]] = Top1MoEACTPolicyConfig
  name: ClassVar[str] = "top1_moe_act"

  def __init__(
    self, config: Top1MoEACTPolicyConfig, dataset_stats: dict[str, dict[str, Any]] | None = None
  ) -> None:
    super().__init__(config)
    self.config: Top1MoEACTPolicyConfig = config
    self.model = Top1MoEACT(config.to_moe())
    if dataset_stats is not None:
      self.model.set_stats(dataset_stats)
    self._runner: MoERunner | None = None

  def get_optim_params(self) -> list[dict[str, object]]:
    return self.model.parameter_groups()

  def _queue(self) -> MoERunner:
    if self._runner is None:
      self._runner = MoERunner(
        self.model,
        self.config.n_action_steps,
        flush_on_switch=self.config.flush_on_switch,
        bf16=self.config.use_amp,
        ensemble_coeff=self.config.temporal_ensemble_coeff,
        switch_after=self.config.switch_after,
      )
    return self._runner

  def reset(self) -> None:
    if self._runner is not None:
      self._runner.reset()

  def drop_queued_actions(self) -> None:
    self.reset()

  def count_queued_actions(self) -> int:
    if self._runner is None:
      return 0
    return sum(len(queue) for queue in self._runner._queues)

  def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
    expert = batch.get(EXPERT)
    if expert is not None:
      expert = expert.reshape(-1).long()
    out = self.model(batch, phase_gt=expert)
    target = self.model.normalize_action(batch[ACTION].float())
    return compute(out, batch, target, expert, self.model.cfg)

  @torch.no_grad()
  def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
    del kwargs
    chunks, _route = self.model.predict(batch)
    return chunks

  @torch.no_grad()
  def select_action(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
    del kwargs
    device = self.model.action_mean.device
    return self._queue().step(batch).to(device)
