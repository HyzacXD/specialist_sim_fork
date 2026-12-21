"""Every knob of ``Top1MoEACT``, saved beside its weights.

The defaults are the two-handed sort: sixteen state and action numbers (left
then right, ``x y z qw qx qy qz opening`` each) and both wrist films. The sim
traces 360 by 360 pixels; ``image_size`` is the nearest size whole in
DINOv2's 14 pixel patches, a 26 by 26 grid per camera.
"""

from dataclasses import asdict, dataclass, field, fields
from typing import Any

PATCH = 14


@dataclass
class Top1MoEACTConfig:
  state_dim: int = 16
  action_dim: int = 16
  camera_keys: tuple[str, ...] = ("observation.images.left", "observation.images.right")
  image_size: tuple[int, int] = (364, 364)
  """Height and width each frame is resized to, both whole in 14 pixel patches."""

  backbone: str = "facebook/dinov2-with-registers-small"
  backbone_pretrained: bool = True
  """``False`` builds the same ViT-S/14 with random weights, without the hub."""
  unfreeze_last_blocks: int = 0
  """0 keeps DINOv2 frozen (phase 1). 2 trains its last two blocks (phase 2)."""

  chunk_size: int = 100
  n_action_steps: int = 20
  """Actions run from one chunk before the runner predicts again."""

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
  router_state_dropout: float = 0.0
  """While training, the share of samples whose state token the router does not get
  beside the readouts, so the readouts have to tell pickup from sort from the cameras."""

  router_hidden_dim: int = 256
  """GRU hidden width (and summary projection output) for the temporal router."""
  router_layers: int = 2
  """GRU layers in the temporal router."""
  router_readout_dim: int = 128
  """Width between the GRU and the output layer; 0 connects the GRU straight to the logits."""

  use_vae: bool = True
  latent_dim: int = 32
  kl_weight: float = 10.0
  route_weight: float = 0.5

  lr: float = 1e-4
  backbone_lr: float = 1e-5
  weight_decay: float = 1e-4

  expert_names: tuple[str, ...] = field(
    default_factory=lambda: ("pickup", "sort_to_left_bin", "sort_to_right_bin")
  )
  """modelv3 targets ``sort_pile``: ids 0/1/2 are pickup / to-left-bin /
  to-right-bin (``phase.PILE_NAMES``), never the crossed/uncrossed ids."""

  route_class_weights: tuple[float, ...] | None = None
  """Optional per-expert weights on the router cross-entropy, set by
  ``train --route-balance`` from the dataset's label frequencies so the
  minority bin experts are not outvoted by pickup frames. ``None`` is the
  plain mean cross-entropy."""

  def __post_init__(self) -> None:
    self.camera_keys = tuple(self.camera_keys)
    self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
    self.expert_names = tuple(self.expert_names)
    if any(side % PATCH for side in self.image_size):
      raise ValueError(f"image_size {self.image_size} is not whole in {PATCH} pixel patches")
    if self.num_router_tokens < 1:
      raise ValueError("num_router_tokens starts at 1")
    if not 0.0 <= self.router_state_dropout <= 1.0:
      raise ValueError("router_state_dropout is 0 to 1")
    if self.router_hidden_dim < 1 or self.router_layers < 1 or self.router_readout_dim < 0:
      raise ValueError("router GRU sizes are positive (readout_dim may be 0)")
    if len(self.expert_names) != self.num_experts:
      raise ValueError(f"{self.num_experts} experts and {len(self.expert_names)} names")
    if self.route_class_weights is not None:
      self.route_class_weights = tuple(float(weight) for weight in self.route_class_weights)
      if len(self.route_class_weights) != self.num_experts or any(
        weight <= 0 for weight in self.route_class_weights
      ):
        raise ValueError("route_class_weights needs one positive weight per expert")
    if not 1 <= self.n_action_steps <= self.chunk_size:
      raise ValueError(f"n_action_steps is 1 to chunk_size ({self.chunk_size})")
    if self.d_model % self.n_heads:
      raise ValueError("d_model is a whole number of heads")
    if self.d_model % 4:
      raise ValueError("d_model splits into four for the 2D sine embedding")

  @property
  def grid(self) -> tuple[int, int]:
    """Patches down and across one camera."""
    return self.image_size[0] // PATCH, self.image_size[1] // PATCH

  @property
  def visual_tokens(self) -> int:
    rows, cols = self.grid
    return rows * cols * len(self.camera_keys)

  @property
  def encoder_tokens(self) -> int:
    """Router readouts, the latent, the state, and every patch."""
    return self.num_router_tokens + 2 + self.visual_tokens

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)

  @classmethod
  def from_dict(cls, raw: dict[str, Any]) -> Top1MoEACTConfig:
    known = {item.name for item in fields(cls)}
    return cls(**{key: value for key, value in raw.items() if key in known})


def image_size_for(height: int, width: int) -> tuple[int, int]:
  """The patch-whole size nearest a ``height`` by ``width`` frame, keeping its shape."""
  return (
    max(PATCH, round(height / PATCH) * PATCH),
    max(PATCH, round(width / PATCH) * PATCH),
  )
