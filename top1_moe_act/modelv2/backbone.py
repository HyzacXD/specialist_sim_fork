"""DINOv2 with registers as the vision encoder, one shared ViT for every camera.

A frame is resized to ``image_size`` (bilinear, no crop: a crop clips the boxes
at the fisheye's edge), normalized with ImageNet's mean and std, and run
through the ViT. ``[CLS]`` and the register tokens are dropped, the patch grid
is projected to ``d_model`` by a 1 x 1 convolution, and each patch gets a fixed
2D sine position and its camera's learned embedding.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from top1_moe_act.modelv2.config import PATCH, Top1MoEACTConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sine_2d(rows: int, cols: int, dim: int, temperature: float = 10000.0) -> Tensor:
  """DETR's 2D sine embedding, ``(rows * cols, dim)``: half for y, half for x."""
  quarter = dim // 4
  frequency = temperature ** (torch.arange(quarter, dtype=torch.float32) / quarter)
  y = (torch.arange(rows, dtype=torch.float32) + 0.5) / rows * 2 * math.pi
  x = (torch.arange(cols, dtype=torch.float32) + 0.5) / cols * 2 * math.pi
  y = y[:, None] / frequency[None]
  x = x[:, None] / frequency[None]
  y_embed = torch.cat([y.sin(), y.cos()], dim=-1)[:, None, :].expand(rows, cols, 2 * quarter)
  x_embed = torch.cat([x.sin(), x.cos()], dim=-1)[None, :, :].expand(rows, cols, 2 * quarter)
  return torch.cat([y_embed, x_embed], dim=-1).reshape(rows * cols, 4 * quarter)


def _vit(cfg: Top1MoEACTConfig) -> nn.Module:
  from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

  if cfg.backbone_pretrained:
    return Dinov2WithRegistersModel.from_pretrained(cfg.backbone)
  # ViT-S/14 with four registers, the shape of dinov2-with-registers-small.
  small = Dinov2WithRegistersConfig(
    hidden_size=384,
    num_hidden_layers=12,
    num_attention_heads=6,
    mlp_ratio=4,
    num_register_tokens=4,
    patch_size=PATCH,
    image_size=518,
    layerscale_value=1.0,
  )
  return Dinov2WithRegistersModel(small)


class DINOv2Backbone(nn.Module):
  """Every camera's patches as encoder tokens, ``(visual_tokens, B, d_model)``."""

  def __init__(self, cfg: Top1MoEACTConfig) -> None:
    super().__init__()
    self.cfg = cfg
    self.vit = _vit(cfg)
    vit_cfg = self.vit.config
    if vit_cfg.patch_size != PATCH:
      raise ValueError(f"{cfg.backbone} has {vit_cfg.patch_size} pixel patches, not {PATCH}")
    self.skip = 1 + int(getattr(vit_cfg, "num_register_tokens", 0))
    self.proj = nn.Conv2d(vit_cfg.hidden_size, cfg.d_model, kernel_size=1)
    self.cam_embed = nn.Embedding(len(cfg.camera_keys), cfg.d_model)
    rows, cols = cfg.grid
    self.register_buffer("pos", sine_2d(rows, cols, cfg.d_model)[:, None, :], persistent=False)
    self.register_buffer(
      "mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
    )
    self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
    self.freeze(cfg.unfreeze_last_blocks)

  def freeze(self, unfreeze_last_blocks: int) -> None:
    """Freeze the ViT, then let its last ``unfreeze_last_blocks`` blocks and final norm train."""
    self.unfrozen = int(unfreeze_last_blocks)
    for parameter in self.vit.parameters():
      parameter.requires_grad_(False)
    if self.unfrozen > 0:
      for block in self.vit.encoder.layer[-self.unfrozen :]:
        for parameter in block.parameters():
          parameter.requires_grad_(True)
      for parameter in self.vit.layernorm.parameters():
        parameter.requires_grad_(True)

  def train(self, mode: bool = True) -> DINOv2Backbone:
    super().train(mode)
    if self.unfrozen == 0:
      self.vit.eval()
    return self

  def vit_parameters(self) -> list[nn.Parameter]:
    return [parameter for parameter in self.vit.parameters() if parameter.requires_grad]

  def head_parameters(self) -> list[nn.Parameter]:
    return [*self.proj.parameters(), *self.cam_embed.parameters()]

  def feature_map(self, image: Tensor) -> Tensor:
    """One camera, ``(B, 3, H, W)`` in ``[0, 1]``, as ``(B, d_model, rows, cols)``."""
    rows, cols = self.cfg.grid
    if tuple(image.shape[-2:]) != self.cfg.image_size:
      image = F.interpolate(
        image, size=self.cfg.image_size, mode="bilinear", align_corners=False
      )
    pixels = (image - self.mean) / self.std
    if self.unfrozen == 0:
      with torch.no_grad():
        hidden = self.vit(pixel_values=pixels).last_hidden_state
    else:
      hidden = self.vit(pixel_values=pixels).last_hidden_state
    patches = hidden[:, self.skip :, :]
    if patches.shape[1] != rows * cols:
      raise RuntimeError(f"the ViT returned {patches.shape[1]} patches, expected {rows * cols}")
    grid = patches.transpose(1, 2).reshape(len(image), -1, rows, cols)
    return self.proj(grid.to(self.proj.weight.dtype))

  def forward(self, images: list[Tensor]) -> Tensor:
    tokens = []
    for index, image in enumerate(images):
      mapped = self.feature_map(image).flatten(2).permute(2, 0, 1)
      tokens.append(mapped + self.pos.to(mapped.dtype) + self.cam_embed.weight[index])
    return torch.cat(tokens, dim=0)
