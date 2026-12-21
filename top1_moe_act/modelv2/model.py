"""``Top1MoEACT``: ACT's chunked decoder contract, split into three experts.

Sequence through the shared encoder, ``(tokens, B, d_model)``::

  [route_cls, route_left, route_right, z, state, cam0 patches..., cam1 patches...]

The three router readouts come back as ``h_router``. Everything after them is
``enc_memory``, which the chosen expert cross-attends. The router reads the
three readouts and the state token as it went in, so gripper proprioception
reaches it without passing through the encoder.

Training with ``phase_gt`` sends each sample to its labeled expert; the router
learns from cross-entropy beside it. Otherwise each sample goes to the argmax
of the router. ``phase_gt`` never enters the encoder.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from top1_moe_act.modelv2.backbone import DINOv2Backbone
from top1_moe_act.modelv2.config import Top1MoEACTConfig

STATE = "observation.state"
ACTION = "action"
ACTION_PAD = "action_is_pad"
EXPERT = "observation.expert_id"


def _encoder(cfg: Top1MoEACTConfig, layers: int) -> nn.TransformerEncoder:
  layer = nn.TransformerEncoderLayer(
    cfg.d_model,
    cfg.n_heads,
    cfg.dim_feedforward,
    cfg.dropout,
    activation="gelu",
    norm_first=True,
  )
  return nn.TransformerEncoder(
    layer, layers, norm=nn.LayerNorm(cfg.d_model), enable_nested_tensor=False
  )


def sine_1d(positions: int, dim: int) -> Tensor:
  """The transformer's fixed sine embedding, ``(positions, dim)``."""
  position = torch.arange(positions, dtype=torch.float32)[:, None]
  frequency = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-9.210340371976184 / dim))
  table = torch.zeros(positions, dim)
  table[:, 0::2] = torch.sin(position * frequency)
  table[:, 1::2] = torch.cos(position * frequency)
  return table


class CVAEEncoder(nn.Module):
  """ACT's style encoder: ``[cls, state, actions...]`` to the latent's mean and log variance."""

  def __init__(self, cfg: Top1MoEACTConfig) -> None:
    super().__init__()
    self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
    self.state_proj = nn.Linear(cfg.state_dim, cfg.d_model)
    self.action_proj = nn.Linear(cfg.action_dim, cfg.d_model)
    self.encoder = _encoder(cfg, cfg.n_vae_encoder_layers)
    self.latent_out = nn.Linear(cfg.d_model, 2 * cfg.latent_dim)
    self.register_buffer(
      "pos", sine_1d(cfg.chunk_size + 2, cfg.d_model)[:, None, :], persistent=False
    )
    nn.init.normal_(self.cls, std=0.02)
    self.latent_dim = cfg.latent_dim

  def forward(self, state: Tensor, actions: Tensor, pad: Tensor) -> tuple[Tensor, Tensor]:
    batch = len(state)
    tokens = torch.cat(
      [
        self.cls.expand(-1, batch, -1),
        self.state_proj(state)[None],
        self.action_proj(actions).transpose(0, 1),
      ]
    )
    tokens = tokens + self.pos[: len(tokens)].to(tokens.dtype)
    keep = torch.zeros(batch, 2, dtype=torch.bool, device=state.device)
    out = self.encoder(tokens, src_key_padding_mask=torch.cat([keep, pad], dim=1))
    params = self.latent_out(out[0]).float()
    return params[:, : self.latent_dim], params[:, self.latent_dim :]


class SharedEncoder(nn.Module):
  """The router readouts, latent, state and patches through one transformer encoder."""

  def __init__(self, cfg: Top1MoEACTConfig) -> None:
    super().__init__()
    self.readouts = cfg.num_router_tokens
    self.router_tokens = nn.Parameter(torch.zeros(cfg.num_router_tokens, 1, cfg.d_model))
    self.latent_proj = nn.Linear(cfg.latent_dim, cfg.d_model)
    self.state_proj = nn.Linear(cfg.state_dim, cfg.d_model)
    self.token_embed = nn.Embedding(cfg.num_router_tokens + 2, cfg.d_model)
    self.encoder = _encoder(cfg, cfg.n_encoder_layers)
    nn.init.normal_(self.router_tokens, std=0.02)

  def forward(self, state: Tensor, latent: Tensor, visual: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``h_router (readouts, B, D)``, ``enc_memory (tokens - readouts, B, D)``, and the
    state token as it went in, ``(B, D)``."""
    batch = len(state)
    state_tok = self.state_proj(state)
    front = torch.cat(
      [
        self.router_tokens.expand(-1, batch, -1),
        self.latent_proj(latent)[None],
        state_tok[None],
      ]
    )
    front = front + self.token_embed.weight[:, None, :]
    memory = self.encoder(torch.cat([front.to(visual.dtype), visual]))
    return memory[: self.readouts], memory[self.readouts :], state_tok


class GRUTemporalRouter(nn.Module):
  """Temporal router: a GRU over per-frame [readouts | state-token] summaries.

  This replaces the memoryless MLP router of v1. Frames arrive window-major
  (``n_windows`` contiguous windows of ``seq`` frames each, flattened); the
  GRU runs over each window's frames in order and emits one logit per frame.
  At inference the runner feeds one frame per call with the hidden state
  carried across calls (``n_windows`` = number of envs, ``seq`` = 1).

  While training, ``router_state_dropout`` of the frames get a zero state
  token (per frame), so the readouts cannot leave pickup against sort to
  the gripper's opening alone. The recurrent math runs in fp32 regardless
  of autocast, so the hidden state's dtype is stable train-to-inference.
  """

  def __init__(self, cfg: Top1MoEACTConfig) -> None:
    super().__init__()
    self.state_dropout = cfg.router_state_dropout
    self.hidden_dim = cfg.router_hidden_dim
    self.num_layers = cfg.router_layers
    width = (cfg.num_router_tokens + 1) * cfg.d_model
    self.proj = nn.Linear(width, cfg.router_hidden_dim)
    self.gru = nn.GRU(
      cfg.router_hidden_dim,
      cfg.router_hidden_dim,
      num_layers=cfg.router_layers,
      batch_first=True,
      dropout=cfg.dropout if cfg.router_layers > 1 else 0.0,
    )
    if cfg.router_readout_dim > 0:
      self.readout = nn.Sequential(nn.Linear(cfg.router_hidden_dim, cfg.router_readout_dim), nn.GELU())
      out_dim = cfg.router_readout_dim
    else:
      self.readout = nn.Identity()
      out_dim = cfg.router_hidden_dim
    self.out = nn.Linear(out_dim, cfg.num_experts)

  def init_hidden(self, batch: int, device: torch.device) -> Tensor:
    return torch.zeros(self.num_layers, batch, self.hidden_dim, device=device)

  def forward(
    self,
    h_router: Tensor,
    enc_memory: Tensor,
    state_tok: Tensor,
    hidden: Tensor | None = None,
    n_windows: int = 1,
  ) -> tuple[Tensor, Tensor]:
    del enc_memory
    readouts = h_router.transpose(0, 1).flatten(1)
    state = state_tok.to(readouts.dtype)
    if self.training and self.state_dropout > 0:
      keep = torch.rand(len(state), 1, device=state.device) >= self.state_dropout
      state = state * keep.to(state.dtype)
    summary = torch.cat([readouts, state], dim=-1).float()
    batch = len(summary)
    if batch % n_windows:
      raise ValueError(f"{batch} frames do not split into {n_windows} windows")
    seq = batch // n_windows
    with torch.autocast(device_type=summary.device.type, enabled=False):
      y, hidden = self.gru(self.proj(summary.view(n_windows, seq, -1)), hidden)
      logits = self.out(self.readout(y))
    return logits.reshape(batch, -1), hidden


# The v2 router *is* the temporal one; the alias keeps any v1-shaped call
# site (``model.router(...)``) working at the cost of the new signature.
Top1Router = GRUTemporalRouter


class ExpertDecoder(nn.Module):
  """One expert: its own action queries cross-attending the encoder memory."""

  def __init__(self, cfg: Top1MoEACTConfig) -> None:
    super().__init__()
    self.queries = nn.Embedding(cfg.chunk_size, cfg.d_model)
    layer = nn.TransformerDecoderLayer(
      cfg.d_model,
      cfg.n_heads,
      cfg.dim_feedforward,
      cfg.dropout,
      activation="gelu",
      norm_first=True,
    )
    self.decoder = nn.TransformerDecoder(layer, cfg.n_decoder_layers, norm=nn.LayerNorm(cfg.d_model))

  def forward(self, memory: Tensor) -> Tensor:
    """``memory (S, b, D)`` to ``(chunk_size, b, D)``."""
    queries = self.queries.weight[:, None, :].expand(-1, memory.shape[1], -1)
    return self.decoder(queries.to(memory.dtype), memory)


@dataclass
class Encoded:
  h_router: Tensor
  enc_memory: Tensor
  state_tok: Tensor
  route_logits: Tensor
  mu: Tensor | None
  log_var: Tensor | None
  router_hidden: Tensor | None = None
  """GRU hidden state after this batch's last frame, for the next call."""


@dataclass
class Output:
  actions: Tensor
  """Normalized, ``(B, chunk_size, action_dim)``."""
  route_logits: Tensor
  route_idx: Tensor
  mu: Tensor | None
  log_var: Tensor | None
  router_hidden: Tensor | None = None
  """GRU hidden state after this batch's last frame, for the next call."""


class Top1MoEACT(nn.Module):
  def __init__(self, cfg: Top1MoEACTConfig) -> None:
    super().__init__()
    self.cfg = cfg
    self.backbone = DINOv2Backbone(cfg)
    self.cvae = CVAEEncoder(cfg) if cfg.use_vae else None
    self.shared = SharedEncoder(cfg)
    self.router = Top1Router(cfg)
    self.experts = nn.ModuleList([ExpertDecoder(cfg) for _ in range(cfg.num_experts)])
    self.action_head = nn.Linear(cfg.d_model, cfg.action_dim)
    for name, dim in (("state", cfg.state_dim), ("action", cfg.action_dim)):
      self.register_buffer(f"{name}_mean", torch.zeros(dim))
      self.register_buffer(f"{name}_std", torch.ones(dim))
    for module in (self.shared.encoder, *self.experts):
      for parameter in module.parameters():
        if parameter.dim() > 1:
          nn.init.xavier_uniform_(parameter)

  def set_stats(self, stats: dict[str, dict[str, Tensor]]) -> None:
    """Mean and std of ``observation.state`` and ``action`` from the dataset."""
    for name, key in (("state", STATE), ("action", ACTION)):
      mean = torch.as_tensor(stats[key]["mean"], dtype=torch.float32).reshape(-1)
      std = torch.as_tensor(stats[key]["std"], dtype=torch.float32).reshape(-1)
      getattr(self, f"{name}_mean").copy_(mean)
      getattr(self, f"{name}_std").copy_(std.clamp_min(1e-6))

  def normalize_state(self, state: Tensor) -> Tensor:
    return (state - self.state_mean) / self.state_std

  def normalize_action(self, action: Tensor) -> Tensor:
    return (action - self.action_mean) / self.action_std

  def unnormalize_action(self, action: Tensor) -> Tensor:
    return action * self.action_std + self.action_mean

  def encode(
    self, batch: dict[str, Tensor], router_hidden: Tensor | None = None, n_windows: int = 1
  ) -> Encoded:
    """The shared half: patches, latent, encoder and router logits.

    ``batch`` frames are laid out window-major when ``n_windows > 1``:
    window 0's frames first, then window 1's, and so on.
    """
    cfg = self.cfg
    state = self.normalize_state(batch[STATE].float())
    mu = log_var = None
    if self.cvae is not None and self.training and ACTION in batch:
      actions = self.normalize_action(batch[ACTION].float())
      pad = batch.get(ACTION_PAD)
      if pad is None:
        pad = torch.zeros(actions.shape[:2], dtype=torch.bool, device=actions.device)
      mu, log_var = self.cvae(state, actions, pad)
      latent = mu + (0.5 * log_var).exp() * torch.randn_like(mu)
    else:
      latent = torch.zeros(len(state), cfg.latent_dim, device=state.device)
    visual = self.backbone([batch[key] for key in cfg.camera_keys])
    h_router, enc_memory, state_tok = self.shared(state, latent, visual)
    logits, router_hidden = self.router(h_router, enc_memory, state_tok, router_hidden, n_windows)
    return Encoded(h_router, enc_memory, state_tok, logits, mu, log_var, router_hidden)

  def decode(self, enc_memory: Tensor, route_idx: Tensor) -> Tensor:
    """Each sample through its one expert, then the action head: ``(B, chunk, action_dim)``.

    Only the samples routed to an expert run through it; an expert with none
    is skipped.
    """
    batch = enc_memory.shape[1]
    out: Tensor | None = None
    for index, expert in enumerate(self.experts):
      chosen = torch.nonzero(route_idx == index, as_tuple=False).flatten()
      if chosen.numel() == 0:
        continue
      decoded = expert(enc_memory.index_select(1, chosen))
      if out is None:
        out = decoded.new_zeros(decoded.shape[0], batch, decoded.shape[2])
      out = out.index_copy(1, chosen, decoded)
    assert out is not None
    return self.action_head(out).transpose(0, 1)

  def route(self, logits: Tensor, phase_gt: Tensor | None) -> Tensor:
    """Teacher-forced while training on labels, else the router's argmax."""
    if self.training and phase_gt is not None:
      return phase_gt.reshape(-1).long()
    return logits.argmax(dim=-1)

  def forward(
    self,
    batch: dict[str, Tensor],
    phase_gt: Tensor | None = None,
    router_hidden: Tensor | None = None,
    n_windows: int = 1,
  ) -> Output:
    encoded = self.encode(batch, router_hidden=router_hidden, n_windows=n_windows)
    route_idx = self.route(encoded.route_logits, phase_gt)
    actions = self.decode(encoded.enc_memory, route_idx)
    return Output(
      actions, encoded.route_logits, route_idx, encoded.mu, encoded.log_var, encoded.router_hidden
    )

  @torch.no_grad()
  def predict(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Unnormalized chunks ``(B, chunk, action_dim)`` and the expert each came from."""
    out = self.forward(batch)
    return self.unnormalize_action(out.actions.float()), out.route_idx

  def parameter_groups(self) -> list[dict[str, object]]:
    """AdamW groups: everything trainable at ``lr``, unfrozen ViT blocks at ``backbone_lr``."""
    vit = {id(parameter) for parameter in self.backbone.vit.parameters()}
    head = [p for p in self.parameters() if p.requires_grad and id(p) not in vit]
    groups: list[dict[str, object]] = [{"params": head, "lr": self.cfg.lr}]
    tuned = self.backbone.vit_parameters()
    if tuned:
      groups.append({"params": tuned, "lr": self.cfg.backbone_lr})
    return groups
