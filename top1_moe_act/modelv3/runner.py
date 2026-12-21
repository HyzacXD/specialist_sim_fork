"""Run a trained ``Top1MoEACT`` one action at a time.

Each call reads the router. The expert an env runs only changes once the
router's argmax has named the new one for ``switch_after`` calls in a row, so
one wrong frame does not throw a chunk away. ``switch_after=1`` follows the
argmax every frame. Two refinements guard the asymmetric costs of a wrong
switch: ``switch_after_to_pickup`` debounces a switch *to* pickup (expert 0)
separately -- a few frames of a false sort flush the queue and restart a
grasp approach, while a genuine drop needs the pickup expert back promptly
-- and ``switch_min_prob`` refuses to count challenger frames whose winning
probability is below the floor, so a plurality argmax cannot switch alone.

With no ``ensemble_coeff``, an env whose queue is empty, or whose expert has
just switched, decodes a fresh chunk from that expert and queues its first
``n_action_steps`` actions; the rest of the old expert's queue is dropped.

With ``ensemble_coeff``, every env decodes a chunk every call and runs ACT's
temporal ensemble over the chunks still in flight: weights
``exp(-coeff * i)``, ``i = 0`` the oldest. Only one expert's chunks are ever
blended, since a switch empties the buffer and the new expert starts it again.

``flush_on_switch=False`` keeps the old expert's queue or buffer, for comparison.

A checkpoint is a folder: ``config.json`` and ``model.pt``, the weights with
the dataset's state and action statistics inside them.
"""

import json
from collections import deque
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from top1_moe_act.modelv3.config import Top1MoEACTConfig
from top1_moe_act.modelv3.model import Top1MoEACT

CONFIG = "config.json"
WEIGHTS = "model.pt"


def save(folder: Path, model: Top1MoEACT, extra: dict[str, Any] | None = None) -> Path:
  folder.mkdir(parents=True, exist_ok=True)
  (folder / CONFIG).write_text(json.dumps(model.cfg.to_dict(), indent=2) + "\n")
  torch.save({"state_dict": model.state_dict(), **(extra or {})}, folder / WEIGHTS)
  return folder


def load(folder: Path, device: str | torch.device = "cpu") -> Top1MoEACT:
  """The model saved in ``folder``. Its DINOv2 weights come from the file, not the hub."""
  cfg = Top1MoEACTConfig.from_dict(json.loads((folder / CONFIG).read_text()))
  cfg.backbone_pretrained = False
  model = Top1MoEACT(cfg)
  saved = torch.load(folder / WEIGHTS, map_location="cpu", weights_only=False)
  model.load_state_dict(saved["state_dict"])
  return model.to(device).eval()


class MoERunner:
  """One expert per env, switched by a debounced router, and its queue or ensemble.

  The v2 model's router is a GRU over per-frame summaries: this runner
  carries its hidden state across calls (zeroed per env on ``reset``) and
  feeds one frame per env per call. Debounce/flush rules are unchanged.
  """

  def __init__(
    self,
    model: Top1MoEACT,
    n_action_steps: int | None = None,
    flush_on_switch: bool = True,
    bf16: bool = True,
    ensemble_coeff: float | None = None,
    switch_after: int = 1,
    switch_after_to_pickup: int | None = None,
    switch_min_prob: float = 0.0,
    switch_after_to_bin: int | None = None,
    switch_after_between_bins: int | None = None,
  ) -> None:
    """``switch_after_to_bin`` debounces switching *to* a bin expert (1/2 in
    pile ids) from pickup, and ``switch_after_between_bins`` debounces a
    1<->2 flip while carrying: a wrong-bin commitment missorts the brick, so
    both can be made stricter than the generic ``switch_after`` at eval time
    (modelv3 only; defaults reproduce modelv2 runner behaviour exactly)."""
    self.model = model.eval()
    self.chunk_size = model.cfg.chunk_size
    self.n_action_steps = n_action_steps or model.cfg.n_action_steps
    if not 1 <= self.n_action_steps <= self.chunk_size:
      raise ValueError(f"n_action_steps is 1 to {self.chunk_size}")
    if switch_after < 1:
      raise ValueError("switch_after starts at 1")
    if switch_after_to_pickup is not None and switch_after_to_pickup < 1:
      raise ValueError("switch_after_to_pickup starts at 1")
    if switch_after_to_bin is not None and switch_after_to_bin < 1:
      raise ValueError("switch_after_to_bin starts at 1")
    if switch_after_between_bins is not None and switch_after_between_bins < 1:
      raise ValueError("switch_after_between_bins starts at 1")
    if not 0.0 <= switch_min_prob <= 1.0:
      raise ValueError("switch_min_prob is a probability, between 0 and 1")
    self.flush_on_switch = flush_on_switch
    self.bf16 = bf16
    self.ensemble_coeff = ensemble_coeff
    self.switch_after = switch_after
    self.switch_after_to_pickup = switch_after_to_pickup
    self.switch_min_prob = switch_min_prob
    self.switch_after_to_bin = switch_after_to_bin
    self.switch_after_between_bins = switch_after_between_bins
    self._router_hidden: Tensor | None = None
    """Per-env GRU hidden state, (layers, envs, hidden); None until first step."""
    self._weights = (
      None
      if ensemble_coeff is None
      else torch.exp(-ensemble_coeff * torch.arange(self.chunk_size, dtype=torch.float32))
    )
    self._queues: list[deque[Tensor]] = []
    self._chunks: list[list[Tensor]] = []
    """Each env's chunks in flight, oldest first, each shifted so row 0 is now."""
    self._route: list[int | None] = []
    self._pending: list[tuple[int, int]] = []
    """Each env's challenger: the expert the router names instead, and for how many calls."""
    self.last_probs: Tensor | None = None
    """The router's softmax at the last call, ``(envs, experts)``."""
    self.last_raw: Tensor | None = None
    """The router's argmax at the last call, ``(envs,)``."""
    self.last_route: Tensor | None = None
    """The expert each env ran at the last call, ``(envs,)``."""
    self.last_flushed: list[int] = []
    self.flushes = 0

  def reset(self, env_ids: Sequence[int] | None = None) -> None:
    chosen = range(len(self._queues)) if env_ids is None else env_ids
    for env in chosen:
      if 0 <= env < len(self._queues):
        self._queues[env].clear()
        self._chunks[env].clear()
        self._route[env] = None
        self._pending[env] = (-1, 0)
        if self._router_hidden is not None and env < self._router_hidden.shape[1]:
          self._router_hidden[:, env] = 0

  def _grow(self, envs: int) -> None:
    while len(self._queues) < envs:
      self._queues.append(deque())
      self._chunks.append([])
      self._route.append(None)
      self._pending.append((-1, 0))
    if self._router_hidden is None:
      device = next(self.model.parameters()).device
      self._router_hidden = self.model.router.init_hidden(envs, device)
    elif self._router_hidden.shape[1] < envs:
      pad = self.model.router.init_hidden(
        envs - self._router_hidden.shape[1], self._router_hidden.device
      )
      self._router_hidden = torch.cat([self._router_hidden, pad], dim=1)

  def _autocast(self, device: torch.device) -> Any:
    if self.bf16 and device.type == "cuda":
      return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()

  def _choose(self, env: int, raw: int, prob: float | None = None) -> bool:
    """Set the env's expert from the router's ``raw`` argmax; whether it switched.

    ``prob`` is the argmax's softmax share. A challenger below
    ``switch_min_prob`` never counts toward a switch; a switch to pickup
    (expert 0) needs ``switch_after_to_pickup`` frames when that is set,
    otherwise ``switch_after`` like any other switch.
    """
    active = self._route[env]
    if active is None:
      self._route[env] = raw
      return False
    if raw == active:
      self._pending[env] = (-1, 0)
      return False
    if prob is not None and prob < self.switch_min_prob:
      self._pending[env] = (-1, 0)
      return False
    needed = self.switch_after
    if raw == 0 and self.switch_after_to_pickup is not None:
      needed = self.switch_after_to_pickup
    elif raw in (1, 2) and active in (1, 2) and self.switch_after_between_bins is not None:
      needed = self.switch_after_between_bins
    elif raw in (1, 2) and self.switch_after_to_bin is not None:
      needed = self.switch_after_to_bin
    challenger, count = self._pending[env]
    count = count + 1 if challenger == raw else 1
    if count < needed:
      self._pending[env] = (raw, count)
      return False
    self._route[env] = raw
    self._pending[env] = (-1, 0)
    return True

  def _blend(self, env: int) -> Tensor:
    """The ensembled action now, then every chunk in flight moves on one row."""
    assert self._weights is not None
    chunks = self._chunks[env]
    now = torch.stack([chunk[0] for chunk in chunks])
    weights = self._weights[: len(chunks), None]
    action = (now * weights).sum(0) / weights.sum()
    self._chunks[env] = [chunk[1:] for chunk in chunks if len(chunk) > 1]
    return action

  @torch.no_grad()
  def step(self, batch: dict[str, Tensor]) -> Tensor:
    """One action for every env, ``(envs, action_dim)``, unnormalized, on the CPU."""
    model = self.model
    device = model.action_mean.device
    batch = {key: value.to(device) if isinstance(value, Tensor) else value for key, value in batch.items()}
    envs = len(batch["observation.state"])
    self._grow(envs)
    with self._autocast(device):
      # One frame per env: the GRU router advances each env's hidden state
      # by one step (its recurrent math is fp32 inside the router).
      encoded = model.encode(batch, router_hidden=self._router_hidden, n_windows=envs)
      self._router_hidden = encoded.router_hidden
      probs = encoded.route_logits.float().softmax(dim=-1)
      raw = probs.argmax(dim=-1)
      picked = probs.gather(1, raw.unsqueeze(1)).squeeze(1).cpu().tolist()
      self.last_flushed = []
      replan = []
      for env, expert in enumerate(raw.tolist()):
        if self._choose(env, expert, picked[env]) and self.flush_on_switch:
          self.flushes += 1
          self.last_flushed.append(env)
          self._queues[env].clear()
          self._chunks[env].clear()
        if self.ensemble_coeff is not None or not self._queues[env]:
          replan.append(env)
      route = torch.tensor(self._route[:envs], device=device)
      if replan:
        rows = torch.tensor(replan, device=device)
        chunks = model.decode(encoded.enc_memory.index_select(1, rows), route.index_select(0, rows))
        chunks = model.unnormalize_action(chunks.float()).cpu()
        for slot, env in enumerate(replan):
          if self.ensemble_coeff is None:
            self._queues[env].extend(chunks[slot, : self.n_action_steps])
          else:
            self._chunks[env].append(chunks[slot])
    self.last_probs = probs.cpu()
    self.last_raw = raw.cpu()
    self.last_route = route.cpu()
    if self.ensemble_coeff is None:
      return torch.stack([self._queues[env].popleft() for env in range(envs)])
    return torch.stack([self._blend(env) for env in range(envs)])
