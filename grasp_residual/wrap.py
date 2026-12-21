"""Run a frozen ACT policy and add a grasp residual to the action it executes.

An ensemble residual queries the policy every step. The rolling ensemble blends
the new chunk with the ones still in flight, the postprocessor turns that one
setpoint into meters, and the residual adds its offset there. Images are read
on every step, because the blend is a new one each time.

A chunk residual is the earlier open-loop file. The policy still looks again
every ``n_action_steps``, and the env is stepped one action at a time so the
score can see the frame the jaw closes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from grasp_residual.model import ChunkResidual, GraspResidual
from specialist_sim.arrays import Float64Array
from specialist_sim.env import Env, Observation
from specialist_sim.scripts.eval import HAND, _at_capture, _RollingEnsemble


class _Tap:
  """The decoder tokens the action head just read, on the device they were on.

  The residual reads one token of the chunk. Copying the whole chunk through
  numpy would stall the GPU until that copy finished.
  """

  def __init__(self, head: nn.Module) -> None:
    self.tokens: torch.Tensor | None = None
    self._hook = head.register_forward_hook(self._save)

  def _save(
    self, _module: nn.Module, inputs: tuple[torch.Tensor, ...], _output: torch.Tensor
  ) -> None:
    src = inputs[0].detach()
    self.tokens = torch.empty(src.shape, dtype=torch.float32, device=src.device)
    self.tokens.copy_(src)

  def close(self) -> None:
    self._hook.remove()


class CorrectedPolicy:
  """``_Policy``'s batching, with a grasp residual on the executed setpoint."""

  def __init__(
    self,
    policy: Any,
    pre: Any,
    post: Any,
    env: Env[Any],
    cameras: Sequence[Any],
    state_lens: int | None,
    overview: Any,
    driven: tuple[str, ...],
    state_hands: tuple[str, ...],
    action_hands: tuple[str, ...],
    instruction: str,
    residual: GraspResidual | ChunkResidual,
    ensemble_coeff: float | None = None,
    chunk_size: int | None = None,
  ) -> None:
    self._policy = policy
    self._pre = pre
    self._post = post
    self._env = env
    self._cameras = cameras
    self._state_lens = state_lens
    self._overview = overview
    self._driven = driven
    self._state_index = tuple(driven.index(hand) for hand in state_hands)
    self._action_index = tuple(driven.index(hand) for hand in action_hands)
    self._hold_index = tuple(
      index for index, hand in enumerate(driven) if hand not in action_hands
    )
    self._instruction = instruction
    self.residual = residual
    if not hasattr(policy, "model") or not hasattr(policy.model, "action_head"):
      raise RuntimeError("this checkpoint has no ACT action head to attach to")
    self._tap = _Tap(policy.model.action_head)
    self._pending: np.ndarray | None = None
    self._index = 0
    self._ensemble: _RollingEnsemble | None = None
    if isinstance(residual, GraspResidual):
      if ensemble_coeff is None or chunk_size is None or chunk_size < 1:
        raise RuntimeError("the ensemble residual needs the temporal ensemble")
      self._ensemble = _RollingEnsemble(ensemble_coeff, chunk_size)
    elif ensemble_coeff is not None:
      raise RuntimeError("the open-loop residual is applied to a committed chunk")

  def reset(self, env_ids: Sequence[int], seeds: Sequence[int]) -> None:
    del seeds
    self._policy.reset()
    self._pending = None
    self._index = 0
    if self._ensemble is not None:
      self._ensemble.reset(env_ids)

  def predict_action_chunk(self, observation: Observation) -> Float64Array:
    """One corrected setpoint, ``(envs, 1, driven, 8)``."""
    hands = _at_capture(observation, self._state_lens)
    if self._ensemble is None:
      if self._pending is None or self._index >= self._pending.shape[1]:
        batch = self._pre(self._batch(observation, hands))
        with torch.inference_mode():
          self._fill(batch)
      assert self._pending is not None
      flat = self._pending[:, self._index]
      self._index += 1
      return self._as_chunk(flat, hands)
    batch = self._pre(self._batch(observation, hands))
    with torch.inference_mode():
      corrected = self._ensemble_step(batch)
    return self._as_chunk(corrected, hands)

  def _ensemble_step(self, batch: dict[str, torch.Tensor | list[str]]) -> torch.Tensor:
    """Predict one chunk, blend it, and nudge the setpoint that runs now."""
    assert self._ensemble is not None
    chunk = self._policy.predict_action_chunk(batch)
    command = _pose(self._post(self._ensemble.update(chunk)))
    plan = _unnormalize(self._post, chunk)
    tokens = self._tap.tokens
    if tokens is None:
      raise RuntimeError("the action head did not run")
    if not isinstance(self.residual, GraspResidual):
      raise RuntimeError("the ensemble step needs the ensemble residual")
    return self.residual.correct_action(tokens[:, 0], command, plan)

  def _fill(self, batch: dict[str, torch.Tensor | list[str]]) -> None:
    """Predict one chunk, unnormalize it, and stamp the open-loop residual onto it."""
    if not isinstance(self.residual, ChunkResidual):
      raise RuntimeError("the open-loop queue needs the chunk residual")
    queue = self._policy._action_queue
    if len(queue) != 0:
      queue.clear()
    first = self._policy.select_action(batch)
    queued = [first, *list(queue)]
    queue.clear()
    poses = [_pose(self._post(action)) for action in queued]
    actions = torch.stack(poses, dim=1)
    tokens = self._tap.tokens
    if tokens is None:
      raise RuntimeError("the action head did not run")
    corrected = self.residual.correct_chunk(tokens[:, : actions.shape[1]], actions)
    self._pending = corrected.detach().float().cpu().numpy()
    self._index = 0

  def _as_chunk(
    self, flat: torch.Tensor | np.ndarray, hands: np.ndarray
  ) -> Float64Array:
    """``(1, 16)`` as ``(1, 1, driven, 8)``."""
    if isinstance(flat, torch.Tensor):
      flat = flat.detach().float().cpu().numpy()
    if flat.shape[0] != 1:
      raise RuntimeError("the residual plays one env")
    commanded = flat.reshape(len(self._action_index), HAND)
    full = np.empty((len(self._driven), HAND), np.float64)
    full[list(self._action_index)] = commanded
    if self._hold_index:
      full[list(self._hold_index)] = hands[0, list(self._hold_index)]
    return full[None, None]

  def _batch(
    self, observation: Observation, hands: np.ndarray
  ) -> dict[str, torch.Tensor | list[str]]:
    from specialist_sim.scripts.eval import _picture

    state = hands[:, self._state_index].reshape(len(hands), -1)
    batch: dict[str, torch.Tensor | list[str]] = {
      "observation.state": torch.from_numpy(np.ascontiguousarray(state, np.float32)),
      "task": [self._instruction] * len(state),
    }
    for camera in self._cameras:
      if camera.blank:
        height, width = camera.size
        batch[camera.key] = torch.zeros((len(state), 3, height, width))
      elif camera.wrist is not None:
        batch[camera.key] = _picture(observation.image[:, camera.wrist], camera.size)
      else:
        assert self._overview is not None
        batch[camera.key] = _picture(self._overview.frame(self._env), camera.size)
    return batch


def _pose(posted: Any) -> torch.Tensor:
  """One unnormalized setpoint, ``(batch, 16)``."""
  if isinstance(posted, dict):
    posted = posted["action"]
  if not isinstance(posted, torch.Tensor):
    posted = torch.as_tensor(np.asarray(posted))
  if posted.ndim == 1:
    posted = posted.unsqueeze(0)
  return posted.detach().float().cpu()


def _unnormalize(post: Any, chunk: torch.Tensor) -> torch.Tensor:
  """A normalized chunk, ``(batch, steps, 16)``, in meters."""
  batch, steps, width = chunk.shape
  posed = _pose(post(chunk.reshape(batch * steps, width)))
  return posed.reshape(batch, steps, width)
