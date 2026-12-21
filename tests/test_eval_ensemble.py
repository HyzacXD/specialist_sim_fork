"""Chunk stepping stays the eval default. The rolling ensemble is opt-in."""

from typing import Any, cast

import numpy as np
import pytest

pytest.importorskip("lerobot")
pytest.importorskip("torch")

import torch  # noqa: E402

from specialist_sim.env import Observation  # noqa: E402
from specialist_sim.scripts.eval import _Policy, _RollingEnsemble  # noqa: E402

COEFF = 0.01
CHUNK = 4


def _observe(envs: int) -> Observation:
  return Observation(
    row=np.zeros((envs, 1), np.int64),
    state=np.zeros((envs, 1, 1, 8)),
    image=np.zeros((envs, 0, 1, 1, 3), np.uint8),
    body=np.zeros((envs, 0, 1, 1), np.int32),
    capture_row=np.zeros((envs, 0), np.int64),
  )


def _offline(queries: list[np.ndarray], t: int, coeff: float, chunk: int) -> np.ndarray:
  """Every prediction of time ``t``, oldest first, with ACT's exponential weights."""
  preds = [queries[q][t - q] for q in range(max(0, t - chunk + 1), t + 1)]
  stacked = np.stack(preds, axis=0)
  weights = np.exp(-coeff * np.arange(len(preds)))
  averaged = (stacked * weights[:, None]).sum(axis=0) / weights.sum()
  return np.asarray(averaged, dtype=np.float64)


class _Fake:
  """A policy whose queue and whose chunk are both visible to the test."""

  def __init__(self, chunks: list[torch.Tensor] | None = None) -> None:
    self.chunks = list(chunks or [])
    self.selects = 0
    self.predicts = 0
    self.resets = 0

  def reset(self) -> None:
    self.resets += 1

  def select_action(self, batch: dict[str, Any]) -> torch.Tensor:
    self.selects += 1
    n = int(batch["observation.state"].shape[0])
    return torch.full((n, 8), float(self.selects))

  def predict_action_chunk(self, batch: dict[str, Any]) -> torch.Tensor:
    del batch
    self.predicts += 1
    return self.chunks.pop(0)


def _wrap(
  policy: _Fake,
  n_actions: int,
  coeff: float | None = None,
  chunk_size: int | None = None,
) -> _Policy:
  return _Policy(
    policy,
    lambda batch: batch,
    lambda action: action,
    cast(Any, None),
    [],
    None,
    None,
    ("right",),
    ("right",),
    ("right",),
    "pick up the red block",
    n_actions,
    ensemble_coeff=coeff,
    chunk_size=chunk_size,
  )


def test_chunk_stepping_still_drains_select_action() -> None:
  """The default path runs a chunk from one observation and does not ensemble."""
  fake = _Fake()
  policy = _wrap(fake, n_actions=4)
  action = policy.predict_action_chunk(_observe(2))
  assert fake.selects == 4
  assert fake.predicts == 0
  assert action.shape == (2, 4, 1, 8)
  np.testing.assert_array_equal(
    action[:, :, 0, 0], np.broadcast_to(np.arange(1, 5), (2, 4))
  )
  policy.reset([1], [7])
  assert fake.resets == 1


def test_rolling_ensemble_matches_the_act_weights_and_resets_one_env() -> None:
  """Overlapping chunks average like ACT, and one env can start its buffer over."""
  rng = np.random.default_rng(0)
  steps, envs, dim = 6, 2, 2
  queries = rng.normal(size=(steps, envs, CHUNK, dim)).astype(np.float32)
  ensemble = _RollingEnsemble(COEFF, CHUNK)
  history: list[list[np.ndarray]] = [[] for _ in range(envs)]
  for t in range(steps):
    if t == 3:
      ensemble.reset([0])
      history[0] = []
    out = ensemble.update(torch.from_numpy(queries[t])).numpy()
    for env in range(envs):
      history[env].append(queries[t, env])
      expected = _offline(history[env], len(history[env]) - 1, COEFF, CHUNK)
      np.testing.assert_allclose(out[env], expected, atol=1e-5, rtol=1e-5)


def test_ensemble_flag_queries_every_step_instead_of_the_queue() -> None:
  """One observation produces one ensembled action, from a fresh chunk."""
  rng = np.random.default_rng(1)
  steps, envs = 3, 2
  raw = rng.normal(size=(steps, envs, CHUNK, 8)).astype(np.float32)
  fake = _Fake([torch.from_numpy(raw[t]) for t in range(steps)])
  policy = _wrap(fake, n_actions=50, coeff=COEFF, chunk_size=CHUNK)
  history: list[list[np.ndarray]] = [[] for _ in range(envs)]
  for t in range(steps):
    action = policy.predict_action_chunk(_observe(envs))
    assert action.shape == (envs, 1, 1, 8)
    for env in range(envs):
      history[env].append(raw[t, env])
      expected = _offline(history[env], t, COEFF, CHUNK)
      np.testing.assert_allclose(action[env, 0, 0], expected, atol=1e-5, rtol=1e-5)
  assert fake.predicts == steps
  assert fake.selects == 0
  policy.reset([0], [4])
  assert fake.resets == 1
  nxt = torch.from_numpy(rng.normal(size=(envs, CHUNK, 8)).astype(np.float32))
  fake.chunks.append(nxt)
  action = policy.predict_action_chunk(_observe(envs))
  np.testing.assert_allclose(action[0, 0, 0], nxt[0, 0].numpy(), atol=1e-5)
  carried = _offline([*history[1], nxt[1].numpy()], steps, COEFF, CHUNK)
  np.testing.assert_allclose(action[1, 0, 0], carried, atol=1e-5, rtol=1e-5)
