"""A later grasp search: a centered hold outranks a cheap touch, the blend matches
eval, and the seeds of one generation can run together.

The score and the decoder tap are pinned to that behavior. The pool tests use a
stand-in job so they do not load a policy.
"""

from __future__ import annotations

import time
from typing import Any

from grasp_residual import bridge

bridge()

import numpy as np
import pytest
import torch
from grasp_residual.model import (
  WIDTH,
  ChunkResidual,
  GraspResidual,
  assign_parameters,
  flat_parameters,
  self_check,
)
from grasp_residual.score import CONTACT_BONUS, MISS, YAW_ARM, GraspScorer
from torch import nn

YAW_MAX = YAW_ARM * np.pi / 2
# A pinch well off the middle of the scaled brick. Half the long side is about
# 5 cm, so 4 cm is toward the end and not the center.
CORNER = 0.04
# Yaw is charged at this distance and not past it.
CENTER_M = 0.02


def _hand(
  error: float = 0.0,
  yaw: float | None = 0.0,
  contact: bool = False,
  sampled: bool = True,
  vertical: float = 0.0,
  shove: float = 0.0,
  approach: float | None = None,
  approach_yaw: float | None = None,
  approach_xy: float | None = None,
) -> float:
  """One left-hand score, in meters, from a close the test fills in directly."""
  scorer = GraspScorer(driven=("left",), step_dt=1.0 / 30.0)
  scorer.reset()
  hand = scorer.hands[0]
  hand.error = error
  hand.yaw = yaw
  hand.contact = contact
  hand.sampled = sampled
  hand.finished = sampled
  hand.vertical = vertical
  hand.shove = shove
  hand.approach = approach
  hand.approach_yaw = approach_yaw
  hand.approach_xy = approach_xy
  return scorer.score().hands["left"]


def test_a_centered_hold_beats_a_corner_and_a_miss() -> None:
  """The middle of the brick, with the pads on it, is the result the search wants."""
  hold = _hand(error=0.0, yaw=0.0, contact=True)
  corner = _hand(error=CORNER, yaw=0.0, contact=True)
  missed = _hand(error=0.0, yaw=0.0, contact=False)
  assert hold < corner
  assert hold < missed
  # The old 5 mm touch is not enough. A right angle of yaw has to fit inside
  # the gap, or the twist still outranks the hold.
  assert hold + YAW_MAX < missed


def test_yaw_cannot_make_a_centered_hold_lose_to_a_corner_touch() -> None:
  """A right angle on the middle still beats a straight pinch on the corner."""
  twisted = _hand(error=0.0, yaw=np.pi / 2, contact=True)
  corner = _hand(error=CORNER, yaw=0.0, contact=True)
  assert twisted < corner


def test_yaw_counts_near_the_center_and_not_on_a_corner() -> None:
  """The fingers still want the long axis, once the pad is already in the middle."""
  straight = _hand(error=CENTER_M, yaw=0.0, contact=True)
  square = _hand(error=CENTER_M, yaw=np.pi / 2, contact=True)
  assert square > straight
  corner = _hand(error=CORNER, yaw=0.0, contact=True)
  corner_twist = _hand(error=CORNER, yaw=np.pi / 2, contact=True)
  assert corner == pytest.approx(corner_twist)
  # The millimeters of that corner are the offset, not a 5 cm twist, and the
  # cheap touch does not take off a grip-sized bonus.
  assert CORNER - 0.01 < corner < CORNER
  assert corner == pytest.approx(CORNER - CONTACT_BONUS)


def test_crossing_into_the_center_is_not_a_penalty() -> None:
  """The worst yaw inside the middle still beats staying just outside it."""
  inside = _hand(error=CENTER_M, yaw=np.pi / 2, contact=True)
  outside = _hand(error=CENTER_M + 1e-3, yaw=0.0, contact=True)
  assert inside < outside


def test_a_corner_touch_does_not_pay_for_shove_or_height() -> None:
  """Contact still drops the shove and the vertical gap. The position remains."""
  touched = _hand(error=CORNER, yaw=0.0, contact=True, vertical=0.02, shove=0.02)
  short = _hand(error=CORNER, yaw=0.0, contact=False, vertical=0.02, shove=0.0)
  shoved = _hand(error=CORNER, yaw=0.0, contact=False, vertical=0.0, shove=0.02)
  assert touched == pytest.approx(CORNER - CONTACT_BONUS)
  assert short == pytest.approx(CORNER + 0.02)
  assert shoved == pytest.approx(CORNER + 0.02)
  # Off the middle, the twist is not part of either miss.
  twisted = _hand(error=CORNER, yaw=np.pi / 2, contact=False, vertical=0.02)
  assert twisted == pytest.approx(short)


def test_a_hand_that_never_closes_keeps_the_miss() -> None:
  """No close is the fixed miss. Yaw joins it only when that approach was centered."""
  plain = _hand(sampled=False, yaw=None, approach=None, approach_yaw=None)
  assert plain == pytest.approx(MISS)
  far = _hand(
    sampled=False,
    yaw=None,
    approach=0.01,
    approach_yaw=np.pi / 2,
    approach_xy=CORNER,
  )
  near = _hand(
    sampled=False,
    yaw=None,
    approach=0.01,
    approach_yaw=np.pi / 2,
    approach_xy=0.0,
  )
  assert far == pytest.approx(MISS + 0.01)
  assert near == pytest.approx(MISS + 0.01 + YAW_MAX)


def test_the_closest_approach_keeps_that_frames_place() -> None:
  from grasp_residual.score import _Hand, _remember_approach

  hand = _Hand("left")
  _remember_approach(hand, np.array([0.05, 0.0, 0.08]), 1.2)
  _remember_approach(hand, np.array([0.0, 0.01, 0.03]), 0.4)
  _remember_approach(hand, np.array([0.02, 0.0, 0.05]), 0.9)
  assert hand.approach == pytest.approx(0.03)
  assert hand.approach_xy == pytest.approx(0.01)
  assert hand.approach_yaw == pytest.approx(0.4)


def test_the_line_still_names_the_touch_and_the_yaw() -> None:
  scorer = GraspScorer(driven=("left", "right"), step_dt=1.0 / 30.0)
  scorer.reset()
  for hand, error, yaw in (
    (scorer.hands[0], 0.0, 0.0),
    (scorer.hands[1], CORNER, np.deg2rad(80)),
  ):
    hand.error = error
    hand.yaw = yaw
    hand.contact = True
    hand.sampled = True
    hand.finished = True
  got = scorer.score()
  assert got.hands["left"] < got.error < got.hands["right"]
  text = got.line()
  assert "left" in text and "right" in text
  assert "contact" in text
  assert "80°" in text
  assert got.contact["right"]
  assert got.yaw_deg["right"] == pytest.approx(80.0, abs=0.1)
  assert not got.high["right"]


def test_a_close_that_stops_short_is_still_high() -> None:
  scorer = GraspScorer(driven=("left",), step_dt=1.0 / 30.0)
  scorer.reset()
  hand = scorer.hands[0]
  hand.sampled = True
  hand.finished = True
  hand.contact = False
  hand.error = 0.0
  hand.vertical = 0.02
  hand.yaw = 0.0
  got = scorer.score()
  assert got.high["left"]
  assert "high" in got.line()


def test_residual_self_check() -> None:
  self_check()


def test_weights_stay_on_the_module_device() -> None:
  """The search writes a trial onto whatever device that worker's residual uses."""
  net = GraspResidual()
  theta = torch.randn(flat_parameters(net).numel())
  assign_parameters(net, theta)
  assert next(net.parameters()).device.type == "cpu"
  torch.testing.assert_close(flat_parameters(net), theta.float())
  if not torch.cuda.is_available():
    return
  net.cuda()
  assign_parameters(net, theta)
  assert next(net.parameters()).device.type == "cuda"
  torch.testing.assert_close(flat_parameters(net), theta.float())


def test_a_cuda_residual_matches_the_cpu_one() -> None:
  if not torch.cuda.is_available():
    pytest.skip("no cuda")
  generator = torch.Generator().manual_seed(0)
  token = torch.randn(1, WIDTH, generator=generator)
  steps = 8
  plan = torch.zeros(1, steps, 16)
  plan[..., 3] = 1.0
  plan[..., 11] = 1.0
  plan[..., 7] = 0.7
  plan[..., 15] = 0.7
  plan[0, :, 2] = torch.linspace(1.0, 0.8, steps)
  plan[0, :, 10] = 1.0
  command = plan[:, -1].clone()
  cpu = GraspResidual()
  with torch.no_grad():
    cpu.out.bias.copy_(torch.tensor([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
  gpu = GraspResidual()
  gpu.load_state_dict(cpu.state_dict())
  gpu.cuda()
  on_cpu = cpu.correct_action(token, command, plan)
  on_gpu = gpu.correct_action(token.cuda(), command, plan)
  torch.testing.assert_close(on_cpu, on_gpu.cpu(), atol=1e-5, rtol=1e-5)
  assert on_gpu.device.type == "cuda"


def _forbid_chunk_copies(monkeypatch: pytest.MonkeyPatch) -> None:
  """Fail if the whole decoder chunk is synchronized off its device."""
  real_cpu = torch.Tensor.cpu
  real_numpy = torch.Tensor.numpy

  def cpu(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    if self.ndim >= 1 and int(self.shape[-1]) == WIDTH and self.numel() > WIDTH:
      raise AssertionError(
        f"decoder chunk copied to cpu at shape {tuple(self.shape)}"
      )
    return real_cpu(self, *args, **kwargs)

  def numpy(self: torch.Tensor, *args: Any, **kwargs: Any) -> np.ndarray:
    if self.ndim >= 1 and int(self.shape[-1]) == WIDTH and self.numel() > WIDTH:
      raise AssertionError(
        f"decoder chunk copied through numpy at shape {tuple(self.shape)}"
      )
    return real_numpy(self, *args, **kwargs)

  monkeypatch.setattr(torch.Tensor, "cpu", cpu)
  monkeypatch.setattr(torch.Tensor, "numpy", numpy)


class _Head(nn.Module):
  def forward(self, tokens: torch.Tensor) -> torch.Tensor:
    return tokens


class _Net(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.action_head = _Head()


class _EnsemblePolicy:
  def __init__(self, tokens: torch.Tensor, chunk: torch.Tensor) -> None:
    self.model = _Net()
    self._tokens = tokens
    self._chunk = chunk

  def predict_action_chunk(self, batch: dict[str, Any]) -> torch.Tensor:
    del batch
    self.model.action_head(self._tokens)
    return self._chunk


class _ChunkPolicy:
  def __init__(self, tokens: torch.Tensor) -> None:
    self.model = _Net()
    self._tokens = tokens
    self._action_queue: list[torch.Tensor] = []

  def select_action(self, batch: dict[str, Any]) -> torch.Tensor:
    del batch
    self.model.action_head(self._tokens)
    self._action_queue = [torch.zeros(1, 16) for _ in range(3)]
    return torch.zeros(1, 16)


def _policy_device() -> torch.device:
  if torch.cuda.is_available():
    return torch.device("cuda")
  return torch.device("cpu")


def test_the_ensemble_keeps_the_decoder_token_on_its_device(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The hook used to copy every token of the chunk through numpy."""
  from grasp_residual.wrap import CorrectedPolicy

  _forbid_chunk_copies(monkeypatch)
  device = _policy_device()
  steps = 6
  tokens = torch.randn(1, steps, WIDTH, device=device)
  chunk = torch.zeros(1, steps, 16, device=device)
  residual = GraspResidual().to(device)
  wrapped = CorrectedPolicy(
    _EnsemblePolicy(tokens, chunk),
    lambda batch: batch,
    lambda action: action,
    None,
    [],
    None,
    None,
    ("left", "right"),
    ("left", "right"),
    ("left", "right"),
    "sort the red and blue cubes into their boxes",
    residual,
    ensemble_coeff=0.02,
    chunk_size=steps,
  )
  out = wrapped._ensemble_step({})
  saved = wrapped._tap.tokens
  assert saved is not None
  assert saved.shape == tokens.shape
  assert saved.device == tokens.device
  assert saved.data_ptr() != tokens.data_ptr()
  assert torch.equal(saved, tokens)
  assert out.shape == (1, 16)
  assert out.device.type == device.type


def test_the_open_loop_tap_also_stays_on_device(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  from grasp_residual.wrap import CorrectedPolicy

  _forbid_chunk_copies(monkeypatch)
  device = _policy_device()
  tokens = torch.randn(1, 4, WIDTH, device=device)
  residual = ChunkResidual().to(device)
  wrapped = CorrectedPolicy(
    _ChunkPolicy(tokens),
    lambda batch: batch,
    lambda action: action,
    None,
    [],
    None,
    None,
    ("left", "right"),
    ("left", "right"),
    ("left", "right"),
    "sort the red and blue cubes into their boxes",
    residual,
  )
  wrapped._fill({})
  saved = wrapped._tap.tokens
  assert saved is not None
  assert saved.shape == tokens.shape
  assert saved.device == tokens.device
  assert saved.data_ptr() != tokens.data_ptr()


def test_the_search_uses_the_blend_and_the_rays_it_will_be_watched_at() -> None:
  from grasp_residual.train import _parser

  args = _parser().parse_args([])
  assert args.temporal_ensemble_coeff == pytest.approx(0.02)
  assert args.supersample == 1
  assert args.workers == 4


def test_the_pool_is_no_wider_than_the_seeds() -> None:
  from grasp_residual.train import _slots

  assert _slots(4, 4) == 4
  assert _slots(4, 2) == 2
  assert _slots(1, 4) == 1


def test_results_stay_with_the_seed_that_produced_them() -> None:
  from grasp_residual.parallel import SeedPool, echo_seed, zip_seeds

  seeds = [1, 2, 3, 4]
  payloads = [(None, True, seed, 1.0) for seed in seeds]
  with SeedPool(4, echo_seed) as pool:
    got = zip_seeds(seeds, pool.map(payloads))
  assert got == {1: 1, 2: 2, 3: 3, 4: 4}


def test_four_seeds_run_at_once() -> None:
  from grasp_residual.parallel import SeedPool, sleep_job

  with SeedPool(4, sleep_job) as pool:
    pool.map([0.0, 0.0, 0.0, 0.0])
    started = time.perf_counter()
    out = pool.map([0.25, 0.25, 0.25, 0.25])
    elapsed = time.perf_counter() - started
  assert out == [0.25, 0.25, 0.25, 0.25]
  # One after another would be a second. Spawn cost was paid by the warmup.
  assert elapsed < 0.7


def test_one_worker_stays_in_process() -> None:
  from grasp_residual.parallel import SeedPool, sleep_job

  seen: list[int] = []

  def init() -> None:
    seen.append(1)

  with SeedPool(1, sleep_job, initializer=init) as pool:
    assert pool.map([0.0]) == [0.0]
    assert pool.map([0.0]) == [0.0]
  assert seen == [1]
