"""Stage 1 of the Top1MoEACT plan: tensor shapes, sparse dispatch, and an eval that
needs no expert label. DINOv2 is built with random weights so nothing is
downloaded; the shapes are the pretrained model's.

  PYTHONPATH=src .venv-lerobot/bin/python -m pytest tests/test_top1_moe_act.py
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from top1_moe_act.config import Top1MoEACTConfig, image_size_for  # noqa: E402
from top1_moe_act.loss import compute  # noqa: E402
from top1_moe_act.model import Top1MoEACT  # noqa: E402
from top1_moe_act.runner import (  # noqa: E402
  MoERunner,
  load,
  load_temporal_router_head,
  save,
)
from top1_moe_act.train_router import TemporalRouterHead  # noqa: E402

B = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def model() -> Top1MoEACT:
  torch.manual_seed(0)
  return Top1MoEACT(Top1MoEACTConfig(backbone_pretrained=False)).to(DEVICE)


def _batch(cfg: Top1MoEACTConfig) -> dict:
  batch = {
    "observation.state": torch.randn(B, cfg.state_dim),
    "action": torch.randn(B, cfg.chunk_size, cfg.action_dim),
    "action_is_pad": torch.zeros(B, cfg.chunk_size, dtype=torch.bool),
  }
  batch["action_is_pad"][0, 80:] = True
  for key in cfg.camera_keys:
    batch[key] = torch.rand(B, 3, 360, 360)
  return {key: value.to(DEVICE) for key, value in batch.items()}


def _autocast():
  if DEVICE == "cuda":
    return torch.autocast("cuda", dtype=torch.bfloat16)
  return torch.autocast("cpu", enabled=False)


def test_sim_frames_map_to_a_26_by_26_grid() -> None:
  cfg = Top1MoEACTConfig(backbone_pretrained=False)
  assert image_size_for(360, 360) == (364, 364)
  assert cfg.grid == (26, 26)
  assert cfg.visual_tokens == 2 * 26 * 26
  assert cfg.encoder_tokens == 3 + 2 + 1352


def test_backbone_and_router_shapes(model: Top1MoEACT) -> None:
  cfg = model.cfg
  batch = _batch(cfg)
  model.eval()
  with torch.no_grad(), _autocast():
    for key in cfg.camera_keys:
      assert tuple(model.backbone.feature_map(batch[key]).shape) == (B, 512, 26, 26)
    encoded = model.encode(batch)
  assert tuple(encoded.h_router.shape) == (3, B, 512)
  assert tuple(encoded.enc_memory.shape) == (cfg.encoder_tokens - 3, B, 512)
  assert tuple(encoded.state_tok.shape) == (B, 512)
  flat = torch.cat([encoded.h_router.transpose(0, 1).flatten(1), encoded.state_tok], dim=-1)
  assert tuple(flat.shape) == (B, 2048)
  assert model.router.mlp[0].in_features == 2048
  assert tuple(encoded.route_logits.shape) == (B, 3)


def test_training_step_with_an_expert_that_gets_no_samples(model: Top1MoEACT) -> None:
  cfg = model.cfg
  batch = _batch(cfg)
  phase = torch.zeros(B, 1, dtype=torch.long, device=DEVICE)
  model.train()
  model.zero_grad(set_to_none=True)
  with _autocast():
    out = model(batch, phase_gt=phase)
    target = model.normalize_action(batch["action"])
    total, metrics = compute(out, batch, target, phase, cfg)
  total.backward()
  assert tuple(out.actions.shape) == (B, cfg.chunk_size, cfg.action_dim)
  assert torch.equal(out.route_idx.cpu(), torch.zeros(B, dtype=torch.long))
  assert torch.isfinite(total)
  assert {"loss/l1", "loss/kl", "loss/route_ce", "metrics/route_acc"} <= set(metrics)
  used = model.experts[0].queries.weight.grad
  assert used is not None and torch.isfinite(used).all()
  for idle in (model.experts[1], model.experts[2]):
    assert all(parameter.grad is None for parameter in idle.parameters())
  assert model.router.mlp[0].weight.grad is not None
  assert all(parameter.grad is None for parameter in model.backbone.vit.parameters())


def test_mixed_batch_sends_each_sample_to_its_expert(model: Top1MoEACT) -> None:
  batch = _batch(model.cfg)
  phase = torch.tensor([2, 0, 1, 2], device=DEVICE)
  model.train()
  with torch.no_grad(), _autocast():
    out = model(batch, phase_gt=phase)
  assert out.route_idx.tolist() == [2, 0, 1, 2]


def test_eval_needs_no_expert_label(model: Top1MoEACT) -> None:
  cfg = model.cfg
  batch = _batch(cfg)
  for key in ("action", "action_is_pad"):
    batch.pop(key)
  assert "observation.expert_id" not in batch
  model.eval()
  with _autocast():
    actions, route = model.predict(batch)
  assert tuple(actions.shape) == (B, cfg.chunk_size, cfg.action_dim)
  assert route.dtype == torch.long and ((route >= 0) & (route < 3)).all()


def test_runner_flushes_the_queue_when_the_expert_changes(model: Top1MoEACT) -> None:
  cfg = model.cfg
  batch = _batch(cfg)
  for key in ("action", "action_is_pad"):
    batch.pop(key)
  runner = MoERunner(model, n_action_steps=15)
  forced = {"expert": 0}
  original = model.router.forward

  def pinned(*args, **kwargs):
    logits = original(*args, **kwargs)
    choice = torch.full_like(logits, -1e4)
    choice[:, forced["expert"]] = 1e4
    return choice

  model.router.forward = pinned
  try:
    first = runner.step(batch)
    assert tuple(first.shape) == (B, cfg.action_dim)
    assert all(len(queue) == 14 for queue in runner._queues)
    runner.step(batch)
    assert all(len(queue) == 13 for queue in runner._queues)
    forced["expert"] = 2
    runner.step(batch)
    assert runner.flushes == B
    assert all(len(queue) == 14 for queue in runner._queues)
    assert runner.last_route.tolist() == [2] * B
    runner.reset([1])
    assert len(runner._queues[1]) == 0
  finally:
    model.router.forward = original


def test_runner_switches_to_pickup_faster_than_to_sort(model: Top1MoEACT) -> None:
  cfg = model.cfg
  batch = _batch(cfg)
  for key in ("action", "action_is_pad"):
    batch.pop(key)
  runner = MoERunner(model, n_action_steps=15, switch_after=3, switch_after_to_pickup=1)
  forced = {"expert": 2}
  original = model.router.forward

  def pinned(*args, **kwargs):
    logits = original(*args, **kwargs)
    choice = torch.full_like(logits, -1e4)
    choice[:, forced["expert"]] = 1e4
    return choice

  model.router.forward = pinned
  try:
    runner.step(batch)
    assert runner.last_route.tolist() == [2] * B
    forced["expert"] = 0
    runner.step(batch)
    assert runner.last_route.tolist() == [0] * B  # pickup: one frame is enough
    forced["expert"] = 2
    runner.step(batch)
    runner.step(batch)
    assert runner.last_route.tolist() == [0] * B  # sort: three frames needed
    runner.step(batch)
    assert runner.last_route.tolist() == [2] * B
  finally:
    model.router.forward = original


def test_runner_min_prob_blocks_a_plurality_switch(model: Top1MoEACT) -> None:
  cfg = model.cfg
  batch = _batch(cfg)
  for key in ("action", "action_is_pad"):
    batch.pop(key)
  runner = MoERunner(model, n_action_steps=15, switch_after=1, switch_min_prob=0.5)
  forced = {"row": [1e4, -1e4, -1e4]}
  original = model.router.forward

  def pinned(*args, **kwargs):
    logits = original(*args, **kwargs)
    return torch.tensor([forced["row"]] * logits.shape[0], device=logits.device, dtype=logits.dtype)

  model.router.forward = pinned
  try:
    runner.step(batch)
    assert runner.last_route.tolist() == [0] * B
    forced["row"] = [0.0, 0.2, 0.0]  # argmax 1, but only ~0.38 share
    runner.step(batch)
    runner.step(batch)
    assert runner.last_route.tolist() == [0] * B
    forced["row"] = [0.0, 2.0, 0.0]  # argmax 1 with ~0.79 share: switches
    runner.step(batch)
    assert runner.last_route.tolist() == [1] * B
  finally:
    model.router.forward = original


def test_runner_temporal_head_replaces_router_logits(model: Top1MoEACT) -> None:
  cfg = model.cfg
  batch = _batch(cfg)
  for key in ("action", "action_is_pad"):
    batch.pop(key)
  head = TemporalRouterHead(
    input_dim=2048, hidden_dim=32, num_layers=1, readout_dim=16
  ).to(DEVICE).eval()
  with torch.no_grad():
    head.out.weight.zero_()
    head.out.bias.copy_(torch.tensor([-10.0, 0.0, 10.0], device=DEVICE))
  runner = MoERunner(model, n_action_steps=15, temporal_router_head=head)
  original = model.router.forward

  def pinned(*args, **kwargs):  # the MLP router alone would pick expert 0
    logits = original(*args, **kwargs)
    choice = torch.full_like(logits, -1e4)
    choice[:, 0] = 1e4
    return choice

  model.router.forward = pinned
  try:
    runner.step(batch)
    assert runner.last_route.tolist() == [2] * B  # head wins over the pinned MLP
    assert runner._router_hidden is not None
    assert runner._router_hidden.shape == (1, B, 32)
    before = runner._router_hidden.clone()
    runner.step(batch)
    assert not torch.equal(before, runner._router_hidden)
    runner.reset([1])
    assert torch.equal(runner._router_hidden[:, 1], torch.zeros_like(runner._router_hidden[:, 1]))
    assert not torch.equal(runner._router_hidden[:, 0], torch.zeros_like(runner._router_hidden[:, 0]))
  finally:
    model.router.forward = original


def test_load_temporal_router_head_round_trip(tmp_path) -> None:
  head = TemporalRouterHead(input_dim=2048, hidden_dim=32, num_layers=1, readout_dim=16)
  torch.save(
    {"arch": head.arch(), "state_dict": head.state_dict()}, tmp_path / "router_head.pt"
  )
  loaded = load_temporal_router_head(tmp_path, DEVICE)  # folder form
  assert loaded.arch() == head.arch()
  for want, got in zip(head.parameters(), loaded.parameters(), strict=True):
    assert torch.allclose(want.cpu(), got.cpu())
  with pytest.raises(FileNotFoundError):
    load_temporal_router_head(tmp_path / "missing.pt", DEVICE)
  (tmp_path / "empty").mkdir()
  with pytest.raises(FileNotFoundError):
    load_temporal_router_head(tmp_path / "empty", DEVICE)


def test_parameter_budget_matches_the_plan(model: Top1MoEACT) -> None:
  def millions(module: torch.nn.Module) -> float:
    return sum(parameter.numel() for parameter in module.parameters()) / 1e6

  assert millions(model.backbone.vit) == pytest.approx(22.06, abs=0.1)
  assert millions(model.shared.encoder) == pytest.approx(12.61, abs=0.05)
  assert millions(model.router) == pytest.approx(0.53, abs=0.01)
  assert millions(model.experts[0]) == pytest.approx(16.87, abs=0.05)


def test_checkpoint_round_trip(model: Top1MoEACT, tmp_path) -> None:
  model.state_mean.fill_(0.5)
  save(tmp_path, model, {"step": 3})
  again = load(tmp_path, DEVICE)
  assert torch.equal(again.state_mean, model.state_mean)
  assert again.cfg == model.cfg or again.cfg.backbone_pretrained is False


def test_lerobot_wrapper_trains_and_queues() -> None:
  pytest.importorskip("lerobot")
  from lerobot.configs.types import FeatureType, PolicyFeature
  from top1_moe_act.lerobot_wrapper import Top1MoEACTPolicy, Top1MoEACTPolicyConfig

  cameras = {
    f"observation.images.{side}": PolicyFeature(FeatureType.VISUAL, (3, 360, 360))
    for side in ("right", "left")
  }
  config = Top1MoEACTPolicyConfig(
    device=DEVICE,
    backbone_pretrained=False,
    input_features={**cameras, "observation.state": PolicyFeature(FeatureType.STATE, (16,))},
    output_features={"action": PolicyFeature(FeatureType.ACTION, (16,))},
  )
  assert config.type == "top1_moe_act"
  stats = {key: {"mean": torch.zeros(16), "std": torch.ones(16)} for key in ("observation.state", "action")}
  policy = Top1MoEACTPolicy(config, dataset_stats=stats).to(DEVICE)
  cfg = policy.model.cfg
  assert cfg.camera_keys == ("observation.images.left", "observation.images.right")
  assert cfg.image_size == (364, 364)

  batch = _batch(cfg)
  batch["observation.expert_id"] = torch.tensor([[0], [1], [2], [0]], device=DEVICE)
  policy.train()
  with _autocast():
    loss, metrics = policy.forward(batch)
  loss.backward()
  assert torch.isfinite(loss) and {"loss/l1", "loss/kl", "loss/route_ce", "metrics/route_acc"} <= set(metrics)

  policy.eval()
  observation = {key: value for key, value in batch.items() if key not in ("action", "action_is_pad", "observation.expert_id")}
  action = policy.select_action(observation)
  assert action.shape == (B, 16)
  assert policy.count_queued_actions() == B * (config.n_action_steps - 1)
  policy.drop_queued_actions()
  assert policy.count_queued_actions() == 0

  config.input_features["observation.expert_id"] = PolicyFeature(FeatureType.STATE, (1,))
  with pytest.raises(ValueError):
    config.validate_features()
