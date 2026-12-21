"""Grasp residuals on an ACT decoder token.

``GraspResidual`` is the ensemble model. It is wider than the first version
and writes a jaw-frame ``Δx Δy Δz`` and a yaw about that jaw axis for each
hand. ``Δx`` runs along the fingers, ``Δy`` across the pads, ``Δz`` along the
approach. The yaw turns the fingers onto the brick's long axis. Half a turn
is the same grip, so the yaw is allowed up to a right angle, which is as far
as a finger axis can be from lying along the brick. The last layer starts at
zero, so the blended setpoint is unchanged until the layer learns.

The nudge is added after the temporal ensemble, in meters, and only while the
chunk just predicted is a descent or a close and the blended setpoint is in
the low part of that plan. A short re-descent counts: the hand often comes
back down and stops short of the brick. A hover and a carry are left alone.
The close itself is included, so the hand does not slide back to the
uncorrected pose as the jaw shuts.

``ChunkResidual`` is the earlier open-loop model, ``512 → 32 → 4``, xy only.
An older ``.pt`` still loads into it.
"""

from __future__ import annotations

import math

import torch
from torch import nn

WIDTH = 512
HIDDEN = 128
# Meters. A brick about 5 cm across still meets the pads inside roughly ±2 cm.
LIMIT = 0.02
# The short re-descent stops high. Four centimeters reaches a brick the plan missed.
LIMIT_Z = 0.04
# A finger axis is at most a right angle from lying along the brick, or along it
# flipped. Half a turn is the same grip on this brick.
LIMIT_YAW = math.pi / 2
# A chunk that falls at least this far from its first setpoint has a descent.
DESCENT = 0.04
# A planned drop this small is still a re-grasp. The ensemble model uses it.
SHALLOW = 0.01
# Steps this close to the chunk's lowest setpoint are the grasp.
BOTTOM = 0.03
# Opening above this at the start, and below it at the end, is a close.
CLOSING_FROM = 0.2
CLOSING_TO = 0.05


class GraspResidual(nn.Module):
  """``512 → hidden → hidden // 2 → 8``. Left ``Δx Δy Δz Δyaw``, then right."""

  def __init__(
    self,
    hidden: int = HIDDEN,
    hidden2: int | None = None,
    limit: float = LIMIT,
    limit_z: float = LIMIT_Z,
    limit_yaw: float = LIMIT_YAW,
  ) -> None:
    super().__init__()
    if hidden < 2:
      raise ValueError("hidden starts at 2")
    mid = hidden // 2 if hidden2 is None else hidden2
    if mid < 1:
      raise ValueError("the second layer needs at least one unit")
    self.limit = limit
    self.limit_z = limit_z
    self.limit_yaw = limit_yaw
    self.hidden = nn.Linear(WIDTH, hidden)
    self.hidden2 = nn.Linear(hidden, mid)
    self.out = nn.Linear(mid, 8)
    nn.init.xavier_uniform_(self.hidden.weight)
    nn.init.zeros_(self.hidden.bias)
    nn.init.xavier_uniform_(self.hidden2.weight)
    nn.init.zeros_(self.hidden2.bias)
    nn.init.zeros_(self.out.weight)
    nn.init.zeros_(self.out.bias)
    self.enabled = True

  def forward(self, tokens: torch.Tensor) -> torch.Tensor:
    """Jaw-frame nudges, ``(..., 8)``, before the tanh limit."""
    hidden = torch.relu(self.hidden(tokens))
    return self.out(torch.relu(self.hidden2(hidden)))

  def correct_action(
    self, token: torch.Tensor, command: torch.Tensor, plan: torch.Tensor
  ) -> torch.Tensor:
    """Add the nudge to one ensembled setpoint.

    ``token`` is ``(batch, 512)``, the decoder token for the newest action.
    ``command`` is ``(batch, 16)``, the blended setpoint, and ``plan`` is
    ``(batch, steps, 16)``, the chunk just predicted. Both poses are left
    gripper then right, each ``x y z qw qx qy qz opening``, in meters and
    radians. The yaw is about the jaw's own z. The opening is unchanged.
    """
    if not self.enabled:
      return command
    device = self.hidden.weight.device
    token = token.detach().to(device=device, dtype=torch.float32)
    command = command.detach().to(device=device, dtype=torch.float32)
    plan = plan.detach().to(device=device, dtype=torch.float32)
    raw = torch.tanh(self.forward(token))
    one = [self.limit, self.limit, self.limit_z, self.limit_yaw]
    delta = raw * raw.new_tensor(one + one)
    corrected = command.clone()
    for hand in range(2):
      base = hand * 8
      gate = _ensemble_gate(
        plan[:, :, base + 2],
        plan[:, :, base + 7],
        command[:, base + 2],
        command[:, base + 7],
      )
      quat = command[:, base + 3 : base + 7]
      step = hand * 4
      world = _jaw_to_world(quat, delta[:, step : step + 3])
      corrected[:, base : base + 3] = command[
        :, base : base + 3
      ] + world * gate.unsqueeze(-1)
      dyaw = delta[:, step + 3] * gate.to(delta.dtype)
      corrected[:, base + 3 : base + 7] = _spin_jaw(quat, dyaw)
    return corrected


class ChunkResidual(nn.Module):
  """``512 → 32 → 4``. The four outputs are left ``Δx Δy``, then right."""

  def __init__(self, hidden: int = 32, limit: float = LIMIT) -> None:
    super().__init__()
    self.limit = limit
    self.hidden = nn.Linear(WIDTH, hidden)
    self.out = nn.Linear(hidden, 4)
    nn.init.xavier_uniform_(self.hidden.weight)
    nn.init.zeros_(self.hidden.bias)
    nn.init.zeros_(self.out.weight)
    nn.init.zeros_(self.out.bias)
    self.enabled = True

  def forward(self, tokens: torch.Tensor) -> torch.Tensor:
    """Jaw-frame nudges, ``(..., 4)``, before the tanh limit."""
    return self.out(torch.relu(self.hidden(tokens)))

  def correct_chunk(self, tokens: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Add the nudge to a chunk of setpoints.

    ``tokens`` is ``(batch, steps, 512)`` and ``actions`` is ``(batch, steps, 16)``.
    ``z``, the quaternion and the opening are unchanged.
    """
    if not self.enabled:
      return actions
    device = self.hidden.weight.device
    tokens = tokens.detach().to(device=device, dtype=torch.float32)
    actions = actions.detach().to(device=device, dtype=torch.float32)
    delta = torch.tanh(self.forward(tokens)) * self.limit
    corrected = actions.clone()
    for hand in range(2):
      base = hand * 8
      z = actions[:, :, base + 2]
      opening = actions[:, :, base + 7]
      lowest = z.amin(dim=1, keepdim=True)
      descends = z[:, :1] > lowest + DESCENT
      closes = (opening[:, :1] > CLOSING_FROM) & (opening[:, -1:] < CLOSING_TO)
      at_grasp = z <= lowest + BOTTOM
      gate = (descends | closes) & at_grasp
      quat = actions[:, :, base + 3 : base + 7]
      world = _jaw_to_world(quat, delta[:, :, hand * 2 : hand * 2 + 2])
      corrected[:, :, base : base + 2] = actions[
        :, :, base : base + 2
      ] + world * gate.unsqueeze(-1)
    return corrected


def _ensemble_gate(
  z: torch.Tensor, opening: torch.Tensor, z_cmd: torch.Tensor, open_cmd: torch.Tensor
) -> torch.Tensor:
  """True on a blended setpoint that is in the low part of a descent or a close.

  ``z`` and ``opening`` are ``(batch, steps)`` from the chunk just predicted.
  A drop of ``SHALLOW`` counts, so a re-grasp that only comes down a couple of
  centimeters is still corrected. The band is the bottom three tenths of the
  drop, and at least ``BOTTOM``, so that short drop is corrected the whole way
  and a long approach is corrected only near the brick.
  """
  lowest = z.amin(dim=1)
  span = z[:, 0] - lowest
  descends = span > SHALLOW
  closes = (opening[:, 0] > CLOSING_FROM) & (opening[:, -1] < CLOSING_TO)
  band = torch.clamp(span * 0.3, min=BOTTOM)
  low = z_cmd <= lowest + band
  shutting = open_cmd < CLOSING_FROM
  at_close = z_cmd <= lowest + BOTTOM
  return (descends | closes) & (low | (shutting & at_close))


def _spin_jaw(quat: torch.Tensor, dyaw: torch.Tensor) -> torch.Tensor:
  """``quat`` (wxyz) rotated by ``dyaw`` radians about its own z axis."""
  half = 0.5 * dyaw
  turn_w = torch.cos(half).unsqueeze(-1)
  turn_z = torch.sin(half).unsqueeze(-1)
  w = quat[..., :1]
  x = quat[..., 1:2]
  y = quat[..., 2:3]
  z = quat[..., 3:4]
  spun = torch.cat(
    (
      w * turn_w - z * turn_z,
      x * turn_w + y * turn_z,
      y * turn_w - x * turn_z,
      z * turn_w + w * turn_z,
    ),
    dim=-1,
  )
  return spun / spun.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _jaw_to_world(quat: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
  """Rotate a jaw-frame offset into world axes. ``quat`` is ``wxyz``.

  A ``Δx Δy`` comes back as world ``x y``. A ``Δx Δy Δz`` comes back as world
  ``x y z``.
  """
  planar = delta.shape[-1] == 2
  if planar:
    zeros = torch.zeros(*delta.shape[:-1], 1, device=delta.device, dtype=delta.dtype)
    delta = torch.cat((delta, zeros), dim=-1)
  w = quat[..., :1]
  u = quat[..., 1:]
  lift = torch.cross(u, delta, dim=-1)
  rotated = delta + 2.0 * (w * lift + torch.cross(u, lift, dim=-1))
  return rotated[..., :2] if planar else rotated


def flat_parameters(module: nn.Module) -> torch.Tensor:
  """The trainable weights as one cpu vector."""
  return torch.nn.utils.parameters_to_vector(module.parameters()).detach().cpu().clone()


def assign_parameters(module: nn.Module, theta: torch.Tensor) -> None:
  """Write ``theta`` back into ``module``, on the device the module already uses."""
  params = list(module.parameters())
  if not params:
    return
  device = params[0].device
  torch.nn.utils.vector_to_parameters(
    theta.detach().to(device=device, dtype=torch.float32).contiguous(),
    params,
  )


def noise_scale(module: nn.Module, sigma: float) -> torch.Tensor:
  """Per-weight scale so one sample moves a layer's pre-activation by about ``sigma``.

  A 512-wide layer would otherwise turn isotropic noise into a huge nudge.
  """
  scales = []
  for parameter in module.parameters():
    fan = parameter.shape[1] if parameter.ndim == 2 else 1.0
    scales.append(torch.full_like(parameter, sigma / math.sqrt(fan)).reshape(-1))
  return torch.cat(scales)


def self_check() -> None:
  """Zero weights leave the setpoint alone, and a low re-descent takes the nudge."""
  _check_ensemble()
  _check_yaw()
  _check_chunk()


def _check_ensemble() -> None:
  net = GraspResidual()
  steps = 10
  plan = torch.zeros(1, steps, 16)
  plan[..., 3] = 1.0
  plan[..., 11] = 1.0
  plan[..., 7] = 0.7
  plan[..., 15] = 0.7
  plan[0, :, 2] = torch.linspace(1.0, 0.8, steps)
  plan[0, :, 10] = 1.0
  token = torch.randn(1, WIDTH)
  command = plan[:, 0].clone()
  same = net.correct_action(token, command, plan)
  if not torch.equal(same, command):
    raise RuntimeError("a zero last layer changed the setpoint")

  with torch.no_grad():
    net.out.bias.copy_(torch.tensor([5.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
  shift = LIMIT * math.tanh(5.0)
  drop = LIMIT_Z * math.tanh(5.0)
  top = net.correct_action(token, command, plan)
  if not torch.equal(top, command):
    raise RuntimeError("the top of a long descent was nudged")

  bottom = command.clone()
  bottom[:, 2] = 0.8
  nudged = net.correct_action(token, bottom, plan)
  if not torch.allclose(nudged[0, 0], bottom[0, 0] + shift, atol=1e-5):
    raise RuntimeError("the bottom of the descent was not nudged along x")
  if not torch.allclose(nudged[0, 2], bottom[0, 2] + drop, atol=1e-5):
    raise RuntimeError("the bottom of the descent was not nudged along z")
  if not torch.allclose(nudged[0, 8:11], bottom[0, 8:11]):
    raise RuntimeError("the other hand was nudged")

  outside = command.clone()
  outside[:, 2] = 0.8 + 0.06 + 0.01
  if not torch.equal(net.correct_action(token, outside, plan), outside):
    raise RuntimeError("a setpoint above the low band was nudged")
  inside = command.clone()
  inside[:, 2] = 0.8 + 0.05
  held = net.correct_action(token, inside, plan)
  if not torch.allclose(held[0, 2], inside[0, 2] + drop, atol=1e-5):
    raise RuntimeError("a setpoint inside the low band was not nudged")

  shallow = plan.clone()
  shallow[0, :, 2] = torch.linspace(0.20, 0.18, steps)
  short = shallow[:, 0].clone()
  short[:, 2] = 0.18
  reached = net.correct_action(token, short, shallow)
  if not torch.allclose(reached[0, 2], short[0, 2] + drop, atol=1e-5):
    raise RuntimeError("a short re-descent was not nudged")

  hover = plan.clone()
  hover[..., 2] = 1.0
  hover[0, :, 10] = 1.0
  flat = hover[:, 0].clone()
  if not torch.equal(net.correct_action(token, flat, hover), flat):
    raise RuntimeError("a hover was nudged")

  lift = plan.clone()
  lift[0, :, 2] = torch.linspace(0.8, 1.0, steps)
  lift[0, :, 10] = torch.linspace(0.8, 1.0, steps)
  lift[..., 7] = -0.15
  lift[..., 15] = -0.15
  carry = lift[:, 0].clone()
  if not torch.equal(net.correct_action(token, carry, lift), carry):
    raise RuntimeError("a carry was nudged")

  closing = hover.clone()
  closing[0, :, 7] = torch.linspace(0.7, -0.15, steps)
  shut = closing[:, 0].clone()
  closed = net.correct_action(token, shut, closing)
  if not torch.allclose(closed[0, 0], shut[0, 0] + shift, atol=1e-5):
    raise RuntimeError("a close was not shifted with the jaw")
  if not torch.allclose(closed[0, 2], shut[0, 2] + drop, atol=1e-5):
    raise RuntimeError("a close was not dropped along z")

  yaw = math.tau / 4.0
  turned = shut.clone()
  turned[:, 3] = math.cos(yaw / 2.0)
  turned[:, 6] = math.sin(yaw / 2.0)
  spun = net.correct_action(token, turned, closing)
  if not torch.allclose(spun[0, 0], turned[0, 0], atol=1e-5):
    raise RuntimeError("a jaw-frame x nudge leaked into world x")
  if not torch.allclose(spun[0, 1], turned[0, 1] + shift, atol=1e-5):
    raise RuntimeError("a jaw-frame x nudge did not follow the gripper yaw")
  if not torch.allclose(spun[0, 2], turned[0, 2] + drop, atol=1e-5):
    raise RuntimeError("a jaw-frame z nudge did not stay on world z through yaw")

  net.enabled = False
  if not torch.equal(net.correct_action(token, bottom, plan), bottom):
    raise RuntimeError("a disabled residual still nudged")


def _check_yaw() -> None:
  """A yaw bias spins the jaw about its own z and leaves the position alone."""
  net = GraspResidual()
  steps = 10
  plan = torch.zeros(1, steps, 16)
  plan[..., 3] = 1.0
  plan[..., 11] = 1.0
  plan[..., 7] = 0.7
  plan[..., 15] = 0.7
  plan[0, :, 2] = torch.linspace(1.0, 0.8, steps)
  plan[0, :, 10] = 1.0
  command = plan[:, -1].clone()
  with torch.no_grad():
    net.out.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0]))
  spun = net.correct_action(torch.randn(1, WIDTH), command, plan)
  turn = LIMIT_YAW * math.tanh(5.0)
  half = 0.5 * turn
  if not torch.allclose(spun[0, :3], command[0, :3]):
    raise RuntimeError("a yaw nudge moved the setpoint")
  if not torch.allclose(spun[0, 3], torch.cos(torch.tensor(half)), atol=1e-5):
    raise RuntimeError("the jaw did not yaw about its z axis")
  if not torch.allclose(spun[0, 6], torch.sin(torch.tensor(half)), atol=1e-5):
    raise RuntimeError("the jaw yaw leaked out of z")
  if not torch.allclose(spun[0, 8:], command[0, 8:]):
    raise RuntimeError("a left yaw changed the right gripper")
  if not torch.allclose(spun[0, 7], command[0, 7]):
    raise RuntimeError("a yaw nudge changed the opening")
  hover = plan.clone()
  hover[..., 2] = 1.0
  flat = hover[:, 0].clone()
  if not torch.equal(net.correct_action(torch.zeros(1, WIDTH), flat, hover), flat):
    raise RuntimeError("a hover was yawed")


def _check_chunk() -> None:
  """The open-loop xy residual still leaves a hover alone and shifts a close."""
  net = ChunkResidual()
  steps = 10
  actions = torch.zeros(1, steps, 16)
  actions[..., 3] = 1.0
  actions[..., 7] = 0.7
  actions[..., 2] = torch.linspace(1.0, 0.8, steps)
  actions[..., 10] = 1.0
  actions[..., 11] = 1.0
  actions[..., 15] = 0.7
  tokens = torch.randn(1, steps, WIDTH)
  same = net.correct_chunk(tokens, actions)
  if not torch.equal(same, actions):
    raise RuntimeError("a zero last layer changed the chunk")
  with torch.no_grad():
    net.out.bias.copy_(torch.tensor([5.0, 0.0, 0.0, 0.0]))
  nudged = net.correct_chunk(tokens, actions)
  shift = LIMIT * math.tanh(5.0)
  if not torch.allclose(nudged[0, 0, :2], actions[0, 0, :2]):
    raise RuntimeError("the top of the descent was nudged")
  if not torch.allclose(nudged[0, -1, 0], actions[0, -1, 0] + shift, atol=1e-5):
    raise RuntimeError("the bottom of the descent was not nudged along x")
  if not torch.allclose(nudged[0, -1, 2], actions[0, -1, 2]):
    raise RuntimeError("the open-loop residual changed z")
  hover = actions.clone()
  hover[..., 2] = 1.0
  if not torch.equal(net.correct_chunk(tokens, hover), hover):
    raise RuntimeError("a hover chunk was nudged")
