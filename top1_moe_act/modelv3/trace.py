"""What the router did in a rollout, step by step, beside what the sim says it should have done.

``PhaseOracle`` reads ``observation.expert_id`` back out of the sim, roughly.
A hand starts in pickup. It is sorting while it carries a brick it has lifted
off the tray, and stays sorting once that brick lies in a bin; a brick dropped
anywhere else sends it back to pickup. The labels the dataset was trained on
came from the plan's stages, so the oracle can lead or trail them by a few
frames around a grasp.

``RouteTrace`` keeps one seed's router softmax, raw argmax, the expert that
ran, the oracle and the flushes. ``draw`` paints it as a timeline PNG: the
three probabilities on top, then strips for the expert that ran, the raw
argmax and the oracle, with a tick at each flush.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from specialist_sim.gripper import HANDS
from top1_moe_act.modelv3.phase import NAMES, PILE_NAMES, label, label_pile

LIFT = 0.015
"""How far over where it was laid a held brick must be to count as carried, in meters."""
COLORS_RGB = ((66, 133, 244), (52, 168, 83), (251, 140, 0))
"""Pickup, bin/uncrossed side, bin/crossed side (ids 0/1/2 in both label spaces)."""


class PhaseOracle:
  """The expert a sort-to-random env is in, from its bricks, bins and hands."""

  def __init__(self, env: Any) -> None:
    self.env = env
    self.bricks: list[int] = []
    self.colors: list[str] = []
    self.sides: dict[int, dict[str, str]] = {}
    self.last: dict[int, dict[str, int | None]] = {}
    self.carrying: list[tuple[bool, ...]] = []
    """Whether each hand carries a lifted brick, per env, at the last call."""

  def reset(self, env_ids: Any) -> None:
    """Read the bins and bricks again; a seed may have rebuilt the room."""
    from specialist_sim.tasks.sort_to_random.task import COLORS
    from top1_moe_act.modelv3.phase import bin_sides

    names = [self.env.model.body(int(body)).name for body in self.env._object_bodies]
    self.bricks = [index for index, name in enumerate(names) if name.startswith("brick_")]
    self.colors = [COLORS[int(names[index].removeprefix("brick_"))] for index in self.bricks]
    for env in env_ids:
      self.sides[int(env)] = bin_sides(self.env)
      self.last[int(env)] = dict.fromkeys(HANDS)

  def __call__(self, hands: np.ndarray) -> list[int]:
    """Every env's label, from the hands ``(envs, driven, 8)`` read this step."""
    from specialist_sim.tasks.sort_to_random.task import _in_bin

    task = self.env.task
    objects = self.env.objects()
    out = []
    self.carrying = []
    for env in range(len(hands)):
      pos = objects.poses[env, self.bricks, :3]
      lifted = objects.held[env, self.bricks] & (pos[:, 2] > objects.laid[env, self.bricks, 2] + LIFT)
      binned = _in_bin(pos, task.red_scale, task.blue_scale, task.swapped) >= 0
      gaps = np.linalg.norm(pos[:, None, :] - hands[env, None, :, :3], axis=-1)
      nearest = gaps.argmin(axis=1)
      last = self.last.setdefault(env, dict.fromkeys(HANDS))
      for brick in np.flatnonzero(lifted).tolist():
        last[HANDS[int(nearest[brick])]] = brick
      self.carrying.append(
        tuple(bool((lifted & (nearest == index)).any()) for index in range(len(HANDS)))
      )
      expert: dict[str, str] = {}
      carried: dict[str, str | None] = {}
      for index, hand in enumerate(HANDS):
        brick = last[hand]
        if brick is None:
          expert[hand], carried[hand] = "pickup", None
          continue
        carrying = bool(lifted[brick]) and int(nearest[brick]) == index
        expert[hand] = "sort" if carrying or bool(binned[brick]) else "pickup"
        carried[hand] = self.colors[brick]
      sides = self.sides.get(env)
      out.append(label(expert, carried, sides) if sides is not None else -1)
    return out


class PileOracle:
  """The expert a ``sort_pile`` rollout is in, from the bricks the hand carries.

  modelv3 addition (``sort_pile``, right hand): pickup (0) unless the right
  hand holds a lifted brick, in which case the expert is that brick's bin
  side (1 = left bin, 2 = right bin, ``label_pile`` ids). Deliberately not
  sticky after a drop (unlike ``PhaseOracle``): with ten cycles an
  episode-long sticky label would mislabel every pickup approach. It trails
  the training label by the drop stage and leads it by the lift instant.
  ``carrying`` is recorded in ``HANDS`` order (left, right) for trace compat.
  """

  def __init__(self, env: Any, driven: Sequence[str] = ("right",)) -> None:
    self.env = env
    self.driven = tuple(driven)
    self.bricks: list[int] = []
    self.colors: list[str] = []
    self.sides: dict[int, dict[str, str]] = {}
    self.carrying: list[tuple[bool, ...]] = []

  def reset(self, env_ids: Any) -> None:
    """Read the bins and bricks again; a seed may have rebuilt the room."""
    from top1_moe_act.modelv3.phase import bin_sides

    names = [self.env.model.body(int(body)).name for body in self.env._object_bodies]
    self.bricks = [index for index, name in enumerate(names) if name.startswith("brick_")]
    task_colors = getattr(self.env.task, "colors", None)
    colors: list[str] = []
    for index in self.bricks:
      suffix = int(names[index].removeprefix("brick_"))
      if task_colors is not None and suffix < len(task_colors):
        colors.append(str(task_colors[suffix]))
      else:  # pragma: no cover - tasks without a colors tuple
        from specialist_sim.tasks.sort_to_random.task import COLORS

        colors.append(COLORS[suffix % len(COLORS)])
    self.colors = colors
    for env in env_ids:
      self.sides[int(env)] = bin_sides(self.env)

  def __call__(self, hands: np.ndarray) -> list[int]:
    """Every env's pile label, from the driven hands ``(envs, driven, 8)``."""
    objects = self.env.objects()
    out = []
    self.carrying = []
    right_slot = self.driven.index("right") if "right" in self.driven else None
    for env in range(len(hands)):
      pos = objects.poses[env, self.bricks, :3]
      lifted = objects.held[env, self.bricks] & (pos[:, 2] > objects.laid[env, self.bricks, 2] + LIFT)
      gaps = np.linalg.norm(pos[:, None, :] - hands[env, None, :, :3], axis=-1)
      nearest = gaps.argmin(axis=1)
      carrying_hands = [
        bool((lifted & (nearest == (self.driven.index(hand) if hand in self.driven else -1))).any())
        if hand in self.driven
        else False
        for hand in HANDS
      ]
      self.carrying.append(tuple(carrying_hands))
      expert: dict[str, str] = {hand: "pickup" for hand in HANDS}
      carried: dict[str, str | None] = {hand: None for hand in HANDS}
      if right_slot is not None:
        held = np.flatnonzero(lifted & (nearest == right_slot)).tolist()
        if held:
          expert["right"] = "sort"
          carried["right"] = self.colors[int(held[0])]
      sides = self.sides.get(env)
      out.append(label_pile(expert, carried, sides) if sides is not None else -1)
    return out


@dataclass
class RouteTrace:
  probs: list[np.ndarray] = field(default_factory=list)
  raw: list[int] = field(default_factory=list)
  route: list[int] = field(default_factory=list)
  oracle: list[int] = field(default_factory=list)
  carrying: list[tuple[bool, ...]] = field(default_factory=list)
  """Whether each hand, left then right, carried a lifted brick; empty with no oracle."""
  flushed: list[bool] = field(default_factory=list)

  def add(
    self,
    probs: np.ndarray,
    raw: int,
    route: int,
    oracle: int,
    flushed: bool,
    carrying: tuple[bool, ...] | None = None,
  ) -> None:
    self.probs.append(probs)
    self.raw.append(raw)
    self.route.append(route)
    self.oracle.append(oracle)
    self.flushed.append(flushed)
    if carrying is not None:
      self.carrying.append(carrying)

  def experts(self) -> str:
    """The experts that ran, in order, as ``0>2>0``."""
    runs = [expert for index, expert in enumerate(self.route) if index == 0 or self.route[index - 1] != expert]
    return ">".join(str(expert) for expert in runs) or "-"

  def flips(self) -> int:
    """How many times the raw argmax changed."""
    return int(np.count_nonzero(np.diff(self.raw))) if self.raw else 0

  def agreement(self) -> float:
    """The share of steps the expert that ran matched the oracle."""
    route, oracle = np.asarray(self.route), np.asarray(self.oracle)
    known = oracle >= 0
    return float(np.mean(route[known] == oracle[known])) if known.any() else float("nan")

  def arrays(self) -> dict[str, np.ndarray]:
    return {
      "probs": np.asarray(self.probs, np.float32).reshape(len(self.probs), -1),
      "raw": np.asarray(self.raw, np.int64),
      "route": np.asarray(self.route, np.int64),
      "oracle": np.asarray(self.oracle, np.int64),
      "flushed": np.asarray(self.flushed, np.bool_),
      "carrying": np.asarray(self.carrying, np.bool_).reshape(len(self.carrying), -1),
    }


def status(
  probs: np.ndarray,
  route: int,
  oracle: int | None,
  carrying: tuple[bool, ...] | None = None,
  names: Sequence[str] = NAMES,
) -> str:
  """One line for the viewer: each expert's probability, the one running, and the oracle."""
  shares = "  ".join(f"{name} {share:.2f}" for name, share in zip(names, probs.tolist(), strict=True))
  line = f"router  {shares}   running {names[route]}"
  if oracle is not None and oracle >= 0:
    line += f"   oracle {names[oracle]}" + ("" if oracle == route else "  MISMATCH")
  if carrying is not None:
    held = [hand for hand, holds in zip(HANDS, carrying, strict=True) if holds]
    line += f"   carrying {' '.join(held) or 'none'}"
  return line


def draw(
  trace: RouteTrace, path: Path, step_dt: float, title: str, names: Sequence[str] = NAMES
) -> None:
  from PIL import Image, ImageDraw

  steps = len(trace.route)
  if steps == 0:
    return
  left, plot, strip, gap = 110, 160, 18, 6
  scale = max(1, 1400 // steps)
  width = left + steps * scale + 10
  rows = ("ran", "argmax", "oracle")
  carrying = np.asarray(trace.carrying, np.bool_).reshape(len(trace.carrying), -1)
  top = 24
  height = top + plot + gap + (len(rows) + carrying.shape[1]) * (strip + gap) + 22
  image = Image.new("RGB", (width, height), "white")
  pen = ImageDraw.Draw(image)
  pen.text((4, 4), title, fill="black")
  pen.rectangle([left, top, left + steps * scale, top + plot], outline=(200, 200, 200))
  half = top + plot / 2
  pen.line([left, half, left + steps * scale, half], fill=(230, 230, 230))
  probs = np.asarray(trace.probs, np.float64)
  for expert, color in enumerate(COLORS_RGB[: probs.shape[1]]):
    points = [
      (left + (step + 0.5) * scale, top + plot * (1 - probs[step, expert])) for step in range(steps)
    ]
    pen.line(points, fill=color, width=2)
    pen.text((4, top + 14 * expert), names[expert], fill=color)
  y = top + plot + gap
  for name, values in zip(rows, (trace.route, trace.raw, trace.oracle), strict=True):
    pen.text((4, y + 3), name, fill="black")
    for step, value in enumerate(values):
      color = COLORS_RGB[value] if 0 <= value < len(COLORS_RGB) else (180, 180, 180)
      pen.rectangle([left + step * scale, y, left + (step + 1) * scale - 1, y + strip], fill=color)
    y += strip + gap
  for hand, name in enumerate(HANDS[: carrying.shape[1]]):
    pen.text((4, y + 3), f"{name} carries", fill="black")
    pen.rectangle([left, y, left + steps * scale, y + strip], fill=(235, 235, 235))
    for step in np.flatnonzero(carrying[:, hand]).tolist():
      pen.rectangle([left + step * scale, y, left + (step + 1) * scale - 1, y + strip], fill=(60, 60, 60))
    y += strip + gap
  for step in np.flatnonzero(trace.flushed).tolist():
    x = left + step * scale
    pen.line([x, top, x, y - gap], fill="black", width=1)
  for second in range(0, int(steps * step_dt) + 1, 5):
    x = left + second / step_dt * scale
    pen.text((x, y), f"{second}s", fill="black")
  path.parent.mkdir(parents=True, exist_ok=True)
  image.save(path)
