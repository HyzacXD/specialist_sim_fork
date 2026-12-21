"""The expert a two-handed sort episode is in at each row: ``observation.expert_id``.

A plan stage may say ``"expert": "pickup"`` or ``"expert": "sort"``. That holds
for its hand until a later stage on that hand names the other, and both hands
start in ``pickup``. A row is

* ``0`` pickup: either hand is still in ``pickup``.
* ``1`` sort, uncrossed: both hands are in ``sort``, and each carries the color
  of the bin on its own side (left to left, right to right).
* ``2`` sort, crossed: both hands are in ``sort``, and each carries the color
  of the bin on the other side.

The color a hand carries is the last brick it locked. The bin on a hand's side
is the one toward that hand across the desk (``gripper.ACROSS``: left is +y).
Both are read as the seed laid them, so swapped bins or bricks still label
right.

An episode stores the labels in ``meta["expert_id"]`` as runs, ``[[row, id],
...]``, each holding from its row until the next. Training reads them as an
``int64`` of shape ``(1,)``, never as part of ``observation.state``. The policy
never sees them at inference.

The pile (``sort_pile``) labels by destination instead, because its cycles
run one brick at a time and the two hands need not carry opposite colors:
``label_pile`` reads ``0`` pickup while no hand is sorting, ``1`` while the
sorting hand's brick belongs to the left bin, and ``2`` for the right bin.
Which face of the desk a bin sits on is ``bin_sides`` read backward, so the
ids stay left and right however the bins were laid. Recording both hands at
once would need a fourth id for the rows where they sort to opposite bins;
the pile plans sort one brick at a time, so that row never occurs and the
left hand's destination stands in if it somehow does.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from specialist_sim.gripper import ACROSS, HANDS

PICKUP = 0
UNCROSSED = 1
CROSSED = 2
NAMES = ("pickup", "sort_uncrossed", "sort_crossed")
LEFT_BIN = 1
RIGHT_BIN = 2
PILE_NAMES = ("pickup", "sort_to_left_bin", "sort_to_right_bin")
META_KEY = "expert_id"
COLUMN = "expert_id"
FEATURE = "observation.expert_id"


def label(
  expert: Mapping[str, str],
  carried: Mapping[str, str | None],
  sides: Mapping[str, str],
) -> int:
  """One row's label.

  ``expert`` is each hand's ``pickup`` or ``sort``, ``carried`` the color each
  hand last locked, and ``sides`` the bin color on each hand's side. The left
  hand decides crossed, as the right carries the other color; with its brick
  color unknown the right hand does.
  """
  if any(expert.get(hand, "pickup") != "sort" for hand in HANDS):
    return PICKUP
  for hand in HANDS:
    color = carried.get(hand)
    if color is not None:
      return UNCROSSED if color == sides[hand] else CROSSED
  return UNCROSSED


def label_pile(
  expert: Mapping[str, str],
  carried: Mapping[str, str | None],
  sides: Mapping[str, str],
) -> int:
  """One pile row's label: pickup, or the bin side the sorting hand aims at.

  ``expert`` and ``carried`` are as in ``label`` and ``sides`` maps each hand
  to the color of the bin on its side. A hand in ``sort`` whose brick color
  is unknown does not name a bin. When both hands sort, the left hand's
  destination stands in, as a pile cycle sorts one brick at a time.
  """
  for hand in HANDS:
    if expert.get(hand, "pickup") != "sort":
      continue
    color = carried.get(hand)
    if color is None:
      continue
    return LEFT_BIN if color == sides["left"] else RIGHT_BIN
  return PICKUP


def bin_sides(env: Any) -> dict[str, str]:
  """The bin color on each hand's side, from the ``red_bin`` and ``blue_bin`` bodies."""
  import mujoco

  across: dict[str, float] = {}
  for color in ("red", "blue"):
    body = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, f"{color}_bin")
    if body < 0:
      raise ValueError(f"an expert label needs a red and a blue bin, and there is no {color}_bin")
    across[color] = float(env.sim.xpos[0, body, 1])
  if abs(across["red"] - across["blue"]) < 1e-6:
    raise ValueError("the red and blue bins sit at the same y, so neither is on a side")
  toward_left = max(across, key=lambda color: across[color])
  toward_right = min(across, key=lambda color: across[color])
  return {
    hand: toward_left if ACROSS[hand] > 0 else toward_right for hand in HANDS
  }


def tagged(plan: Any) -> bool:
  """Whether any stage of ``plan`` names an expert."""
  return any(stage.expert is not None for run in plan.runs for stage in run.stages)


def runs(labels: Sequence[int]) -> list[list[int]]:
  """``labels`` as ``[[row, id], ...]``, one entry where the id changes."""
  out: list[list[int]] = []
  for row, value in enumerate(labels):
    if not out or out[-1][1] != int(value):
      out.append([row, int(value)])
  return out


def unrun(encoded: Sequence[Sequence[int]], rows: int) -> np.ndarray:
  """The ``rows`` labels ``encoded`` holds, ``(rows,)`` int64."""
  out = np.zeros(rows, np.int64)
  if not encoded:
    raise ValueError("expert runs are empty")
  for (start, value), nxt in zip(encoded, [*encoded[1:], [rows, 0]], strict=True):
    if not 0 <= int(value) < len(NAMES):
      raise ValueError(f"expert id {value} is not one of 0..{len(NAMES) - 1}")
    out[int(start) : int(nxt[0])] = int(value)
  return out


def episode_labels(path: Path) -> np.ndarray | None:
  """Every row's label in the episode ``path``, or ``None`` when it has none."""
  from specialist_sim import episode

  loaded = episode.load(path)
  encoded = loaded.meta.get(META_KEY)
  if encoded is None:
    return None
  return unrun(encoded, len(loaded.rows.timestamp))


def frame_labels(path: Path, capture_rows: np.ndarray) -> np.ndarray | None:
  """The label at each frame's capture row, ``(frames,)`` int64, or ``None``."""
  labels = episode_labels(path)
  if labels is None:
    return None
  return labels[np.clip(np.asarray(capture_rows, np.int64), 0, len(labels) - 1)]


class PlanPhase:
  """Labels one played episode from the player's per-hand expert and brick color.

  ``pile`` labels by destination bin (``label_pile``) for the one-brick-at-a-
  time pile cycles; otherwise the two-handed crossed/uncrossed ``label``.
  """

  def __init__(self, plan: Any, env: Any, pile: bool = False) -> None:
    missing = [hand for hand in HANDS if hand not in {run.hand for run in plan.runs}]
    if missing:
      raise ValueError(
        f"expert labels are for two-handed plans, and this one has no {missing[0]} run"
      )
    self.sides = bin_sides(env)
    self.pile = pile
    self.labels: list[int] = []

  def record(self, expert: Mapping[str, str], carried: Mapping[str, str | None]) -> int:
    value = (
      label_pile(expert, carried, self.sides)
      if self.pile
      else label(expert, carried, self.sides)
    )
    self.labels.append(value)
    return value

  def meta(self) -> dict[str, Any]:
    """The key an episode's ``meta`` stores, or nothing before any row."""
    return {META_KEY: runs(self.labels)} if self.labels else {}
