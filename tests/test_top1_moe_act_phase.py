"""The expert label a tagged two-handed plan records, and the plan field behind it."""

from pathlib import Path

import numpy as np
import pytest
from pathing.plan import Plan, load
from top1_moe_act.phase import (
  CROSSED,
  LEFT_BIN,
  PICKUP,
  RIGHT_BIN,
  UNCROSSED,
  label,
  label_pile,
  runs,
  unrun,
)

SIDES = {"left": "blue", "right": "red"}


def test_pickup_until_both_hands_sort() -> None:
  carried = {"left": "blue", "right": "red"}
  assert label({"left": "pickup", "right": "pickup"}, carried, SIDES) == PICKUP
  assert label({"left": "sort", "right": "pickup"}, carried, SIDES) == PICKUP
  assert label({"left": "sort", "right": "sort"}, carried, SIDES) == UNCROSSED


def test_crossed_when_the_left_brick_belongs_on_the_right() -> None:
  both = {"left": "sort", "right": "sort"}
  assert label(both, {"left": "red", "right": "blue"}, SIDES) == CROSSED
  assert label(both, {"left": None, "right": "blue"}, SIDES) == CROSSED
  assert label(both, {"left": None, "right": "red"}, SIDES) == UNCROSSED


def test_runs_round_trip() -> None:
  labels = np.array([0, 0, 0, 2, 2, 0, 0], np.int64)
  encoded = runs(labels)
  assert encoded == [[0, 0], [3, 2], [5, 0]]
  assert np.array_equal(unrun(encoded, len(labels)), labels)
  with pytest.raises(ValueError):
    unrun([[0, 3]], 2)


PILE_SIDES = {"left": "red", "right": "blue"}


def test_pile_labels_by_the_destination_bin() -> None:
  # The pile's red bin sits on the left (+y) and its blue bin on the right,
  # whichever hand carries the brick there.
  assert label_pile({"left": "pickup", "right": "pickup"}, {"left": "red", "right": "blue"}, PILE_SIDES) == PICKUP
  assert label_pile({"left": "sort", "right": "pickup"}, {"left": "red", "right": None}, PILE_SIDES) == LEFT_BIN
  assert label_pile({"left": "sort", "right": "pickup"}, {"left": "blue", "right": None}, PILE_SIDES) == RIGHT_BIN
  assert label_pile({"left": "pickup", "right": "sort"}, {"left": None, "right": "red"}, PILE_SIDES) == LEFT_BIN
  assert label_pile({"left": "pickup", "right": "sort"}, {"left": None, "right": "blue"}, PILE_SIDES) == RIGHT_BIN
  # A sorting hand whose brick color is unknown names no bin.
  assert label_pile({"left": "sort", "right": "pickup"}, {"left": None, "right": None}, PILE_SIDES) == PICKUP
  # Both hands sorting would need a fourth, split label; a pile cycle sorts
  # one brick at a time, so the left hand's destination stands in.
  both = {"left": "sort", "right": "sort"}
  assert label_pile(both, {"left": "blue", "right": "red"}, PILE_SIDES) == RIGHT_BIN


def test_sort_pile_names_its_pile_experts() -> None:
  plan = load(Path("pathing/plans/sort_pile.json"))
  tags = {
    run.name: [(stage.name, stage.expert) for stage in run.stages if stage.expert]
    for run in plan.runs
  }
  assert tags["right cycle"] == [
    ("above the top brick", "pickup"),
    ("lift", "sort"),
    ("back off the bin", "pickup"),
  ]
  assert tags["left hold"] == [("home", "pickup")]


def test_sort_to_random_names_its_experts() -> None:
  plan = load(Path("pathing/plans/sort_to_random.json"))
  tags = {
    run.name: [(stage.name, stage.expert) for stage in run.stages if stage.expert]
    for run in plan.runs
  }
  assert tags["right"] == [("home", "pickup"), ("back up", "sort")]
  assert tags["left"] == [("home", "pickup"), ("back up", "sort")]
  assert tags["right to bin"][0][1] == "sort"
  assert tags["left to bin"][0][1] == "sort"


@pytest.mark.parametrize("hand", ["left", "right"])
def test_a_whiff_names_sort_only_on_the_retry_lift(hand: str) -> None:
  plan = load(Path(f"pathing/plans/sort_to_random_whiff_{hand}.json"))
  run = next(run for run in plan.runs if run.name == f"{hand} whiff")
  names = [stage.name for stage in run.stages]
  tags = [(stage.name, stage.expert) for stage in run.stages if stage.expert]
  assert names.index("close on air") < names.index("close gripper")
  assert tags == [("home", "pickup"), ("back up", "sort")]
  assert run.stages[-1].name == "back up"


def test_expert_round_trips_and_untagged_stages_stay_unchanged() -> None:
  raw = load(Path("pathing/plans/sort_to_random.json")).to_dict()
  assert Plan.from_dict(raw).to_dict() == raw
  untagged = load(Path("pathing/plans/sort.json")).to_dict()
  assert all("expert" not in stage for run in untagged["runs"] for stage in run["stages"])
  raw["runs"][0]["stages"][0]["expert"] = "place"
  with pytest.raises(ValueError, match="expert"):
    Plan.from_dict(raw)
