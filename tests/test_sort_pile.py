"""The pile task: a tray grown by a quarter, bins locked at 120% and widened,
ten bricks dropped over the tray, and sorting five to ten into one bin."""

from collections import Counter
from dataclasses import fields
from typing import cast

import mujoco
import numpy as np
import pytest
from pathing.tasks import make_task, task_schema

from fixtures.lego import brick_q
from fixtures.scene import BLIND
from specialist_sim import rotation
from specialist_sim.arrays import Float64Array
from specialist_sim.env import Env, Objects, Start
from specialist_sim.gripper import HANDS
from specialist_sim.tasks import desk
from specialist_sim.tasks.sort_lego.measures import (
  BIN_FLOOR,
  BIN_INSIDE,
  BIN_SIZE,
  TRAY_FLOOR,
)
from specialist_sim.tasks.sort_pile import SortPile
from specialist_sim.tasks.sort_pile.task import (
  BIN_BREADTH_SCALE,
  BIN_CENTERS,
  BIN_SCALE,
  BIN_SPAN,
  N_BRICKS,
  TRAY_EXPANSION,
  TRAY_SIZE,
  Rect,
  _corners,
  _floor_half,
  _footprint_half,
  _in_bin,
  _pile,
  _rect_gap,
)
from specialist_sim.tasks.sort_to_random import task as random_task
from specialist_sim.tasks.sort_to_random.task import BRICK_SIZE, TRAY_CENTER


def _slots(color: str) -> Float64Array:
  """Ten flat resting spots in a bin, ``(10, 3)``: eight on its flat floor
  (two along its length by four across its widened breadth), then two on top."""
  center = BIN_CENTERS[color]
  floor = desk.TOP + BIN_FLOOR[2] * BIN_SCALE
  spots = [
    [
      center[0] - along,
      center[1] + across,
      floor + (layer + 0.5) * BRICK_SIZE[2],
    ]
    for layer in range(2)
    for along in (-0.09, 0.02)
    for across in (-0.084, -0.028, 0.028, 0.084)
  ]
  return np.array(spots[:N_BRICKS])


def _judged(task: SortPile, poses: Float64Array) -> dict[str, int]:
  """The verdict on ``poses`` for bricks laid at rest on the tray."""
  laid = np.zeros((1, N_BRICKS, 7))
  laid[0, :, :3] = [*TRAY_CENTER, desk.TOP + BRICK_SIZE[2]]
  laid[0, :, 3] = 1.0
  still = np.zeros((1, N_BRICKS, 6))
  apart = np.zeros((1, N_BRICKS), bool)
  ok = np.zeros(1, bool)
  verdict = task.judge(Objects(poses[None], still, apart, laid, ok))
  assert verdict.progress[0] == pytest.approx(
    verdict.counts["sorted"][0] / verdict.counts["started"][0]
  )
  return {key: int(value[0]) for key, value in verdict.counts.items()}


def _flat(centers: Float64Array) -> Float64Array:
  """Poses ``(n, 7)`` flat and unturned at ``centers``."""
  poses = np.zeros((len(centers), 7))
  poses[:, :3] = centers
  poses[:, 3] = 1.0
  return poses


def _pose_kind(pose: Float64Array) -> str:
  """How a brick lies, by which of its axes points up."""
  studs = rotation.rotate(pose[3:], np.array([0.0, 0.0, 1.0]))
  if studs[2] > 0.6:
    return "flat"
  if studs[2] < -0.6:
    return "upside_down"
  width = rotation.rotate(pose[3:], np.array([0.0, 1.0, 0.0]))
  if abs(width[2]) > 0.6:
    return "side"
  return "other"


def _rect_of(pose: Float64Array, kind: str) -> Rect:
  """A pose's footprint rectangle, its yaw read from its length axis."""
  along = rotation.rotate(pose[3:], np.array([1.0, 0.0, 0.0]))
  yaw = float(np.arctan2(along[1], along[0]))
  return (pose[:2].copy(), yaw, _footprint_half(kind))


def test_the_tray_is_the_sort_to_random_tray_grown_by_a_quarter() -> None:
  assert TRAY_SIZE == tuple(part * TRAY_EXPANSION for part in random_task.TRAY_SIZE)
  assert TRAY_CENTER == random_task.TRAY_CENTER
  # The bricks are that task's bricks, not resized.
  assert BRICK_SIZE == random_task.BRICK_SIZE


def test_the_bins_are_locked_widened_and_clear_of_each_other() -> None:
  assert BIN_SCALE == pytest.approx(2.0 * 1.20)
  assert BIN_BREADTH_SCALE == pytest.approx(BIN_SCALE * 1.25)
  # Red left, blue right, symmetric about the middle, on the desk.
  assert BIN_CENTERS["red"][1] == pytest.approx(BIN_SPAN)
  assert BIN_CENTERS["blue"][1] == pytest.approx(-BIN_SPAN)
  assert BIN_CENTERS["red"][0] == BIN_CENTERS["blue"][0]
  outer = BIN_SIZE[1] / 2 * BIN_BREADTH_SCALE
  assert BIN_CENTERS["red"][0] + BIN_SIZE[0] / 2 * BIN_SCALE <= random_task.DESK_HI[0]
  assert BIN_SPAN + outer <= random_task.DESK_HI[1]
  # The widened outer faces keep BIN_CLEAR each from the middle: the bins
  # never touch, and neither reaches the grown tray behind them.
  assert BIN_SPAN - outer > 0
  near_face = BIN_CENTERS["red"][0] - BIN_SIZE[0] / 2 * BIN_SCALE
  assert near_face > TRAY_CENTER[0] + TRAY_SIZE[0] / 2
  # Nothing about the bins is a seed-drawn knob any more.
  assert {item.name for item in fields(SortPile)} == {"colors", "pinned"}


def test_a_seed_draws_any_split_of_the_ten_but_pinning_keeps_it() -> None:
  counts = set()
  for seed in range(300):
    branched = cast(SortPile, SortPile().branch(np.random.default_rng(seed)))
    assert len(branched.colors) == N_BRICKS
    assert set(branched.colors) <= {"red", "blue"}
    counts.add(branched.colors.count("red"))
  assert counts == set(range(N_BRICKS + 1))
  pinned = SortPile(colors=("red",) * N_BRICKS, pinned=("colors",))
  assert pinned.branch(np.random.default_rng(0)) is pinned
  with pytest.raises(ValueError, match="colors must be"):
    SortPile(colors=("red",) * (N_BRICKS - 1))


def test_spawns_are_drawn_at_random_not_on_a_grid() -> None:
  origin = np.asarray(TRAY_CENTER, dtype=float)
  floor_half = _floor_half()
  kinds: Counter[str] = Counter()
  ys: list[float] = []
  yaws: list[float] = []
  thirds = [0, 0, 0]
  overlap_episodes = 0
  lopsided = 0
  for seed in range(30):
    poses = _pile(np.random.default_rng(seed))
    assert poses.shape == (N_BRICKS, 7)
    assert np.allclose(np.linalg.norm(poses[:, 3:], axis=-1), 1.0)
    assert (_in_bin(poses[:, :3]) < 0).all()
    for pose in poses:
      corners = _corners(pose[3:]) + pose[:3]
      assert (np.abs(corners[:, :2] - origin) <= floor_half + 0.003).all()
      assert corners[:, 2].min() >= TRAY_FLOOR
      kind = _pose_kind(pose)
      kinds[kind] += 1
      rect = _rect_of(pose, kind if kind != "other" else "flat")
      yaws.append(float(rect[1] % np.pi))
      y = float(pose[1] - origin[1])
      ys.append(float(pose[1]))
      thirds[0 if y < -floor_half[1] / 3 else 2 if y > floor_half[1] / 3 else 1] += 1
    rects = [
      _rect_of(pose, _pose_kind(pose) if _pose_kind(pose) != "other" else "flat")
      for pose in poses
    ]
    # Congregations are drawn, not spaced out: footprints overlap in plan
    # (in different planes) in most episodes.
    overlap_episodes += any(
      _rect_gap(rects[i], rects[j]) < 0
      for i in range(N_BRICKS)
      for j in range(i + 1, N_BRICKS)
    )
    right = int((poses[:, 1] < origin[1]).sum())
    lopsided += right >= 7 or right <= 3
  total = N_BRICKS * 30
  # Every pose represented, in roughly the proportions drawn.
  assert 0.25 <= kinds["side"] / total <= 0.50
  assert 0.08 <= kinds["upside_down"] / total <= 0.30
  # Uniform over the whole floor on average, lopsided in individual episodes.
  assert abs(float(np.mean(ys))) < 0.02
  assert all(count >= 0.15 * total for count in thirds)
  assert lopsided >= 1
  assert overlap_episodes >= 20
  # Yaw is drawn over the whole circle, not clustered on a tray axis.
  yaw_hist, _edges = np.histogram(yaws, bins=8, range=(0, np.pi))
  assert yaw_hist.min() >= 0.05 * len(yaws)
  assert np.array_equal(
    _pile(np.random.default_rng(3)), _pile(np.random.default_rng(3))
  )


def test_spawned_bricks_do_not_start_inside_each_other() -> None:
  env = Env(SortPile(), BLIND)
  names = [env.model.geom(i).name for i in range(env.model.ngeom)]
  bricks = np.array(
    [name.startswith("brick") and name.endswith("_collision") for name in names]
  )
  at = np.array([brick_q(env, i) for i in range(N_BRICKS)])[:, None]
  for seed in range(10):
    poses = _pile(np.random.default_rng(seed))
    env.sim.qpos[0, at + np.arange(7)] = poses
    env.sim.forward([0], stage=mujoco.mjtStage.mjSTAGE_POS)
    for contact in env.sim.get_data(0).contact:
      one, other = contact.geom
      if bricks[one] and bricks[other]:
        assert contact.dist >= -1e-4


def test_a_reset_settles_the_pile_on_the_tray() -> None:
  env = Env(SortPile(), BLIND)
  half = np.asarray(TRAY_SIZE) / 2
  stacked = False
  settled_kinds: Counter[str] = Counter()
  for seed in range(10):
    _observation, info = env.reset([seed])
    counts = {key: int(value[0]) for key, value in info["counts"].items()}
    assert counts == {
      "started": N_BRICKS,
      "sorted": 0,
      "missorted": 0,
      "on_tray": N_BRICKS,
      "lost": 0,
    }
    assert not info["done"][0] and not info["success"][0]
    objects = env.objects()
    assert not objects.failed.any()
    poses = objects.poses[0]
    assert (np.abs(poses[:, :2] - TRAY_CENTER) <= half).all()
    for pose in poses:
      corners = _corners(pose[3:]) + pose[:3]
      assert (np.abs(corners[:, :2] - TRAY_CENTER) <= half + 1e-9).all()
    velocity = objects.velocity[0]
    assert np.linalg.norm(velocity[:, :3], axis=-1).max() < 0.1
    assert np.linalg.norm(velocity[:, 3:], axis=-1).max() < 0.1
    stacked |= bool(poses[:, 2].max() > desk.TOP + BRICK_SIZE[2] * 1.4)
    for pose in poses:
      settled_kinds[_pose_kind(pose)] += 1
  # Some of the ten seeds leave a brick on top of another: a pile, not a lay-flat.
  assert stacked
  # On their sides and upside down, not only flat, once settled.
  assert settled_kinds["side"] >= 10
  assert settled_kinds["upside_down"] >= 5


@pytest.mark.parametrize("color", ("red", "blue"))
@pytest.mark.parametrize("count", range(5, N_BRICKS + 1))
def test_the_judge_counts_five_to_ten_in_one_bin(color: str, count: int) -> None:
  task = SortPile(colors=(color,) * N_BRICKS)
  poses = _flat(
    np.tile(np.array([*TRAY_CENTER, desk.TOP + BRICK_SIZE[2]]), (N_BRICKS, 1))
  )
  poses[:count, :3] = _slots(color)[:count]
  counted = _judged(task, poses)
  assert counted["started"] == N_BRICKS
  assert counted["sorted"] == count
  assert counted["missorted"] == 0
  assert counted["on_tray"] == N_BRICKS - count


def test_the_judge_counts_a_pile_above_the_rim_and_missorts_the_wrong_bin() -> None:
  rival = {"red": "blue", "blue": "red"}
  for color in ("red", "blue"):
    center = BIN_CENTERS[color]
    floor = desk.TOP + BIN_FLOOR[2] * BIN_SCALE
    # Two stacks of five: the top centres rest above BIN_INSIDE's top, where
    # the sort tasks stop counting, and are still in the bin here.
    stacks = np.array(
      [
        [center[0] - along, center[1] + across, floor + (layer + 0.5) * BRICK_SIZE[2]]
        for layer in range(5)
        for along, across in ((-0.09, -0.084), (0.02, 0.084))
      ]
    )
    assert stacks[:, 2].max() > desk.TOP + BIN_INSIDE[3] * BIN_SCALE
    task = SortPile(colors=(color,) * N_BRICKS)
    assert _judged(task, _flat(stacks))["sorted"] == N_BRICKS
    # One brick of this colour in the other bin is missorted, and loses.
    poses = _flat(
      np.tile(np.array([*TRAY_CENTER, desk.TOP + BRICK_SIZE[2]]), (N_BRICKS, 1))
    )
    poses[0, :3] = _slots(rival[color])[0]
    counted = _judged(task, poses)
    assert counted["missorted"] == 1 and counted["sorted"] == 0


@pytest.mark.parametrize("color", ("red", "blue"))
def test_ten_bricks_rest_in_one_bin(color: str) -> None:
  """Ten bricks laid in a bin stay in it through a settle, every centre in."""
  task = SortPile(colors=(color,) * N_BRICKS, pinned=("colors",))
  env = Env(task, BLIND)
  hands = task.draw(np.random.default_rng(0), HANDS)[0]
  env.reset([0], start=Start(hands, _flat(_slots(color))))
  own = 0 if color == "red" else 1
  assert (_in_bin(env.objects().poses[0, :, :3]) == own).all()


def test_the_pathing_registry_knows_the_task() -> None:
  task = make_task("sort_pile", {})
  assert isinstance(task, SortPile)
  from_list = make_task("sort_pile", {"colors": ["red"] * N_BRICKS})
  assert cast(SortPile, from_list).colors == ("red",) * N_BRICKS
  schema = task_schema("sort_pile")
  assert schema["pins"] is True
  assert {row["name"] for row in schema["fields"]} == {"colors"}
