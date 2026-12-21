"""The UR5 puts a gripper where the sort task starts it, and holds it."""

import numpy as np

from specialist_sim.env import Cfg, Env, hold
from specialist_sim.gripper import HANDS
from specialist_sim.tasks import desk
from specialist_sim.tasks.sort import Sort
from specialist_sim.tasks.sort.task import _starts
from specialist_sim.tasks.sort_to_random import SortToRandom
from specialist_sim.tasks.sort_to_random.task import TRAY_CENTER, TRAY_SIZE
from specialist_sim.ur5 import UR5, UR5Left, UR5Pair


def test_the_right_gripper_starts_where_sort_puts_it_and_holds() -> None:
  env = Env(
    Sort(),
    Cfg(embodiment=UR5, driven=("right",), image_hands=(), autoreset=False),
  )
  observation, info = env.reset([0])
  want = _starts(("right",))[1]
  hand = observation.state[0, -1, 0]
  assert np.linalg.norm(hand[:3] - want[:3]) < 0.02
  assert np.dot(hand[3:7], want[3:7]) > 0.0
  assert not info["unstable"][0]
  observation, info = env.step(
    hold(observation.state[:, -1], env.cfg.clock.n_action_steps)
  )
  assert not info["unstable"][0]
  assert info["tracking_error"][0] < 0.02


def _bottom(env: Env, hand: str) -> float:
  geom = env.model.geom(f"{hand}_gripper_pedestal")
  return float(env.sim.geom_xpos[0, geom.id, 2] - env.model.geom_size[geom.id, 1])


def test_the_pair_stands_just_outside_the_tray() -> None:
  right, left = UR5Pair.mount("right"), UR5Pair.mount("left")
  assert right[0][1] < 0.0 < left[0][1]
  assert abs(float(right[0][1] + left[0][1])) < 1e-9
  # Just off the near end of each side of the tray, clear of the basin.
  half = TRAY_SIZE[1] / 2
  near = TRAY_CENTER[0] - TRAY_SIZE[0] / 2
  assert half < abs(float(right[0][1])) < half + 0.12
  assert near - 0.35 < right[0][0] == left[0][0] < near
  assert np.allclose(UR5Left.mount("left")[0], left[0])


def test_the_column_sits_on_the_wide_desk_and_stands_off_the_ordinary_one() -> None:
  wide = Env(
    SortToRandom(),
    Cfg(embodiment=UR5Pair, driven=HANDS, image_hands=(), autoreset=False),
  )
  wide.reset([0])
  ordinary = Env(
    Sort(),
    Cfg(embodiment=UR5Pair, driven=HANDS, image_hands=(), autoreset=False),
  )
  ordinary.reset([0])
  for hand in HANDS:
    assert _bottom(wide, hand) >= desk.TOP
    assert _bottom(ordinary, hand) < 0.02


def test_both_grippers_start_where_sort_puts_them_and_hold() -> None:
  env = Env(
    Sort(),
    Cfg(embodiment=UR5Pair, driven=HANDS, image_hands=(), autoreset=False),
  )
  observation, info = env.reset([0])
  want = _starts(HANDS)
  hands = observation.state[0, -1]
  assert np.linalg.norm(hands[:, :3] - want[:, :3], axis=1).max() < 0.02
  assert np.sum(hands[:, 3:7] * want[:, 3:7], axis=1).min() > 0.0
  assert not info["unstable"][0]
  for hand in HANDS:
    shoulder = env.sim.xpos[0, env.model.body(f"{hand}_gripper_shoulder_link").id]
    forearm = env.sim.xpos[0, env.model.body(f"{hand}_gripper_forearm_link").id]
    assert forearm[2] > shoulder[2]
  observation, info = env.step(
    hold(observation.state[:, -1], env.cfg.clock.n_action_steps)
  )
  assert not info["unstable"][0]
  assert info["tracking_error"][0] < 0.02
