"""The box starts in a rectangle on the desk, clear of the tray and the grippers."""

import mujoco
import numpy as np

from fixtures.scene import BLIND
from specialist_sim import rotation
from specialist_sim.env import Env
from specialist_sim.gripper import HANDS
from specialist_sim.tasks import desk
from specialist_sim.tasks.box_tray import (
  BODY,
  DESK_HALF,
  EDGE,
  GRIP_REACH,
  HANDLE_GAP,
  REST,
  TRAY_CENTER,
  TRAY_GAP,
  TRAY_SIZE,
  WORK_HIGH,
  WORK_LOW,
  YAW,
  BoxTray,
  _extent,
)


def _tip(hand: np.ndarray) -> np.ndarray:
  """Where a fingertip lands: ``GRIP_REACH`` along the hand's finger axis."""
  forward = rotation.rotate(hand[3:7], np.array([1.0, 0.0, 0.0]))
  return hand[:3] + forward * GRIP_REACH


def test_reset_draws_the_box_inside_the_rectangle() -> None:
  task = BoxTray()
  seen_low = np.full(2, np.inf)
  seen_high = np.full(2, -np.inf)
  tray_half = np.asarray(TRAY_SIZE) / 2
  for seed in range(300):
    hands, objects = task.draw(np.random.default_rng(seed), HANDS)
    pose = objects[0]
    assert pose[2] == REST
    yaw = float(rotation.log(pose[3:])[2])
    assert -YAW - 1e-12 <= yaw <= YAW + 1e-12
    assert (pose[:2] >= WORK_LOW - 1e-12).all()
    assert (pose[:2] <= WORK_HIGH + 1e-12).all()
    extent = _extent(np.array(yaw))
    assert (np.abs(pose[:2]) + extent <= DESK_HALF - EDGE + 1e-9).all()
    gap = np.abs(pose[:2] - TRAY_CENTER) - extent - tray_half
    assert float(gap.max()) >= TRAY_GAP - 1e-6
    half = np.array([*extent, BODY[2]])
    for index in range(len(HANDS)):
      tip = _tip(hands[index])
      assert (np.abs(tip - pose[:3]) > half - 1e-9).any()
    seen_low = np.minimum(seen_low, pose[:2])
    seen_high = np.maximum(seen_high, pose[:2])
  span = WORK_HIGH - WORK_LOW
  assert (seen_high - seen_low > 0.85 * span).all()
  assert (seen_low >= WORK_LOW - 1e-12).all()
  assert (seen_high <= WORK_HIGH + 1e-12).all()


def test_handle_slot_clears_one_finger() -> None:
  # The distal finger, measured on the described gripper, is 31 mm thick.
  assert HANDLE_GAP >= 0.031 + 0.012


def test_reset_does_not_start_a_gripper_on_the_box() -> None:
  env = Env(BoxTray(), BLIND, num_envs=4)
  env.reset([3, 8, 15, 21])
  data = mujoco.MjData(env.model)
  for index in range(env.num_envs):
    env.sim.get_data(index, data)
    for geom in data.contact.geom[: data.ncon]:
      names = [env.model.geom(int(gid)).name for gid in geom]
      box = any(name.startswith("box_") for name in names)
      hand = any("gripper" in name for name in names)
      assert not (box and hand)
  laid = env.objects().laid
  assert np.all(laid[:, 0, 2] == REST)
  assert not desk.fallen(laid[:, 0, 2]).any()
