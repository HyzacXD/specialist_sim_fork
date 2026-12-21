"""Path plans: a stage planted on an object, and a sort seed the player can see."""

import copy
from pathlib import Path

import numpy as np
import pytest
from pathing.plan import (
  GRIPPER_CLEARANCE,
  Plan,
  Stage,
  approach,
  blend,
  bow,
  goal_of,
  grasp_yaw,
  jaw_yaw,
  load,
  local_offset,
  min_jerk,
  nearest_yaw,
  plant,
  point_along,
  settle,
  travel_time,
  up_axis,
)
from pathing.play import (
  _DELETE_AFTER,
  Player,
  _auto,
  _episode,
  _moved,
  _pace,
  _quiet,
  _resolved,
  _stop,
  episode_seeds,
  fingertip_reach,
  pack_film,
  run_seeds,
)
from pathing.preview import preview
from pathing.targets import Marker, describe, find, top_half, with_lock_color
from pathing.tasks import make_task, score_line, task_schema

from specialist_sim import rotation
from specialist_sim.env import ROWWISE, Cfg, Env, Start
from specialist_sim.gripper import HANDS, states
from specialist_sim.handheld.xr import FINGER
from specialist_sim.tasks.sort_pile import SortPile
from specialist_sim.tasks.sort_to_random import SortToRandom
from specialist_sim.tasks.sort_to_random.task import BRICK_SIZE


def test_a_yawed_brick_carries_the_offset_along_its_heading() -> None:
  pose = np.concatenate(
    [np.array([0.0, 0.0, 0.2]), rotation.exp(np.array([0.0, 0.0, np.pi / 2]))]
  )
  stage = Stage(name="hover", x=0.1, y=0.0, z=0.05, yaw="match", opening="open")
  goal = plant(pose, stage, reach=0.1)
  assert abs(float(goal[0])) < 1e-6
  assert abs(goal[1] - 0.1) < 1e-6
  assert abs(goal[2] - 0.35) < 1e-6
  down = rotation.rotate(goal[3:7], np.array([1.0, 0.0, 0.0]))
  assert abs(down[2] + 1.0) < 1e-6


def _apart(a: float, b: float) -> float:
  return abs(float(np.arctan2(np.sin(a - b), np.cos(a - b))))


def test_match_takes_the_half_turn_closer_to_the_hand() -> None:
  assert abs(nearest_yaw(0.0, np.pi - 0.1) - (-0.1)) < 1e-9
  pose = np.concatenate([np.zeros(3), rotation.exp(np.array([0.0, 0.0, np.pi]))])
  stage = Stage(name="hover", yaw="match", yaw_offset=10.0, opening="open")
  short = jaw_yaw(plant(pose, stage, reach=0.1, facing=0.0)[3:7])
  assert _apart(short, np.deg2rad(10.0)) < 1e-6
  already = jaw_yaw(plant(pose, stage, reach=0.1, facing=np.pi)[3:7])
  assert _apart(already, np.pi + np.deg2rad(10.0)) < 1e-6
  fixed = Stage(name="hover", yaw="fixed", yaw_offset=0.0, opening="open")
  assert abs(jaw_yaw(plant(pose, fixed, reach=0.1, facing=np.pi)[3:7])) < 1e-6


def test_a_dragged_point_comes_back_as_the_stage_offset() -> None:
  pose = np.concatenate(
    [np.array([0.1, -0.2, 0.3]), rotation.exp(np.array([0.0, 0.0, np.pi / 2]))]
  )
  stage = Stage(name="hover", x=0.04, y=-0.02, z=0.05, yaw="match", opening="open")
  goal = plant(pose, stage, reach=0.11)
  offset = local_offset(pose, goal[:3], reach=0.11)
  assert abs(offset[0] - stage.x) < 1e-6
  assert abs(offset[1] - stage.y) < 1e-6
  assert abs(offset[2] - stage.z) < 1e-6


def test_ease_rests_at_both_ends_and_lags_a_constant_speed() -> None:
  raw = load(Path("pathing/plans/sort.json")).to_dict()
  del raw["motion"]
  assert Plan.from_dict(raw).motion == "linear"
  raw["motion"] = "ease"
  assert Plan.from_dict(raw).motion == "ease"
  raw["motion"] = "sprint"
  with pytest.raises(ValueError):
    Plan.from_dict(raw)
  start = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
  goal = start.copy()
  goal[0] = 0.4
  assert min_jerk(0.0) == 0.0
  assert abs(min_jerk(0.5) - 0.5) < 1e-12
  assert abs(min_jerk(1.0) - 1.0) < 1e-12
  duration = travel_time(start, goal, speed=0.2, turn=1.0, grip_rate=1.0)
  linear = approach(start, goal, speed=0.2, turn=1.0, grip_rate=1.0, dt=0.05)
  eased = blend(start, goal, min_jerk(0.05 / duration))
  assert 0.0 < eased[0] < linear[0]
  landed = blend(start, goal, min_jerk(1.0))
  assert abs(landed[0] - 0.4) < 1e-9


def test_absolute_xyz_and_home_are_their_own_poses() -> None:
  home = np.array([0.2, -0.1, 0.9, 1.0, 0.0, 0.0, 0.0, 0.3])
  absolute = Stage(
    name="there", frame="absolute", x=0.4, y=0.1, z=0.2, yaw="fixed", opening="open"
  )
  goal = goal_of(absolute, None, 0.05, None, home)
  assert np.allclose(goal[:3], [0.4, 0.1, 0.25])
  back = Stage(name="back", frame="home", opening="shut")
  returned = goal_of(back, None, 0.05, None, home)
  assert np.allclose(returned[:7], home[:7])
  assert returned[7] != home[7]
  plan = Plan.from_dict(
    {
      "task": "sort",
      "fields": {},
      "runs": [
        {
          "name": "back",
          "hand": "right",
          "stages": [{"name": "back", "frame": "home", "opening": "open"}],
        }
      ],
    }
  )
  assert plan.runs[0].stages[0].frame == "home"


def test_a_wait_keeps_once_its_limit_is_reached_unless_deleted() -> None:
  assert _resolved(None, 0.9, 1.0) is None
  assert _resolved(None, 1.0, 1.0) == "keep"
  assert _resolved("delete", 0.2, 1.0) == "delete"
  assert _resolved("keep", 0.0, 1.0) == "keep"
  assert _resolved(None, 30.0, None) is None


def test_a_failure_deletes_itself_after_one_second_unless_kept() -> None:
  assert _DELETE_AFTER == 1.0
  assert _auto("success") is None
  assert _auto("idle") == (_DELETE_AFTER, "delete")
  assert _auto("failed") == (_DELETE_AFTER, "delete")
  assert _resolved(None, 0.9, _DELETE_AFTER, "delete") is None
  assert _resolved(None, _DELETE_AFTER, _DELETE_AFTER, "delete") == "delete"
  assert _resolved("keep", 0.2, _DELETE_AFTER, "delete") == "keep"
  assert _resolved("delete", 0.0, _DELETE_AFTER, "delete") == "delete"


def test_a_success_stops_when_nothing_is_commanded() -> None:
  assert _quiet(True) is False
  assert _quiet(False) is True
  assert _stop(True, False, False, False, 0.05, 45.0, 0.0, False) is None
  assert _stop(True, False, False, False, 12.0, 45.0, 0.0, False) is None
  assert _stop(True, False, False, False, 0.05, 45.0, 0.0, True) == "success"
  assert _stop(True, False, False, False, 3.0, 45.0, 10.0, True) is None
  assert _stop(True, False, False, False, 10.0, 45.0, 10.0, True) == "success"
  assert _stop(True, False, False, False, 12.0, 45.0, 10.0, False) is None
  assert _stop(True, False, False, True, 3.0, 45.0, 10.0, False) is None
  assert _stop(False, True, False, False, 1.0, 45.0, 10.0, False) == "failed"
  assert _stop(False, False, False, True, 1.0, 45.0, 10.0, False) == "stuck"
  assert _stop(False, False, True, False, 1.0, 45.0, 10.0, False) == "unstable"
  assert _stop(False, False, False, False, 45.0, 45.0, 60.0, False) is None
  assert _stop(False, False, False, False, 45.0, 45.0, 60.0, True) is None
  assert _stop(False, False, False, False, 10.0, 45.0, 60.0, True, True) == "idle"
  assert _stop(True, False, False, False, 12.0, 45.0, 0.0, True, True) == "success"


def test_a_resting_hand_is_still_and_a_shift_is_movement() -> None:
  rest = np.zeros((2, 8))
  rest[:, 3] = 1.0
  assert _moved(rest, rest) is False
  tiny = rest.copy()
  tiny[0, 0] = 0.0005
  assert _moved(tiny, rest) is False
  nudged = rest.copy()
  nudged[0, 0] = 0.003
  assert _moved(nudged, rest) is True
  turned = rest.copy()
  turned[0, 3] = np.cos(0.1)
  turned[0, 6] = np.sin(0.1)
  assert _moved(turned, rest) is True
  closing = rest.copy()
  closing[1, 7] = 0.2
  assert _moved(closing, rest) is True


def test_speed_changes_the_wall_clock_and_not_the_row() -> None:
  assert _pace(0.01, 1.0) == 0.01
  assert _pace(0.01, 4.0) == 0.0025
  assert _pace(0.01, 0.0) == 0.0


def test_episodes_draw_random_seeds_instead_of_counting() -> None:
  pool = iter([4, 4, 9, 2])
  assert episode_seeds(None, 3, lambda: next(pool)) == [4, 9, 2]
  rest = iter([1, 8, 3])
  assert episode_seeds(1, 3, lambda: next(rest)) == [1, 8, 3]


def test_the_timeline_schedule_ends_after_the_stages() -> None:
  plan = load(Path("pathing/plans/sort_to_random.json"))
  env = Env(
    make_task(plan.task, plan.fields),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  reach = fingertip_reach(env, plan.hand)
  env.reset([0])
  rows = preview(env, plan, reach)["schedule"]
  assert [row["run"] for row in rows] == list(range(len(plan.runs)))
  for run, row in zip(plan.runs, rows, strict=True):
    if run.start is not None:
      assert row["start"] == run.start
    assert row["end"] > row["start"]


def test_one_hand_cannot_start_two_runs_at_the_same_time() -> None:
  raw = load(Path("pathing/plans/sort.json")).to_dict()
  raw["runs"][0]["start"] = 0
  raw["runs"][1]["start"] = 0
  with pytest.raises(ValueError):
    Plan.from_dict(raw)
  raw["runs"][1]["hand"] = "left"
  plan = Plan.from_dict(raw)
  assert plan.runs[0].start == 0
  assert plan.runs[1].hand == "left"
  assert plan.runs[1].start == 0


def test_both_hands_start_together_and_a_later_run_waits_for_its_time() -> None:
  raw = load(Path("pathing/plans/sort.json")).to_dict()
  red = copy.deepcopy(raw["runs"][0])
  red["hand"] = "right"
  red["start"] = 0
  red["stages"] = red["stages"][:4]
  blue = copy.deepcopy(red)
  blue["name"] = "blue"
  blue["hand"] = "left"
  blue["start"] = 0
  for stage in blue["stages"]:
    stage["color"] = "blue"
    stage["name"] = stage["name"].replace("red", "blue")
  later = copy.deepcopy(red)
  later["name"] = "red bin"
  later["start"] = 5
  later["stages"] = copy.deepcopy(raw["runs"][0]["stages"][4:6])
  raw["runs"] = [red, blue, later]
  plan = Plan.from_dict(raw)
  env = Env(
    make_task(plan.task, plan.fields),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  reach = fingertip_reach(env, "right")
  env.reset([0])
  hands = np.array(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
  player = Player(plan, reach, hands)
  before = player.sent.copy()
  player.command(env, 0.05)
  left, right = HANDS.index("left"), HANDS.index("right")
  assert np.linalg.norm(player.sent[left, :3] - before[left, :3]) > 1e-4
  assert np.linalg.norm(player.sent[right, :3] - before[right, :3]) > 1e-4
  assert "above the red brick" in player.stage_name
  assert "above the blue brick" in player.stage_name
  assert "bin" not in player.stage_name
  for _ in range(20):
    player.command(env, 0.05)
  assert player.clock < 5
  assert "bin" not in player.stage_name


def test_approach_reaches_the_goal_and_does_not_pass_it() -> None:
  current = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
  goal = current.copy()
  goal[0] = 1.0
  step = approach(current, goal, speed=0.4, turn=1.0, grip_rate=1.0, dt=0.1)
  assert abs(step[0] - 0.04) < 1e-9
  landed = approach(current, goal, speed=10.0, turn=1.0, grip_rate=1.0, dt=1.0)
  assert abs(landed[0] - 1.0) < 1e-9


def test_a_named_spread_is_shared_and_stays_inside_its_range() -> None:
  raw = {
    "task": "sort",
    "vary": {"slip": 0.02, "twist": 8},
    "runs": [
      {
        "name": "miss",
        "hand": "right",
        "stages": [
          {
            "name": "down",
            "target": "brick",
            "x": "(^slip)",
            "y": "0.01(^0.02)",
            "z": 0.02,
            "yaw_offset": "(^twist)",
            "opening": "open",
          },
          {
            "name": "close",
            "color": "same",
            "target": "brick",
            "select": "same",
            "x": "(^slip)",
            "y": 0,
            "z": 0.02,
            "opening": "shut",
          },
        ],
      }
    ],
  }
  plan = Plan.from_dict(raw)
  down = plan.runs[0].stages[0]
  close = plan.runs[0].stages[1]
  assert down.x_name == "slip" and down.y == 0.01 and down.y_half == 0.02
  assert close.x_name == "slip" and close.y_half == 0.0
  first = settle(down, plan, 3, 0, 0)
  again = settle(down, plan, 3, 0, 0)
  other = settle(close, plan, 3, 0, 1)
  assert first.x == again.x == other.x
  assert abs(first.x) <= 0.02
  assert abs(first.y - 0.01) <= 0.02
  assert abs(first.yaw_offset) <= 8
  written = plan.to_dict()["runs"][0]["stages"][0]
  assert written["x"] == "(^slip)"
  assert written["y"] == "0.01(^0.02)"
  with pytest.raises(ValueError, match="vary has no"):
    Plan.from_dict(
      {
        "task": "sort",
        "runs": [
          {
            "name": "miss",
            "stages": [
              {"name": "down", "target": "brick", "x": "(^slip)", "opening": "open"}
            ],
          }
        ],
      }
    )


def test_a_detour_is_one_curve_rather_than_a_stop_on_the_corner() -> None:
  points = [
    np.array([0.0, 0.0, 0.0]),
    np.array([0.0, 0.3, 0.0]),
    np.array([0.4, 0.3, 0.0]),
  ]
  assert np.allclose(point_along(points, 0.0), points[0])
  assert np.allclose(point_along(points, 0.3), points[1])
  assert np.allclose(point_along(points, 0.5), [0.2, 0.3, 0.0])
  assert np.allclose(point_along(points, 5.0), points[2])


def test_a_path_bows_around_the_other_gripper() -> None:
  obstacle = np.array([0.0, 0.0, 0.8])
  start = np.array([-0.4, 0.0, 0.8])
  goal = np.array([0.4, 0.0, 0.8])
  points = bow(start, goal, obstacle, GRIPPER_CLEARANCE)
  assert len(points) >= 1
  legs = [start, *points, goal]
  for here, there in zip(legs, legs[1:], strict=False):
    for item in np.linspace(0.0, 1.0, 9):
      sample = here + (there - here) * float(item)
      assert float(np.linalg.norm(sample - obstacle)) >= GRIPPER_CLEARANCE - 1e-3
  assert bow(start, np.array([0.0, 0.4, 0.8]), obstacle, GRIPPER_CLEARANCE) == []


def test_the_right_hand_crosses_without_driving_through_the_left() -> None:
  plan = Plan.from_dict(
    {
      "task": "sort",
      "motion": "linear",
      "speed": 0.5,
      "hold": 0.05,
      "runs": [
        {
          "name": "cross",
          "hand": "right",
          "start": 0.0,
          "stages": [
            {
              "name": "across",
              "frame": "absolute",
              "x": 0.4,
              "y": 0.0,
              "z": 0.82,
              "yaw": "fixed",
              "opening": "open",
            }
          ],
        }
      ],
    }
  )
  env = Env(
    make_task(plan.task, plan.fields),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  env.reset([0])
  hands = np.array(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
  hands[HANDS.index("left"), :3] = (0.0, 0.0, 0.9)
  hands[HANDS.index("right"), :3] = (-0.4, 0.0, 0.9)
  laid = env.objects().laid[0].copy()
  env.reset([0], start=Start(hands, laid))
  posed = np.array(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
  player = Player(plan, 0.08, posed)
  closest = 1.0
  commanded = posed
  for _ in range(500):
    commanded = player.command(env, ROWWISE.row_dt)
    env.step(commanded[None, None])
    left = np.asarray(
      states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0, 0, :3]
    )
    closest = min(closest, float(np.linalg.norm(commanded[1, :3] - left)))
  assert closest >= GRIPPER_CLEARANCE - 1e-3
  assert float(np.linalg.norm(commanded[1, :3] - np.array([0.4, 0.0, 0.9]))) < 0.03


def test_both_hands_can_aim_at_the_same_tray() -> None:
  plan = Plan.from_dict(
    {
      "task": "sort",
      "runs": [
        {
          "name": "right",
          "hand": "right",
          "start": 0.0,
          "stages": [
            {
              "name": "to starting",
              "kind": "anchor",
              "target": "tray",
              "select": "nearest",
              "z": 0.22,
              "opening": "open",
            }
          ],
        },
        {
          "name": "left",
          "hand": "left",
          "start": 0.0,
          "stages": [
            {
              "name": "back to starting",
              "kind": "anchor",
              "target": "tray",
              "select": "nearest",
              "z": 0.22,
              "opening": "open",
            }
          ],
        },
      ],
    }
  )
  env = Env(
    make_task(plan.task, plan.fields),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  env.reset([0])
  hands = np.array(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
  player = Player(plan, 0.08, hands)
  player.command(env, ROWWISE.row_dt)
  assert player.stuck is False
  for hand in HANDS:
    lock = player.by_hand[hand].lock
    assert lock is not None
    assert "tray" in env.model.body(lock.index).name


def test_sort_plan_locks_the_red_brick_and_the_hand_starts_toward_it() -> None:
  plan = load(Path("pathing/plans/sort.json"))
  env = Env(
    make_task(plan.task, plan.fields),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  reach = fingertip_reach(env, plan.hand)
  assert reach > 0.02
  env.reset([0])
  marker = find(env, plan.runs[0].stages[0], np.zeros(2), set(), None)
  assert marker is not None
  assert "brick" in env.model.body(marker.index).name
  hands = np.array(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
  player = Player(plan, reach, hands)
  start = hands[HANDS.index(plan.hand), :3].copy()
  for _ in range(25):
    hands = player.command(env, ROWWISE.row_dt)
    env.step(hands[None, None])
  moved = hands[HANDS.index(plan.hand), :3]
  assert float(np.linalg.norm(moved - start)) > 1e-3
  assert player.stage_name == plan.runs[0].stages[0].name
  assert "brick" in player.caption(env)


def test_preview_marks_where_the_first_stage_plants_the_fingers() -> None:
  plan = load(Path("pathing/plans/sort.json"))
  env = Env(
    make_task(plan.task, plan.fields),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  reach = fingertip_reach(env, plan.hand)
  env.reset([0])
  shot = preview(env, plan, reach)
  first = shot["markers"][0]
  assert first["missing"] is False
  assert len(shot["geoms"]) > 0
  pose = np.concatenate(
    [
      np.array(first["target"], np.float64),
      rotation.exp(np.array([0.0, 0.0, first["targetYaw"]])),
    ]
  )
  goal = plant(pose, plan.runs[0].stages[0], reach)
  assert np.allclose(goal[:3], first["world"], atol=5e-4)
  offset = local_offset(pose, np.array(first["world"], np.float64), reach)
  stage = plan.runs[0].stages[0]
  assert np.allclose(offset, [stage.x, stage.y, stage.z], atol=5e-4)
  assert "brick" in first["lock"]
  assert shot["score"].startswith("0 of 2 sorted")


def test_sort_to_random_scores_two_bricks_not_one_episode() -> None:
  env = Env(
    make_task("sort_to_random", {}),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  _observation, info = env.reset([0])
  counts = {key: int(value[0]) for key, value in info["counts"].items()}
  assert counts["started"] == 2
  assert counts["sorted"] == 0
  assert score_line(counts, float(info["progress"][0])).startswith("0 of 2 sorted")
  schema = task_schema("sort_to_random")
  assert schema["pins"] is True
  assert {row["name"] for row in schema["fields"]} >= {
    "red_scale",
    "blue_scale",
    "swapped",
    "bricks_swapped",
  }


def test_a_later_run_follows_the_bin_marked_on_that_hand() -> None:
  plan = load(Path("pathing/plans/sort_to_random.json"))
  env = Env(
    make_task(plan.task, plan.fields),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  reach = {hand: fingertip_reach(env, hand) for hand in HANDS}
  env.reset([0])
  shown: dict[str, str] = {}
  for marker in preview(env, plan, reach["right"])["markers"]:
    lock = str(marker.get("lock") or "")
    name = plan.runs[marker["run"]].name
    if "_bin" in lock and name not in shown:
      shown[name] = lock
  assert shown["right to bin"] != shown["left to bin"]
  hands = np.array(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
  player = Player(plan, reach, hands)
  aimed: dict[str, str] = {}
  began = False
  anchor_at: tuple[float, np.ndarray] | None = None
  moved = 0.0
  right = HANDS.index("right")
  for _ in range(1600):
    hands = player.command(env, ROWWISE.row_dt)
    env.step(hands[None, None])
    track = player.by_hand["right"]
    if (
      track is not None and plan.runs[track.run_i].name == "right to bin" and not began
    ):
      began = True
      assert track.done is False
      assert track.lock is not None
    for hand in HANDS:
      live = player.by_hand[hand]
      if live is None or live.lock is None or live.done or not live.armed:
        continue
      run = plan.runs[live.run_i]
      stage = run.stages[live.stage_i]
      if stage.kind != "anchor" or run.name in aimed:
        continue
      aimed[run.name] = describe(env, live.lock)
      if run.hand == "right" and anchor_at is None:
        anchor_at = (player.clock, hands[right, :2].copy())
    if anchor_at is not None and player.clock >= anchor_at[0] + 1.0 and moved == 0.0:
      moved = float(np.linalg.norm(hands[right, :2] - anchor_at[1]))
    if len(aimed) == len(shown) and moved > 0.0:
      break
  assert aimed == shown
  assert moved > 0.02


def test_a_pinned_bin_scale_is_not_redrawn() -> None:
  task = SortToRandom(red_scale=3.0, pinned=("red_scale",))
  branched = task.branch(np.random.default_rng(1))
  assert branched.red_scale == 3.0
  assert branched.blue_scale > 2.05


def test_a_lift_while_holding_moves_on_instead_of_climbing() -> None:
  raw = load(Path("pathing/plans/sort.json")).to_dict()
  raw["runs"] = raw["runs"][:1]
  for stage in raw["runs"][0]["stages"]:
    if stage["name"] == "lift":
      stage["freeze"] = False
  plan = Plan.from_dict(raw)
  env = Env(
    make_task(plan.task, plan.fields),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  reach = fingertip_reach(env, plan.hand)
  env.reset([0])
  hands = np.array(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
  player = Player(plan, reach, hands)
  index = HANDS.index(plan.hand)
  seen: list[str] = []
  peak = float(hands[index, 2])
  for _ in range(1600):
    if player.finished or player.stuck:
      break
    hands = player.command(env, ROWWISE.row_dt)
    env.step(hands[None, None])
    peak = max(peak, float(hands[index, 2]))
    seen.append(player.stage_name)
  assert "above red_bin" in seen
  assert peak < 1.6


def test_same_color_aims_at_the_bin_of_the_locked_brick() -> None:
  raw = load(Path("pathing/plans/sort.json")).to_dict()
  raw["runs"][0]["stages"][0]["color"] = "same"
  Plan.from_dict(raw)
  raw["runs"][0]["stages"][0]["color"] = "green"
  with pytest.raises(ValueError):
    Plan.from_dict(raw)
  plan = load(Path("pathing/plans/sort.json"))
  env = Env(
    make_task(plan.task, plan.fields),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  env.reset([0])
  brick = find(
    env,
    Stage(name="blue", color="blue", target="brick"),
    np.zeros(2),
    set(),
    None,
  )
  assert brick is not None
  sought = with_lock_color(
    env,
    Stage(name="bin", kind="anchor", color="same", target="bin", select="nearest"),
    brick,
  )
  marker = find(env, sought, np.zeros(2), set(), None)
  assert marker is not None
  assert "blue_bin" in env.model.body(marker.index).name


def test_a_grasp_names_the_brick_the_pads_are_touching() -> None:
  plan = load(Path("pathing/plans/sort.json"))
  env = Env(
    make_task(plan.task, plan.fields),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  reach = fingertip_reach(env, plan.hand)
  env.reset([0])
  hands = np.array(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
  player = Player(plan, reach, hands)
  seen = ""
  for _ in range(800):
    if player.finished or player.stuck:
      break
    hands = player.command(env, ROWWISE.row_dt)
    env.step(hands[None, None])
    seen = player.caption(env)
    if "picked up" in seen and "brick" in seen:
      break
  assert "picked up" in seen and "brick" in seen


def test_a_short_playback_names_the_brick_and_keeps_the_score() -> None:
  raw = load(Path("pathing/plans/sort.json")).to_dict()
  raw["seconds"] = 0.15
  raw["runs"] = raw["runs"][:1]
  raw["runs"][0]["stages"] = raw["runs"][0]["stages"][:1]
  plan = Plan.from_dict(raw)
  env = Env(
    make_task(plan.task, plan.fields),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  reach = fingertip_reach(env, plan.hand)
  film: list[dict] = []
  outcome = _episode(
    env,
    plan,
    reach,
    Path("pathing/plans/sort.json"),
    Path("recordings/pathing"),
    0,
    None,
    False,
    film,
  )
  assert outcome.score.startswith("0 of 2 sorted")
  packed = pack_film(film)
  assert len(packed["times"]) >= 2
  assert packed["geoms"] > 0
  assert any("brick" in caption for caption in packed["captions"])


def test_sort_waits_for_the_lift_to_finish_and_a_whiff_stays_pickup(tmp_path: Path) -> None:
  def switch(plan: str) -> tuple[float, dict[str, float]]:
    film: list[dict] = []
    outcome = run_seeds(Path(f"pathing/plans/{plan}.json"), tmp_path, 0, 1, film=film)[0]
    assert outcome.success
    touched: dict[str, float] = {}
    for sample in film:
      for hand in ("left", "right"):
        if f"{hand} picked up" in sample["caption"]:
          touched.setdefault(hand, sample["t"])
    return next(sample["t"] for sample in film if sample.get("expert")), touched

  lifted, touched = switch("sort_to_random")
  # The lift to 0.22 m and its hold come between the grasp and sort.
  assert lifted > max(touched.values()) + 1.0
  whiffed, touched = switch("sort_to_random_whiff_left")
  assert touched["left"] > touched["right"] + 1.0
  assert whiffed > touched["left"] + 1.0


def _posed(kind: np.ndarray, yaw_deg: float) -> np.ndarray:
  """A brick pose at ``yaw_deg`` rolled by ``kind``, over the origin."""
  quat = rotation.multiply(
    rotation.exp(np.array([0.0, 0.0, np.deg2rad(yaw_deg)])), kind
  )
  return np.concatenate([np.array([0.0, 0.0, 0.7]), quat])


def test_grasp_yaw_follows_which_face_is_up() -> None:
  flat = rotation.exp(np.zeros(3))
  upside_down = rotation.exp(np.array([np.pi, 0.0, 0.0]))
  side = rotation.exp(np.array([np.pi / 2, 0.0, 0.0]))
  standing = rotation.exp(np.array([0.0, np.pi / 2, 0.0]))
  # Rolled about its length or flipped, a brick's length stays horizontal:
  # the grasp aligns to its heading and closes across the axis the roll
  # left across (width lying flat, height on its side).
  for kind, axis in ((flat, 2), (upside_down, 2), (side, 1)):
    pose = _posed(kind, 30.0)
    assert up_axis(pose[3:7]) == axis
    assert _apart(grasp_yaw(pose[3:7]), np.deg2rad(30.0)) < 1e-6
    goal = plant(pose, Stage(name="down", yaw="match", z=0.03), reach=0.08)
    assert _apart(jaw_yaw(goal[3:7]), np.deg2rad(30.0)) < 1e-6
  # Standing on its end the length is vertical and its heading is noise:
  # the grasp reference falls back to the width axis, a quarter turn on.
  pose = _posed(standing, 30.0)
  assert up_axis(pose[3:7]) == 0
  assert _apart(grasp_yaw(pose[3:7]), np.deg2rad(120.0)) < 1e-6


def test_seat_and_top_read_which_face_is_up() -> None:
  env = Env(
    SortPile(),
    Cfg(clock=ROWWISE, finger=FINGER, image_hands=(), autoreset=False),
  )
  env.reset([1])
  poses = env.objects().poses[0]
  bodies = [int(body) for body in env._object_bodies]
  seen = set()
  for slot, body in enumerate(bodies):
    pose = np.asarray(poses[slot], np.float64)
    axis = up_axis(pose[3:7])
    expected = BRICK_SIZE[2] / 2 if axis == 2 else BRICK_SIZE[1] / 2
    marker = Marker("body", body, pose)
    assert top_half(env, marker, pose) == pytest.approx(expected, abs=0.003)
    seen.add(axis)
  assert seen == {1, 2}
  top = find(
    env,
    Stage(name="top", target="brick", select="top"),
    np.zeros(2),
    set(),
    None,
  )
  assert top is not None
  assert float(top.pose[2]) == pytest.approx(float(poses[:, 2].max()))


def test_a_seat_round_trips_and_a_bad_one_is_refused() -> None:
  raw = copy.deepcopy(load(Path("pathing/plans/sort_pile.json")).to_dict())
  assert Plan.from_dict(raw).to_dict() == raw
  raw["runs"][0]["stages"][1]["seat"] = "high"
  with pytest.raises(ValueError, match="seat"):
    Plan.from_dict(raw)


def test_sort_pile_plan_repeats_pickup_sort_return() -> None:
  plan = load(Path("pathing/plans/sort_pile.json"))
  assert plan.task == "sort_pile"
  run = plan.runs[0]
  assert run.hand == "right" and run.repeat
  assert run.stages[0].select == "top"
  assert [stage.seat for stage in run.stages if stage.seat is not None] == [0.012, 0.012]
  tags = [(stage.name, stage.expert) for stage in run.stages if stage.expert]
  # The return to the tray is pickup, so each cycle starts in pickup again.
  assert tags == [
    ("above the top brick", "pickup"),
    ("lift", "sort"),
    ("back off the bin", "pickup"),
  ]
  assert {item.name for item in run.stages[0].clear_of} == {"red_bin", "blue_bin"}


def test_sort_pile_sorts_all_ten_by_destination_label(tmp_path: Path) -> None:
  film: list[dict] = []
  outcome = run_seeds(Path("pathing/plans/sort_pile.json"), tmp_path, 1, 1, film=film)[0]
  assert outcome.success
  assert outcome.counts["sorted"] == 10
  labels = [sample["expert"] for sample in film if sample.get("expert") is not None]
  runs = [value for index, value in enumerate(labels) if index == 0 or value != labels[index - 1]]
  # Pickup, then each sort under its destination bin, pickup between cycles.
  assert runs[0] == 0 and runs[-1] == 0
  assert {1, 2} <= set(runs)
  assert all(value == 0 for value in runs[::2])
