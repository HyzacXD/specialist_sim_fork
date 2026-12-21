"""The editor's code generator and server: specs in, working tasks out."""

import copy
import importlib
import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import codegen
import numpy as np
import pytest
import server

from specialist_sim import env as envs
from specialist_sim.env import Cfg, Env, Start
from specialist_sim.tasks import desk

EDITOR = Path(__file__).resolve().parents[1]
ROOT = EDITOR.parent
TASKS = ROOT / "src" / "specialist_sim" / "tasks"
EXAMPLE = json.loads((EDITOR / "examples" / "pick_place.json").read_text())
BLIND = Cfg(image_hands=())


def _two() -> dict[str, Any]:
  """Two objects, two fixtures, a box and a cylinder each, two goals."""
  spec = copy.deepcopy(EXAMPLE)
  spec.update(module="editor_test_two", class_name="EditorTestTwo")
  spec["fixtures"] = [
    {
      "name": "pad",
      "shape": "box",
      "pos": [0.05, 0.10, 0.0002],
      "yaw": 0.5,
      "size": [0.03, 0.02, 0.0002],
      "rgba": [0.1, 0.4, 0.8, 1.0],
      "collide": False,
    },
    {
      "name": "ring",
      "shape": "cylinder",
      "pos": [-0.05, -0.10, 0.001],
      "yaw": 0.0,
      "size": [0.03, 0.001, 0.0],
      "rgba": [0.9, 0.8, 0.1, 1.0],
      "collide": True,
    },
  ]
  spec["objects"] = [
    {
      "name": "cube",
      "shape": "box",
      "size": [0.015, 0.015, 0.015],
      "rgba": [0.75, 0.12, 0.1, 1.0],
      "mass": 0.012,
      "friction": None,
      "spawn": {"center": [0.0, 0.0], "extent": [0.3, 0.3], "yaw": True, "clear": 0.01},
    },
    {
      "name": "puck",
      "shape": "cylinder",
      "size": [0.02, 0.01, 0.0],
      "rgba": [0.2, 0.7, 0.2, 1.0],
      "mass": 0.02,
      "friction": [0.3, 0.005, 0.0001],
      "spawn": {
        "center": [0.0, 0.0],
        "extent": [0.3, 0.3],
        "yaw": False,
        "clear": 0.02,
      },
    },
  ]
  spec["goals"] = [
    {"object": "cube", "target": "pad", "margin": 0.01, "released": True},
    {"object": "puck", "target": "ring", "margin": 0.0, "released": False},
  ]
  spec["fail"] = {"fallen": True, "touch": {"cube": ["ring"]}}
  return spec


@pytest.fixture
def written() -> Iterator[list[Path]]:
  """Generated modules a test wrote into the tasks package, removed after."""
  paths: list[Path] = []
  yield paths
  for path in paths:
    path.unlink(missing_ok=True)
    sys.modules.pop(f"specialist_sim.tasks.{path.stem}", None)


def _load(spec: dict[str, Any], written: list[Path]) -> Any:
  path = codegen.write(spec, ROOT)
  written.append(path)
  importlib.invalidate_caches()
  module = importlib.import_module(f"specialist_sim.tasks.{spec['module']}")
  return getattr(module, spec["class_name"])


def test_validate_accepts_the_example_and_the_two_object_spec() -> None:
  assert codegen.validate(EXAMPLE) == []
  assert codegen.validate(_two()) == []


@pytest.mark.parametrize(
  ("edit", "needle"),
  [
    (lambda s: s.update(module="Bad Name"), "module"),
    (lambda s: s.update(class_name="lower"), "class_name"),
    (lambda s: s["objects"][0].update(name="tape"), "already"),
    (lambda s: s["objects"][0].update(shape="cone"), "shape"),
    (lambda s: s["objects"][0].update(size=[0.01, 0.01]), "size"),
    (lambda s: s["objects"][0].update(size=[0.01, 0.0, 0.01]), "positive"),
    (lambda s: s["objects"][0].update(mass=0.0), "mass"),
    (lambda s: s["objects"][0].update(rgba=[0.1, 0.2, 1.5, 1.0]), "rgba"),
    (lambda s: s["objects"][0]["spawn"].update(extent=[0.7, 0.2]), "desk top"),
    (lambda s: s["goals"][0].update(object="ghost"), "ghost"),
    (lambda s: s["goals"][0].update(target="ghost"), "ghost"),
    (lambda s: s["fail"].update(touch={"ghost": ["tape"]}), "ghost"),
    (lambda s: s["fixtures"][0].update(pos=[0.0, 0.0]), "pos"),
    (lambda s: s["fixtures"][0].update(name="1x"), "name"),
  ],
)
def test_validate_rejects_a_bad_spec(edit: Any, needle: str) -> None:
  spec = copy.deepcopy(EXAMPLE)
  edit(spec)
  errors = codegen.validate(spec)
  assert errors and any(needle in e for e in errors), errors
  with pytest.raises(ValueError):
    codegen.generate(spec)


def test_generated_code_passes_ruff(tmp_path: Path) -> None:
  ruff = Path(sys.executable).parent / "ruff"
  for spec in (EXAMPLE, _two()):
    path = tmp_path / f"{spec['module']}.py"
    path.write_text(codegen.generate(spec))
    for args in (("check",), ("format", "--check")):
      done = subprocess.run(
        [str(ruff), *args, "--config", str(ROOT / "pyproject.toml"), str(path)],
        capture_output=True,
        text=True,
        check=False,
      )
      assert done.returncode == 0, done.stdout + done.stderr


def test_the_cube_starts_off_the_tape_with_no_progress(written: list[Path]) -> None:
  task = _load(EXAMPLE, written)
  env = Env(task(), BLIND, 2)
  for seed in range(8):
    env.reset([seed, seed + 100])
    cube = env.objects().poses[:, 0, :3]
    assert not (np.abs(cube[:, :2]) <= 0.013 + 0.01).all(axis=1).any()
    _, info = env.step()
    assert (info["progress"] == 0.0).all() and not info["done"].any()


def test_a_cube_laid_on_the_tape_settles_to_full_progress(written: list[Path]) -> None:
  task = _load(EXAMPLE, written)
  env = Env(task(), replace_autoreset(BLIND), 1)
  observation, _ = env.reset([0])
  rest = desk.TOP + 0.015 + desk.GAP
  on_tape = np.array([[0.0, 0.0, rest, 1.0, 0.0, 0.0, 0.0]])
  env.reset([0], start=Start(observation.state[0, -1], on_tape))
  info: dict[str, Any] = {}
  for _ in range(40):
    _, info = env.step()
  assert info["progress"][0] == 1.0 and info["success"][0]


def replace_autoreset(cfg: Cfg) -> Cfg:
  return replace(cfg, autoreset=False)


def test_two_objects_two_fixtures_run_and_a_fallen_cube_loses(
  written: list[Path],
) -> None:
  spec = _two()
  task = _load(spec, written)
  assert task.fails == {"cube": ("ring",)}
  assert task.latched == ("picked_cube", "picked_puck")
  env = Env(task(), replace_autoreset(BLIND), 2)
  for seed in range(5):
    env.reset([seed, seed])
    poses = env.objects().poses
    assert poses.shape == (2, 2, 7)
    gap = np.linalg.norm(poses[:, 0, :2] - poses[:, 1, :2], axis=-1)
    assert (gap >= 0.015 * np.sqrt(2) + 0.02 - 1e-9).all()
  _, info = env.step()
  assert set(info["labels"]) >= {"picked_cube", "picked_puck"}
  assert (info["progress"] == 0.0).all()
  at = env.model.joint("cube").qposadr[0]
  env.sim.qpos[0, at + 2] = desk.TOP - desk.FALLEN - 0.01
  _, info = env.step()
  assert info["done"][0] and not info["success"][0] and not info["done"][1]


def test_both_goals_hold_once_both_objects_rest_on_their_targets(
  written: list[Path],
) -> None:
  task = _load(_two(), written)
  env = Env(task(), replace_autoreset(BLIND), 1)
  observation, _ = env.reset([0])
  cube = [0.05, 0.10, desk.TOP + 0.015 + desk.GAP, np.cos(0.25), 0.0, 0.0, np.sin(0.25)]
  # The ring's top is 0.002 over the desk, so the puck rests on it.
  puck = [-0.05, -0.10, desk.TOP + 0.002 + 0.01 + desk.GAP, 1.0, 0.0, 0.0, 0.0]
  env.reset([0], start=Start(observation.state[0, -1], np.array([cube, puck])))
  info: dict[str, Any] = {}
  for _ in range(40):
    _, info = env.step()
  assert info["progress"][0] == 1.0


def test_describe_and_make_round_trip(written: list[Path]) -> None:
  task = _load(EXAMPLE, written)
  env = Env(task(), BLIND)
  meta = json.loads(json.dumps(env.describe()))
  assert meta["task"] == codegen.task_name(EXAMPLE)
  again = envs.make(meta)
  assert type(again.task) is task
  again.reset([0])


def test_a_hand_written_module_name_is_taken() -> None:
  spec = copy.deepcopy(EXAMPLE)
  spec["module"] = "pick_place"
  assert any("taken" in e for e in codegen.validate(spec))


DESK = json.loads((EDITOR / "examples" / "sort_desk.json").read_text())


def test_the_catalog_in_the_page_matches_the_sim() -> None:
  from specialist_sim.tasks.sort_lego import measures

  page = (EDITOR / "static" / "app.js").read_text()
  for value in (*measures.BRICK, measures.BRICK_MASS):
    assert str(value) in page
  for value in measures.BIN_SIZE:
    assert str(value / 2) in page
  assert codegen.TRAY_FLOOR == measures.TRAY_FLOOR_THICKNESS


def _crate() -> dict[str, Any]:
  spec = copy.deepcopy(EXAMPLE)
  spec.update(module="editor_test_crate", class_name="EditorTestCrate", goals=[])
  spec["objects"] = [
    {
      "name": "crate",
      "part": "crate",
      "shape": "box",
      "size": [0.06, 0.045, 0.04],
      "rgba": [0.18, 0.62, 0.28, 1.0],
      "mass": 0.08,
      "friction": None,
      "spawn": {"center": [0.0, 0.0], "extent": [0.2, 0.2], "yaw": True, "clear": 0.01},
    }
  ]
  spec["fail"] = {"fallen": True, "touch": {}}
  return spec


def test_a_crate_is_a_hollow_box_with_two_handles(written: list[Path]) -> None:
  spec = _crate()
  assert codegen.validate(spec) == []
  task = _load(spec, written)
  env = Env(task(), BLIND)
  body = env.model.body("crate").id
  names = [
    env.model.geom(int(i)).name
    for i in np.flatnonzero(env.model.geom_bodyid == body)
  ]
  assert names.count("crate_floor") == 1
  assert "crate_handle_left" in names and "crate_handle_right" in names
  assert len(names) == 11
  env.reset([0])
  _, info = env.step()
  assert info["progress"][0] == 0.0


def test_the_sorting_desk_validates_and_uses_the_real_parts() -> None:
  assert codegen.validate(DESK) == []
  code = codegen.generate(DESK)
  assert "scene.place_tray" in code
  assert "scene.place_bin" in code
  assert "scene.brick" in code
  assert "UR5" in code
  bad = copy.deepcopy(DESK)
  bad["embodiment"] = "gantry"
  assert any("embodiment" in e for e in codegen.validate(bad))
  bad = copy.deepcopy(DESK)
  bad["objects"][0]["color"] = "green"
  assert any("color" in e for e in codegen.validate(bad))


def test_bricks_in_their_bins_count_and_the_ur5_carries_the_right_hand(
  written: list[Path],
) -> None:
  from specialist_sim.tasks.sort_lego import measures
  from specialist_sim.ur5 import UR5

  task = _load(DESK, written)
  env = Env(task(), replace(BLIND, embodiment=UR5, autoreset=False))
  assert env.model.geom("tray_floor").id >= 0
  assert env.model.geom("red_bin_shell").id >= 0
  assert env.model.body("right_gripper_tool0").id >= 0
  observation, _ = env.reset([0])
  half = measures.BRICK[2] / 2
  poses = []
  for color in ("red", "blue"):
    x, y = measures.bin_middle(color)
    poses.append(
      [
        float(x),
        float(y),
        desk.TOP + measures.BIN_FLOOR[2] + half + desk.GAP,
        1.0,
        0.0,
        0.0,
        0.0,
      ]
    )
  env.reset([0], start=Start(observation.state[0, -1], np.array(poses)))
  info: dict[str, Any] = {}
  for _ in range(80):
    _, info = env.step()
  assert info["progress"][0] == 1.0


def test_the_arm_pose_puts_the_tool_on_the_home() -> None:
  from specialist_sim.tasks import desk as desk_mod

  home = [0.0, -0.16, desk_mod.TOP + 0.18]
  pose = server.arm_pose(home, [0.0, 0.0, desk_mod.TOP])
  tool = pose["links"]["tool0"]["pos"]
  assert np.allclose(tool, home, atol=1e-3)


@pytest.fixture
def api(tmp_path: Path) -> Iterator[str]:
  httpd = server.serve("127.0.0.1", 0)
  thread = threading.Thread(target=httpd.serve_forever, daemon=True)
  thread.start()
  yield f"http://127.0.0.1:{httpd.server_port}"
  httpd.shutdown()
  httpd.server_close()


def _call(url: str, body: Any = None, raw: bytes | None = None) -> tuple[int, Any]:
  data = raw if raw is not None else None if body is None else json.dumps(body).encode()
  request = urllib.request.Request(url, data=data)
  try:
    with urllib.request.urlopen(request) as response:
      return response.status, json.loads(response.read())
  except urllib.error.HTTPError as error:
    return error.code, json.loads(error.read())


def test_the_server_lists_validates_and_generates(api: str) -> None:
  status, listed = _call(f"{api}/api/specs")
  assert status == 200
  assert {"name": "pick_place", "source": "examples"} in listed["specs"]
  status, spec = _call(f"{api}/api/spec?source=examples&name=pick_place")
  assert status == 200 and spec == EXAMPLE
  assert _call(f"{api}/api/spec?source=examples&name=../SCHEMA")[0] == 400
  assert _call(f"{api}/api/validate", EXAMPLE) == (200, {"errors": []})
  status, bad = _call(f"{api}/api/validate", {**EXAMPLE, "module": "No"})
  assert status == 200 and bad["errors"]
  status, made = _call(f"{api}/api/generate", EXAMPLE)
  assert status == 200 and made["errors"] == []
  assert "class PickPlaceEditor(Task)" in made["code"]
  status, refused = _call(f"{api}/api/generate", {**EXAMPLE, "module": "No"})
  assert status == 200 and refused["errors"] and not refused["code"]
  assert _call(f"{api}/api/validate", raw=b"{nope")[0] == 400


def test_the_server_checks_a_spec_in_a_subprocess(api: str) -> None:
  status, result = _call(f"{api}/api/check", EXAMPLE)
  assert status == 200 and result["errors"] == [], result
  assert result["ok"] and result["objects"] == 1 and result["progress"] == 0.0
  assert not result["failed"]
  assert not (TASKS / "pick_place_editor.py").exists()
