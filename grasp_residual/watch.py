"""Play the rollouts a training run saved, in the browser.

  PYTHONPATH=src .venv-lerobot/bin/python -m grasp_residual.watch

Open the printed address. The page follows the newest generation, so leave it
open while training is still writing. Baseline plays the frozen ensemble on
the same seed. The generation and seed boxes jump to another clip.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from grasp_residual import bridge

bridge()

import mujoco
import numpy as np

from grasp_residual.score import GraspScorer
from specialist_sim.embodiment import Floating
from specialist_sim.env import Cfg, Env
from specialist_sim.gripper import HANDS
from specialist_sim.handheld.server import Page
from specialist_sim.scripts.eval import _build_task, _clock
from specialist_sim.ur5 import UR5, UR5Left, UR5Pair


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--run", type=Path, default=Path("grasp_residual/runs/twohandedsortv4")
  )
  parser.add_argument("--port", type=int, default=8014)
  args = parser.parse_args()
  catalog, stamp = _read(args.run)
  env = _room(catalog)
  scorer = GraspScorer(driven=env.cfg.driven, step_dt=env.cfg.clock.step_dt)
  data = mujoco.MjData(env.model)
  scene_gen = -1
  page: Page | None = None
  anchor = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
  green, amber, waiting = (
    "rgba(25, 135, 60, 0.9)",
    "rgba(200, 120, 0, 0.9)",
    "rgba(30, 30, 30, 0.8)",
  )

  generation = 0
  seed = 0
  which = "center"
  follow = True
  paused = False
  stopped = False
  frame = 0
  actions = np.zeros((0, len(env.cfg.driven), 8))
  hold_until = 0.0
  loaded = False

  def paint() -> None:
    nonlocal data, scene_gen
    if env.generation != scene_gen:
      data = mujoco.MjData(env.model)
      scene_gen = env.generation
      staged = True
    else:
      staged = False
    data.qpos[:] = env.sim.qpos[0]
    mujoco.mj_forward(env.model, data)
    if staged and page is not None:
      page.restage(env.model, data.geom_xpos, data.geom_xmat)

  def open_clip(row: dict[str, Any], clip: dict[str, Any]) -> None:
    nonlocal generation, seed, which, frame, actions, loaded, hold_until, paused
    generation = int(row["generation"])
    seed = int(clip["seed"])
    which = str(clip["which"])
    actions = np.load(args.run / "rollouts" / clip["file"])["actions"]
    observation, _info = env.reset(seed=[seed])
    del observation
    scorer.reset()
    frame = 0
    hold_until = 0.0
    loaded = True
    if len(actions) == 0:
      paused = True
    paint()

  def jump(gen: int | None, chosen: int | None, kind: str | None) -> None:
    row, clip = _select(
      catalog, gen if gen is not None else generation, chosen, kind or which
    )
    if row is None or clip is None:
      return
    open_clip(row, clip)

  env.reset(seed=[0])
  paint()
  page = Page(
    env.model, data.geom_xpos, data.geom_xmat, env.task.focus, args.port, None, None
  )
  if catalog is not None:
    row, clip = _select(catalog, _newest(catalog), None, "center")
    if row is not None and clip is not None:
      open_clip(row, clip)

  print(f"open http://localhost:{args.port}")
  due = time.perf_counter()
  while not stopped:
    now = time.perf_counter()
    fresh, stamp = _refresh(args.run, catalog, stamp)
    if fresh is not None:
      catalog = fresh
      if not loaded or (
        follow and _newest(catalog) != generation and frame >= len(actions)
      ):
        row, clip = _select(catalog, _newest(catalog), None, "center")
        if row is not None and clip is not None:
          open_clip(row, clip)
    if page is not None:
      for command in page.poll().commands:
        if command == "pause":
          paused = not paused
        elif command == "restart":
          jump(generation, seed, which)
        elif command == "baseline":
          jump(generation, seed, "baseline" if which == "center" else "center")
        elif command == "follow":
          follow = not follow
          if follow:
            row, clip = _select(catalog, _newest(catalog), None, which)
            if row is not None and clip is not None:
              open_clip(row, clip)
        elif command == "next":
          jump(generation, _next_seed(catalog, generation, seed), which)
          follow = False
        elif command == "stop":
          stopped = True
        elif command.startswith("gen:"):
          chosen = _number(command)
          if chosen is not None:
            follow = False
            jump(chosen, None, which)
        elif command.startswith("seed:"):
          chosen = _number(command)
          if chosen is not None:
            follow = False
            jump(generation, chosen, which)
    if loaded and not paused and frame < len(actions):
      env.step(actions[frame][None, None])
      scorer.update(env)
      frame += 1
      if frame >= len(actions):
        scorer.finish()
        hold_until = time.perf_counter() + 1.5
    elif (
      loaded
      and not paused
      and frame >= len(actions)
      and time.perf_counter() >= hold_until
    ):
      if follow and _newest(catalog) != generation:
        row, clip = _select(catalog, _newest(catalog), None, "center")
      else:
        row, clip = _select(
          catalog, generation, _next_seed(catalog, generation, seed), which
        )
      if row is not None and clip is not None:
        open_clip(row, clip)
    if page is not None:
      paint()
      page.show(
        data.geom_xpos,
        data.geom_xmat,
        anchor,
        _status(
          catalog,
          generation,
          seed,
          which,
          follow,
          paused,
          frame,
          actions,
          scorer,
          green,
          amber,
          waiting,
        ),
      )
    due = max(due + env.cfg.clock.step_dt, now)
    wait = due - time.perf_counter()
    if wait > 0:
      time.sleep(wait)
  print("stopped")


def _room(catalog: dict[str, Any] | None) -> Env[Any]:
  """The training room, without cameras. Replaying actions does not read them."""
  task_name = "sort_to_random"
  hands = "both"
  floating = True
  fps = 30.0
  if catalog is not None:
    task_name = str(catalog.get("task", task_name))
    hands = str(catalog.get("hands", hands))
    floating = bool(catalog.get("floating", floating))
    fps = float(catalog.get("fps", fps))
  driven = HANDS if hands == "both" else (hands,)
  if floating:
    embodiment = Floating
  elif hands == "both":
    embodiment = UR5Pair
  elif hands == "left":
    embodiment = UR5Left
  else:
    embodiment = UR5
  return Env(
    _build_task(task_name, None, None),
    Cfg(
      clock=_clock(fps, 1),
      embodiment=embodiment,
      driven=driven,
      image_hands=(),
      image_size=64,
      supersample=1,
      camera_latency=0.0,
      autoreset=False,
    ),
  )


def _read(run: Path) -> tuple[dict[str, Any] | None, float]:
  path = run / "rollouts" / "index.json"
  if not path.is_file():
    return None, 0.0
  try:
    return json.loads(path.read_text()), path.stat().st_mtime
  except json.JSONDecodeError:
    return None, path.stat().st_mtime


def _refresh(
  run: Path, catalog: dict[str, Any] | None, stamp: float
) -> tuple[dict[str, Any] | None, float]:
  path = run / "rollouts" / "index.json"
  if not path.is_file():
    return None, stamp
  mtime = path.stat().st_mtime
  if catalog is not None and mtime == stamp:
    return None, stamp
  try:
    return json.loads(path.read_text()), mtime
  except json.JSONDecodeError:
    return None, stamp


def _newest(catalog: dict[str, Any] | None) -> int:
  if not catalog or not catalog.get("generations"):
    return 0
  return max(int(row["generation"]) for row in catalog["generations"])


def _select(
  catalog: dict[str, Any] | None,
  generation: int,
  seed: int | None,
  which: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
  if catalog is None:
    return None, None
  rows = {int(row["generation"]): row for row in catalog.get("generations", [])}
  row = rows.get(generation)
  if row is None and rows:
    row = rows[_newest(catalog)]
  if row is None:
    return None, None
  clips = list(row["clips"])
  if seed is None and clips:
    seed = int(clips[0]["seed"])
  chosen = _clip(clips, seed, which)
  if chosen is None and which == "center":
    chosen = _clip(clips, seed, "baseline")
  if chosen is None and which == "baseline":
    for earlier in catalog["generations"]:
      chosen = _clip(earlier["clips"], seed, "baseline")
      if chosen is not None:
        break
  if chosen is None and clips:
    chosen = clips[0]
  return row, chosen


def _clip(
  clips: list[dict[str, Any]], seed: int | None, which: str
) -> dict[str, Any] | None:
  for clip in clips:
    if int(clip["seed"]) == seed and clip["which"] == which:
      return clip
  return None


def _next_seed(catalog: dict[str, Any] | None, generation: int, seed: int) -> int:
  row, _clip_found = _select(catalog, generation, seed, "center")
  if row is None:
    return seed
  seeds = list(dict.fromkeys(int(clip["seed"]) for clip in row["clips"]))
  if not seeds:
    return seed
  if seed not in seeds:
    return seeds[0]
  return seeds[(seeds.index(seed) + 1) % len(seeds)]


def _number(command: str) -> int | None:
  try:
    return int(command.split(":", 1)[1])
  except ValueError:
    return None


def _status(
  catalog: dict[str, Any] | None,
  generation: int,
  seed: int,
  which: str,
  follow: bool,
  paused: bool,
  frame: int,
  actions: np.ndarray,
  scorer: GraspScorer,
  green: str,
  amber: str,
  waiting: str,
) -> dict[str, Any]:
  if catalog is None or not loaded_generations(catalog):
    headline = "Waiting for a generation"
    detail = "training has not saved a rollout yet"
    color = waiting
    progress = 0.0
  else:
    row = next(
      (
        item for item in catalog["generations"] if int(item["generation"]) == generation
      ),
      None,
    )
    gain = None if row is None else row.get("gain_mm")
    label = "baseline" if which == "baseline" else "corrected"
    if which == "center" and gain is not None:
      headline = f"gen {generation}   {label}   {gain:+.1f} mm"
    else:
      headline = f"gen {generation}   {label}"
    if paused:
      headline = f"Paused   {headline}"
    detail = f"seed {seed}   {scorer.score().line()}   {frame * scorer.step_dt:.1f}s"
    color = amber if paused else green
    progress = frame / max(len(actions), 1)
  return {
    "headline": headline,
    "color": color,
    "detail": detail,
    "buttons": "",
    "progress": progress,
    "ended": 0,
    "controls": [
      {"name": "gen", "label": "gen", "input": "number", "value": generation},
      {"name": "seed", "label": "seed", "input": "number", "value": seed},
      {"name": "baseline", "label": "Baseline" if which == "center" else "Corrected"},
      {"name": "pause", "label": "Play" if paused else "Pause"},
      {"name": "restart", "label": "Restart"},
      {"name": "next", "label": "Next"},
      {"name": "follow", "label": "Following" if follow else "Follow"},
      {"name": "stop", "label": "Stop"},
    ],
  }


def loaded_generations(catalog: dict[str, Any]) -> bool:
  return any(row.get("clips") for row in catalog.get("generations", []))


if __name__ == "__main__":
  main()
