"""The tasks a plan can drive, by the same names ``sim-record`` uses."""

import dataclasses
import types
from typing import Any, Literal, Union, get_args, get_origin

from specialist_sim.env import Task
from specialist_sim.tasks.box_tray import BoxTray
from specialist_sim.tasks.pick_place import PickPlace
from specialist_sim.tasks.sort import Sort
from specialist_sim.tasks.sort_lego import SortLego
from specialist_sim.tasks.sort_lego2 import SortLego2
from specialist_sim.tasks.sort_pile import SortPile
from specialist_sim.tasks.sort_to_random import SortToRandom

TASKS: dict[str, type[Task]] = {
  "sort": Sort,
  "sort-lego": SortLego,
  "sort-lego2": SortLego2,
  "sort_to_random": SortToRandom,
  "sort_pile": SortPile,
  "pick-place": PickPlace,
  "box-tray": BoxTray,
}


def make_task(name: str, fields: dict[str, Any]) -> Task:
  """The task ``name`` constructed with ``fields``."""
  if name not in TASKS:
    known = ", ".join(TASKS)
    raise ValueError(f"unknown task {name!r}; known tasks: {known}")
  try:
    return TASKS[name](**fields)
  except TypeError as error:
    raise ValueError(f"{name} does not take {fields}") from error


def score_line(counts: dict[str, int], progress: float) -> str:
  """The line the editor and the viewer show for one env's verdict.

  A sort is ``sorted of started``, two bricks into two bins, not one episode.
  """
  if "sorted" in counts and "started" in counts:
    line = f"{int(counts['sorted'])} of {int(counts['started'])} sorted"
  else:
    line = f"progress {progress:.2f}"
  extras = [
    f"{key.replace('_', ' ')} {int(counts[key])}"
    for key in ("on_tray", "lost", "missorted")
    if key in counts
  ]
  if extras:
    line = f"{line} · {' · '.join(extras)}"
  return line


def task_schema(name: str) -> dict[str, Any]:
  """The knobs ``name`` takes, so the editor can draw them instead of a JSON box."""
  if name not in TASKS:
    known = ", ".join(TASKS)
    raise ValueError(f"unknown task {name!r}; known tasks: {known}")
  cls = TASKS[name]
  rows = []
  pins = any(item.name == "pinned" for item in dataclasses.fields(cls))
  for item in dataclasses.fields(cls):
    if item.name == "pinned":
      continue
    kind, choices = _kind(item.type)
    default = None if item.default is dataclasses.MISSING else item.default
    rows.append(
      {
        "name": item.name,
        "kind": kind,
        "choices": choices,
        "default": default,
        "seeded": pins,
      }
    )
  return {"task": name, "fields": rows, "pins": pins}


def _kind(annotation: Any) -> tuple[str, list[str]]:
  """``bool``, ``int``, ``float``, ``choice`` or ``text``, and the choices."""
  origin = get_origin(annotation)
  if origin is Literal:
    return "choice", [str(item) for item in get_args(annotation)]
  if annotation is bool:
    return "bool", []
  if annotation is int:
    return "int", []
  if annotation is float:
    return "float", []
  if origin in (Union, types.UnionType):
    inner = [item for item in get_args(annotation) if item is not type(None)]
    if len(inner) == 1:
      return _kind(inner[0])
  return "text", []
