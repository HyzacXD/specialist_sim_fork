"""The page that authors path plans and can play one seed.

  uv run python -m pathing.editor

Plans live in ``pathing/plans``. The page lists stages as fields and draws the
seed, so a stage can be dragged in the room instead of typed. Play on this page
runs one seed and plays it back in the room, naming the body each hand locked
and the task score. ``pathing.play`` opens the viewer and asks Keep or Delete.

A stage's expert field sets the phase its hand is in from there on. ``sort``
only counts once that stage has finished with the hand's brick held off the
tray. A two-handed plan that names one records ``expert_id`` (0 pickup, 1 sort
uncrossed, 2 sort crossed) with each kept episode, and the playback shows it.
"""

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from pathing.plan import EXPERTS, Plan, dump, load
from pathing.play import fingertip_reach, pack_film, run_seeds
from pathing.preview import preview
from pathing.targets import catalog
from pathing.tasks import TASKS, make_task, task_schema
from specialist_sim.env import ROWWISE, Cfg, Env
from specialist_sim.handheld.xr import FINGER

ROOT = Path(__file__).resolve().parents[1]
PLANS = Path(__file__).resolve().parent / "plans"
STATIC = Path(__file__).resolve().parent / "static"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
}
MAX_BODY = 1_000_000


def main() -> None:
  import argparse

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=8770)
  args = parser.parse_args()
  PLANS.mkdir(parents=True, exist_ok=True)
  server = ThreadingHTTPServer((args.host, args.port), Handler)
  print(f"open http://{args.host}:{args.port}")
  server.serve_forever()


class Handler(BaseHTTPRequestHandler):
  def do_GET(self) -> None:
    url = urlparse(self.path)
    if url.path == "/api/plans":
      return self._json(200, {"plans": _listed()})
    if url.path == "/api/tasks":
      return self._json(200, {"tasks": list(TASKS), "experts": list(EXPERTS)})
    if url.path == "/api/schema":
      return self._schema(url.query)
    if url.path == "/api/plan":
      return self._read_plan(url.query)
    if url.path == "/":
      return self._file(STATIC / "index.html")
    name = url.path.removeprefix("/")
    if name in ("editor.js", "editor.css", "view.js"):
      return self._file(STATIC / name)
    self._json(404, {"error": "not found"})

  def do_POST(self) -> None:
    url = urlparse(self.path)
    try:
      body = _body(self)
    except ValueError as error:
      return self._json(400, {"error": str(error)})
    try:
      if url.path == "/api/plan":
        return self._write_plan(body)
      if url.path == "/api/play":
        return self._play(body)
      if url.path == "/api/scene":
        return self._scene(body)
      if url.path == "/api/preview":
        return self._preview(body)
    except ValueError as error:
      return self._json(400, {"error": str(error)})
    except Exception as error:  # a bad seed or a sim failure, shown in the page
      return self._json(500, {"error": str(error)})
    self._json(404, {"error": "not found"})

  def do_DELETE(self) -> None:
    url = urlparse(self.path)
    if url.path != "/api/plan":
      return self._json(404, {"error": "not found"})
    try:
      path = _plan_path(parse_qs(url.query).get("name", [""])[0])
    except ValueError as error:
      return self._json(400, {"error": str(error)})
    if path.exists():
      path.unlink()
    self._json(200, {"ok": True})

  def log_message(self, fmt: str, *args: object) -> None:
    return

  def _schema(self, query: str) -> None:
    try:
      name = parse_qs(query).get("task", [""])[0]
      self._json(200, task_schema(name))
    except ValueError as error:
      self._json(400, {"error": str(error)})

  def _read_plan(self, query: str) -> None:
    try:
      path = _plan_path(parse_qs(query).get("name", [""])[0])
      plan = load(path)
    except ValueError as error:
      return self._json(400, {"error": str(error)})
    if not path.exists():
      return self._json(404, {"error": "no such plan"})
    self._json(200, {"name": path.stem, "plan": plan.to_dict()})

  def _write_plan(self, body: dict[str, Any]) -> None:
    path = _plan_path(str(body.get("name", "")))
    raw = body.get("plan")
    if not isinstance(raw, dict):
      raise ValueError("plan is a JSON object")
    plan = Plan.from_dict(raw)
    dump(path, plan)
    self._json(200, {"name": path.stem, "plan": plan.to_dict()})

  def _play(self, body: dict[str, Any]) -> None:
    path = _plan_path(str(body.get("name", "")))
    if not path.exists():
      raise ValueError(f"save {path.stem} before playing it")
    out = Path(str(body.get("out", "recordings/pathing")))
    if not out.is_absolute():
      out = ROOT / out
    seed = int(body.get("seed", 0))
    film: list[dict[str, Any]] = []
    outcomes = run_seeds(path, out, seed, 1, film=film)
    payload = outcomes[0].to_dict()
    payload["film"] = pack_film(film)
    self._json(200, payload)

  def _scene(self, body: dict[str, Any]) -> None:
    env, reach = _room(body)
    self._json(200, {"reach": round(reach, 4), "bodies": catalog(env)})

  def _preview(self, body: dict[str, Any]) -> None:
    raw = body.get("plan")
    if not isinstance(raw, dict):
      raise ValueError("plan is a JSON object")
    plan = Plan.from_dict(raw)
    env, reach = _room(body)
    self._json(200, preview(env, plan, reach, int(body.get("seed", 0))))

  def _file(self, path: Path) -> None:
    if not path.is_file():
      return self._json(404, {"error": "not found"})
    data = path.read_bytes()
    self.send_response(200)
    self.send_header("Content-Type", TYPES.get(path.suffix, "application/octet-stream"))
    self.send_header("Content-Length", str(len(data)))
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    self.wfile.write(data)

  def _json(self, status: int, payload: dict[str, Any]) -> None:
    data = json.dumps(payload).encode()
    self.send_response(status)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(data)))
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    self.wfile.write(data)


def _room(body: dict[str, Any]) -> tuple[Env[Any], float]:
  """The task standing at ``seed``, and how far the tag sits above the fingers."""
  task = str(body.get("task", ""))
  fields = body.get("fields", {})
  if not isinstance(fields, dict):
    raise ValueError("fields is a JSON object")
  seed = int(body.get("seed", 0))
  env = Env(make_task(task, fields), Cfg(clock=ROWWISE, finger=FINGER, image_hands=()))
  reach = fingertip_reach(env, str(body.get("hand", "right")))
  env.reset([seed])
  return env, reach


def _listed() -> list[dict[str, str]]:
  rows = []
  for path in sorted(PLANS.glob("*.json")):
    try:
      task = str(json.loads(path.read_text()).get("task", ""))
    except json.JSONDecodeError:
      task = ""
    rows.append({"name": path.stem, "task": task})
  return rows


def _plan_path(name: str) -> Path:
  if NAME.fullmatch(name) is None:
    raise ValueError("the plan name is letters, numbers, dots, dashes or underscores")
  return PLANS / f"{name}.json"


def _body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
  length = int(handler.headers.get("Content-Length", "0"))
  if length > MAX_BODY:
    raise ValueError("the request is too large")
  raw = handler.rfile.read(length)
  try:
    parsed = json.loads(raw.decode() or "{}")
  except json.JSONDecodeError as error:
    raise ValueError(f"the body is not JSON: {error}") from error
  if not isinstance(parsed, dict):
    raise ValueError("the body is a JSON object")
  return parsed


if __name__ == "__main__":
  main()
