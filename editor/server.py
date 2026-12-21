"""The task editor's server: the browser page, and a JSON API that validates,
generates, saves and smoke-checks task specs. Standard library only.

    python editor/server.py [--port 8765] [--host 127.0.0.1]
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import codegen  # noqa: E402

STATIC = HERE / "static"
SOURCES = {"examples": HERE / "examples", "specs": HERE / "specs"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
}
CHECK_TIMEOUT = 120
MAX_BODY = 4_000_000
ROOT = HERE.parent
MESHES = {
  "ur5/base.stl": ROOT / "src/specialist_sim/assets/ur5/meshes/collision/base.stl",
  "ur5/shoulder.stl": ROOT
  / "src/specialist_sim/assets/ur5/meshes/collision/shoulder.stl",
  "ur5/upperarm.stl": ROOT
  / "src/specialist_sim/assets/ur5/meshes/collision/upperarm.stl",
  "ur5/forearm.stl": ROOT
  / "src/specialist_sim/assets/ur5/meshes/collision/forearm.stl",
  "ur5/wrist1.stl": ROOT / "src/specialist_sim/assets/ur5/meshes/collision/wrist1.stl",
  "ur5/wrist2.stl": ROOT / "src/specialist_sim/assets/ur5/meshes/collision/wrist2.stl",
  "ur5/wrist3.stl": ROOT / "src/specialist_sim/assets/ur5/meshes/collision/wrist3.stl",
  "bin/akrobin.stl": ROOT
  / "src/specialist_sim/tasks/sort_lego/assets/akrobin_30210.stl",
}
ARM_LINKS = (
  "base_link",
  "shoulder_link",
  "upper_arm_link",
  "forearm_link",
  "wrist_1_link",
  "wrist_2_link",
  "wrist_3_link",
  "tool0",
)
_ARM: Any = None
_ARM_LOCK = threading.Lock()

# Run in a subprocess: import a generated task, reset it and hold the hands.
CHECK = r"""
import importlib.util, json, sys, traceback
root, module, name, editor, embodiment, src = sys.argv[1:7]
# The temp tree holds only the generated module, loaded by path below. The real
# package is ``src``; a uv venv does not always honour PYTHONPATH.
sys.path[:0] = [src, editor]
result = {"errors": [], "ok": False}
try:
  from specialist_sim.env import Cfg, Env
  file = f"{root}/src/specialist_sim/tasks/{module}.py"
  full = f"specialist_sim.tasks.{module}"
  found = importlib.util.spec_from_file_location(full, file)
  mod = importlib.util.module_from_spec(found)
  sys.modules[full] = mod
  found.loader.exec_module(mod)
  cfg = {"image_hands": ()}
  if embodiment == "ur5":
    from specialist_sim.ur5 import UR5

    cfg["embodiment"] = UR5
  env = Env(getattr(mod, name)(), Cfg(**cfg))
  env.reset([0])
  steps = max(1, round(1.0 / env.cfg.clock.step_dt))
  info = {}
  for _ in range(steps):
    _, info = env.step()
  progress = float(info["progress"][0])
  result.update(
    ok=True,
    objects=int(env.objects().poses.shape[1]),
    bodies=int(env.model.nbody),
    progress=progress,
    failed=bool(info["done"][0] and not info["success"][0]),
    log=f"held the start hands for {steps} steps; progress {progress:.3f}",
  )
except BaseException:
  result["errors"].append(traceback.format_exc())
print("RESULT" + json.dumps(result))
"""


def check(spec: dict[str, Any]) -> dict[str, Any]:
  """Generate ``spec`` into a temp dir and run it in a subprocess."""
  errors = codegen.validate(spec)
  if errors:
    return {"errors": errors, "ok": False}
  with tempfile.TemporaryDirectory() as tmp:
    codegen.write(spec, Path(tmp))
    src = str(codegen.ROOT / "src")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([src, str(HERE)])}
    command = [sys.executable, "-c", CHECK, tmp, spec["module"], spec["class_name"]]
    try:
      done = subprocess.run(
        [*command, str(HERE), spec.get("embodiment") or "floating", src],
        capture_output=True,
        text=True,
        timeout=CHECK_TIMEOUT,
        env=env,
        check=False,
        cwd=tmp,
      )
    except subprocess.TimeoutExpired:
      return {"errors": [f"the check took over {CHECK_TIMEOUT} s"], "ok": False}
  line = next((x for x in done.stdout.splitlines() if x.startswith("RESULT")), None)
  if line is None:
    return {
      "errors": ["the check crashed:\n" + (done.stderr or done.stdout)[-3000:]],
      "ok": False,
    }
  result = json.loads(line[len("RESULT") :])
  if done.stderr.strip():
    result["log"] = result.get("log", "") + "\n" + done.stderr[-2000:]
  return result


def _arm() -> Any:
  """The compiled UR5, built once and shared by pose queries."""
  global _ARM
  if _ARM is None:
    import mujoco

    from specialist_sim.ur5 import _SEEDS, UR5

    spec = mujoco.MjSpec()
    UR5.attach(spec, "right")
    model = spec.compile()
    _ARM = (model, mujoco.MjData(model), UR5(model), tuple(_SEEDS), mujoco)
  return _ARM


def arm_pose(home: list[float], focus: list[float]) -> dict[str, Any]:
  """Link frames of the UR5 with its tool on ``home``, aimed at ``focus``."""
  import numpy as np

  from specialist_sim import rotation

  with _ARM_LOCK:
    model, data, arm, seeds, mujoco = _arm()
    delta = np.asarray(focus, float) - np.asarray(home, float)
    if float(np.linalg.norm(delta)) < 1e-6:
      delta = np.array([1.0, 0.0, 0.0])
    pose = np.array([*home, *rotation.pointing(delta)])
    qpos = np.zeros(model.nq)
    qpos[arm._qadr[1]] = arm._solve(qpos, 1, pose, seeds)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    links = {}
    for name in ARM_LINKS:
      body = model.body(f"right_gripper_{name}").id
      links[name] = {
        "pos": [float(v) for v in data.xpos[body]],
        "quat": [float(v) for v in data.xquat[body]],
      }
    return {"links": links}


def listing() -> list[dict[str, str]]:
  return [
    {"name": path.stem, "source": source}
    for source, folder in SOURCES.items()
    for path in sorted(folder.glob("*.json"))
  ]


class Handler(BaseHTTPRequestHandler):
  def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
    if os.environ.get("EDITOR_QUIET") is None:
      super().log_message(format, *args)

  def _send(self, status: int, body: bytes, kind: str) -> None:
    self.send_response(status)
    self.send_header("Content-Type", kind)
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    self.wfile.write(body)

  def _json(self, payload: Any, status: int = 200) -> None:
    self._send(status, json.dumps(payload).encode(), "application/json")

  def do_GET(self) -> None:  # noqa: N802
    url = urlparse(self.path)
    if url.path.startswith("/meshes/"):
      return self._mesh(url.path[len("/meshes/") :])
    if url.path == "/api/specs":
      return self._json({"specs": listing()})
    if url.path == "/api/spec":
      query = parse_qs(url.query)
      source = query.get("source", [""])[0]
      name = query.get("name", [""])[0]
      if source not in SOURCES or not NAME.match(name) or ".." in name:
        return self._json({"errors": ["unknown spec"]}, 400)
      path = SOURCES[source] / f"{name}.json"
      if not path.is_file():
        return self._json({"errors": [f"no spec {source}/{name}"]}, 404)
      return self._send(200, path.read_bytes(), "application/json")
    return self._static(url.path)

  def _mesh(self, key: str) -> None:
    path = MESHES.get(key)
    if path is None or not path.is_file():
      return self._json({"errors": [f"not found: {key}"]}, 404)
    return self._send(200, path.read_bytes(), "model/stl")

  def _static(self, path: str) -> None:
    relative = "index.html" if path in ("", "/") else path.lstrip("/")
    target = (STATIC / relative).resolve()
    if not target.is_relative_to(STATIC.resolve()) or not target.is_file():
      return self._json({"errors": [f"not found: {path}"]}, 404)
    kind = TYPES.get(target.suffix, "application/octet-stream")
    return self._send(200, target.read_bytes(), kind)

  def do_POST(self) -> None:  # noqa: N802
    path = urlparse(self.path).path
    routes = {
      "/api/validate": self._validate,
      "/api/generate": self._generate,
      "/api/save": self._save,
      "/api/check": self._check,
      "/api/arm": self._arm_pose,
    }
    if path not in routes:
      return self._json({"errors": [f"not found: {path}"]}, 404)
    try:
      length = int(self.headers.get("Content-Length", "0"))
      if length > MAX_BODY:
        return self._json({"errors": ["body too large"]}, 413)
      spec = json.loads(self.rfile.read(length) or b"null")
    except (ValueError, UnicodeDecodeError) as error:
      return self._json({"errors": [f"malformed JSON: {error}"]}, 400)
    if not isinstance(spec, dict):
      return self._json({"errors": ["the body must be a JSON object"]}, 400)
    try:
      return self._json(routes[path](spec))
    except Exception as error:  # noqa: BLE001
      return self._json({"errors": [f"{type(error).__name__}: {error}"]})

  def _validate(self, spec: dict[str, Any]) -> dict[str, Any]:
    return {"errors": codegen.validate(spec)}

  def _generate(self, spec: dict[str, Any]) -> dict[str, Any]:
    errors = codegen.validate(spec)
    return {"errors": errors, "code": "" if errors else codegen.generate(spec)}

  def _save(self, spec: dict[str, Any]) -> dict[str, Any]:
    errors = codegen.validate(spec)
    if errors:
      return {"errors": errors}
    module_path = codegen.write(spec)
    spec_path = codegen.save_spec(spec, SOURCES["specs"])
    return {
      "errors": [],
      "spec_path": str(spec_path),
      "module_path": str(module_path),
      "task": codegen.task_name(spec),
    }

  def _check(self, spec: dict[str, Any]) -> dict[str, Any]:
    return check(spec)

  def _arm_pose(self, spec: dict[str, Any]) -> dict[str, Any]:
    home, focus = spec.get("home"), spec.get("focus")
    ok = (
      isinstance(home, list)
      and isinstance(focus, list)
      and len(home) == 3
      and len(focus) == 3
      and all(isinstance(v, int | float) for v in [*home, *focus])
    )
    if not ok:
      return {"errors": ["home and focus must be lists of 3 numbers"]}
    try:
      return arm_pose(home, focus)
    except Exception as error:  # noqa: BLE001
      return {"errors": [f"{type(error).__name__}: {error}"]}


def serve(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
  return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--port", type=int, default=8765)
  parser.add_argument("--host", default="127.0.0.1")
  args = parser.parse_args()
  server = serve(args.host, args.port)
  print(f"task editor at http://{args.host}:{server.server_port}/")
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    pass


if __name__ == "__main__":
  main()
