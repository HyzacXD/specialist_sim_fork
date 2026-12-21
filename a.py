"""Drive the right gripper from the keyboard and record a Quest-format episode.

MuJoCo's viewer owns every letter and the digits 0 to 5. The binds here are
the arrow cluster, F8 and above, 6 to 9, Backspace, and the numeric keypad.

  Up/Down or Num8/Num2     along the fingers, as the hand was laid
  Home/End or Num4/Num6    the hand's left / right
  Insert/Delete or Num9/Num3   toward the lens / away
  F8/F9 or Num7/Num1       roll
  F10/F11 or Num+/Num-     pitch
  F12/PageDown or Num*/Num/    yaw
  6/7 or Num0/Num.         close / open
  8 record    9 keep    Backspace drop    Shift+Backspace new layout

A kept take is the file ``sim-record`` writes: ``recordings/keyboard/<time>.npz``
with ``timestamp``, ``state``, ``setpoint``, ``qpos`` and a JSON ``meta``.
``state`` is both hands, ``[x, y, z, qw, qx, qy, qz, opening]``, at 100 Hz.
The left hand stays where the reset put it. 9 keeps the take only once the cube
is resting on the tape, which is the Quest recorder's progress rule.

  uv run python a.py
  uv run --extra dataset sim-state recordings/keyboard/*.npz --output-dir ~/dataset_sim

The second command is what turns the episode into the state layer training reads.
"""

import ctypes
import ctypes.util
import time
from datetime import datetime
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from specialist_sim import episode, rotation
from specialist_sim.env import ROWWISE, Cfg, Env, hold
from specialist_sim.episode import Episode, Rows
from specialist_sim.gripper import HANDS, OPEN, SHUT
from specialist_sim.handheld import xr
from specialist_sim.tasks.pick_place import PickPlace

OUT = Path("recordings/keyboard")
SPEED = 0.15  # metres per second
TURN = 1.0  # radians per second
JAW = 1.2  # opening units per second
# X keysyms. Each action lists the arrow-cluster key, then its numpad twin.
BIND = {
  "forward": (0xFF52, 0xFFB8),
  "back": (0xFF54, 0xFFB2),
  "left": (0xFF50, 0xFFB4),
  "right": (0xFF57, 0xFFB6),
  "up": (0xFF63, 0xFFB9),
  "down": (0xFFFF, 0xFFB3),
  "roll_pos": (0xFFC5, 0xFFB7),
  "roll_neg": (0xFFC6, 0xFFB1),
  "pitch_pos": (0xFFC7, 0xFFAB),
  "pitch_neg": (0xFFC8, 0xFFAD),
  "yaw_pos": (0xFFC9, 0xFFAA),
  "yaw_neg": (0xFF56, 0xFFAF),
  "close": (0x36, 0xFFB0),
  "open": (0x37, 0xFFAE),
  "record": (0x38,),
  "keep": (0x39,),
  "drop": (0xFF08,),
  "shift": (0xFFE1, 0xFFE2),
}


class Keys:
  """Which letter keys are down, from the X server."""

  def __init__(self) -> None:
    lib = ctypes.util.find_library("X11")
    if lib is None:
      raise RuntimeError("libX11 is required to read the keyboard")
    x11 = ctypes.cdll.LoadLibrary(lib)
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    x11.XKeysymToKeycode.restype = ctypes.c_ubyte
    x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    x11.XGetInputFocus.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_ulong),
      ctypes.POINTER(ctypes.c_int),
    ]
    x11.XFetchName.argtypes = [
      ctypes.c_void_p,
      ctypes.c_ulong,
      ctypes.POINTER(ctypes.c_char_p),
    ]
    x11.XFetchName.restype = ctypes.c_int
    x11.XQueryTree.argtypes = [
      ctypes.c_void_p,
      ctypes.c_ulong,
      ctypes.POINTER(ctypes.c_ulong),
      ctypes.POINTER(ctypes.c_ulong),
      ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)),
      ctypes.POINTER(ctypes.c_uint),
    ]
    x11.XQueryTree.restype = ctypes.c_int
    x11.XFree.argtypes = [ctypes.c_void_p]
    x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
    x11.XDefaultRootWindow.restype = ctypes.c_ulong
    display = x11.XOpenDisplay(None)
    if not display:
      raise RuntimeError("XOpenDisplay failed; DISPLAY is not set")
    self._x = x11
    self._display = display
    self._map = ctypes.create_string_buffer(32)
    self._code = {
      name: tuple(
        code
        for sym in syms
        if (code := x11.XKeysymToKeycode(display, sym))
      )
      for name, syms in BIND.items()
    }
    self._was: set[str] = set()

  def _title(self, window: int) -> str:
    name = ctypes.c_char_p()
    if not self._x.XFetchName(self._display, window, ctypes.byref(name)):
      return ""
    title = name.value.decode(errors="replace") if name.value else ""
    self._x.XFree(name)
    return title

  def focused(self) -> bool:
    """The MuJoCo window, or one of its children, is receiving keys."""
    window = ctypes.c_ulong()
    revert = ctypes.c_int()
    self._x.XGetInputFocus(self._display, ctypes.byref(window), ctypes.byref(revert))
    current = window.value
    root = self._x.XDefaultRootWindow(self._display)
    # 1 is PointerRoot, not a window. Asking X for its name kills the viewer.
    while current > 1 and current != root:
      if self._title(current).startswith("MuJoCo"):
        return True
      parent = ctypes.c_ulong()
      root_ret = ctypes.c_ulong()
      count = ctypes.c_uint()
      kids = ctypes.POINTER(ctypes.c_ulong)()
      self._x.XQueryTree(
        self._display,
        current,
        ctypes.byref(root_ret),
        ctypes.byref(parent),
        ctypes.byref(kids),
        ctypes.byref(count),
      )
      if kids:
        self._x.XFree(ctypes.cast(kids, ctypes.c_void_p))
      if parent.value in (0, current):
        return False
      current = parent.value
    return False

  def poll(self) -> set[str]:
    self._x.XQueryKeymap(self._display, self._map)
    raw = self._map.raw
    return {
      name
      for name, codes in self._code.items()
      if any(raw[code // 8] & (1 << (code % 8)) for code in codes)
    }

  def edge(self, down: set[str], name: str) -> bool:
    """True on the step a key goes down."""
    return name in down and name not in self._was

  def remember(self, down: set[str]) -> None:
    self._was = set(down)


def apply(hand: np.ndarray, down: set[str], dt: float, facing: np.ndarray) -> None:
  """Move one hand setpoint, ``(8,)``, along ``facing``.

  ``facing`` is the hand's quaternion when the layout was laid, wxyz. Its x
  axis is the fingers, its y is the hand's left, and its z is the lens side.
  Later rotation of the hand does not move these axes.
  """
  move = np.zeros(3)
  if "forward" in down:
    move[0] += SPEED
  if "back" in down:
    move[0] -= SPEED
  if "left" in down:
    move[1] += SPEED
  if "right" in down:
    move[1] -= SPEED
  if "up" in down:
    move[2] += SPEED
  if "down" in down:
    move[2] -= SPEED
  hand[:3] += rotation.rotate(facing, move * dt)

  spin = np.zeros(3)
  if "roll_pos" in down:
    spin[0] += TURN
  if "roll_neg" in down:
    spin[0] -= TURN
  if "pitch_pos" in down:
    spin[1] += TURN
  if "pitch_neg" in down:
    spin[1] -= TURN
  if "yaw_pos" in down:
    spin[2] += TURN
  if "yaw_neg" in down:
    spin[2] -= TURN
  if spin.any():
    turn = rotation.rotate(facing, spin * dt)
    hand[3:7] = rotation.multiply(rotation.exp(turn), hand[3:7])
    hand[3:7] /= np.linalg.norm(hand[3:7])

  jaw = 0.0
  if "close" in down:
    jaw -= JAW
  if "open" in down:
    jaw += JAW
  hand[7] = np.clip(hand[7] + jaw * dt, SHUT, OPEN)


def main() -> None:
  # Same room sim-record opens, minus the headset. Both hands are in the action
  # so the saved cfg matches a Quest episode. The keyboard moves the right one.
  env = Env(
    PickPlace(),
    Cfg(clock=ROWWISE, finger=xr.FINGER, image_hands=(), autoreset=False),
    num_envs=1,
  )
  observation, info = env.reset([0])
  command = observation.state[:, -1].copy()
  right = HANDS.index("right")
  facing = command[0, right, 3:7].copy()
  data = mujoco.MjData(env.model)
  keys = Keys()
  seed = 0
  recording = False
  taken: list[Rows] | None = None
  name = ""
  note = "click the window"
  written = ""
  meta = env.describe()
  period = env.cfg.clock.step_dt
  told = False
  announced = False
  print(__doc__, flush=True)

  def sync() -> None:
    data.qpos[:] = env.sim.qpos[0]
    mujoco.mj_forward(env.model, data)

  def keep() -> str:
    nonlocal recording, taken, written
    if not taken:
      return "nothing to keep"
    if info["progress"][0] <= 0:
      return "not kept: cube is not on the tape"
    counts = {key: int(value[0]) for key, value in info["counts"].items()}
    path = episode.save(
      OUT, Episode(name, episode.joined(taken), {**meta, "score": counts})
    )
    written = str(path)
    recording = False
    taken = None
    print(f"\nkept {path}")
    return f"kept {path.name}"

  def drop(say: bool) -> str:
    nonlocal recording, taken
    had = bool(taken)
    recording = False
    taken = None
    if say and had:
      print("\ndropped")
      return "dropped"
    return note

  sync()
  with mujoco.viewer.launch_passive(env.model, data) as viewer:
    viewer.cam.lookat[:] = env.task.focus
    viewer.cam.distance = 0.9
    viewer.cam.azimuth = 0.0
    viewer.cam.elevation = -50.0
    picture = np.array(viewer.opt.flags, copy=True)
    frame, label = int(viewer.opt.frame), int(viewer.opt.label)
    shown = ""
    tick = 0
    due = time.perf_counter()
    while viewer.is_running():
      # Letter keys also toggle the viewer's drawing. Put that picture back.
      viewer.opt.flags[:] = picture
      viewer.opt.frame = frame
      viewer.opt.label = label
      down: set[str] = set()
      if keys.focused():
        down = keys.poll()
        told = False
      elif not told:
        note = "click the MuJoCo window"
        print(f"\n{note}")
        told = True

      if keys.edge(down, "record") and taken is None:
        taken = []
        name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        recording = True
        note = "recording"
        print(f"\nrecording {name}")
      elif keys.edge(down, "record"):
        recording = not recording
        note = "recording" if recording else "paused"
        print("\n" + note)
      if keys.edge(down, "keep"):
        note = keep()
      if keys.edge(down, "drop") and "shift" in down:
        note = drop(False)
        seed += 1
        observation, info = env.reset([seed])
        command = observation.state[:, -1].copy()
        facing = command[0, right, 3:7].copy()
        announced = False
        note = f"layout {seed}"
        print(f"\n{note}")
      elif keys.edge(down, "drop"):
        note = drop(True)
      keys.remember(down)

      apply(command[0, right], down, period, facing)
      observation, info = env.step(hold(command, 1))
      if recording and taken is not None:
        taken.append(env.rows(0))
      if info["success"][0] and not announced:
        note = "on the tape, 9 keeps it"
        print(f"\n{note}")
        announced = True

      seconds = 0.0 if not taken else len(taken) * period
      if recording:
        headline = f"REC   {seconds:5.1f} s"
      elif taken:
        headline = f"PAUSE {seconds:5.1f} s"
      else:
        headline = "IDLE"
      path = str(OUT / f"{name}.npz") if name else str(OUT)
      picked = bool(info["labels"]["picked"][0])
      panel = "\n".join(
        (
          headline,
          f"take   {name or '-'}",
          f"file   {path}",
          f"wrote  {written or '-'}",
          f"picked {picked}    progress {float(info['progress'][0]):.0f}",
          note,
          "8 record   9 keep   Bksp drop   Shift+Bksp new",
          "Up/Down fingers    Home/End left/right",
          "Ins/Del lens up/down",
          "F8/F9 roll   F10/F11 pitch   F12/PgDn yaw",
          "6 close   7 open    numpad mirrors these",
        )
      )
      tick += 1
      if panel != shown and tick % 10 == 0:
        viewer.set_texts(
          (
            mujoco.mjtFontScale.mjFONTSCALE_150,
            mujoco.mjtGridPos.mjGRID_TOPLEFT,
            panel,
            "",
          )
        )
        shown = panel

      sync()
      viewer.sync()
      due += period
      wait = due - time.perf_counter()
      if wait > 0:
        time.sleep(wait)
      elif wait < -0.1:
        due = time.perf_counter()


if __name__ == "__main__":
  main()
