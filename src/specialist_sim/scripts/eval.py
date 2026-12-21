"""Evaluate a LeRobot policy on a task, on the UR5 or with the grippers floating.

``observation.state`` and ``action`` are gripper poses, eight numbers
``x y z qw qx qy qz opening`` per hand. ``--hands right`` is the default: the
UR5 carries the right gripper and the left waits aside. ``--hands left`` puts
that arm on the left of the tray. ``--hands both`` puts one UR5 on each side,
just outside the tray, and starts each gripper over its own side. ``--floating``
flies the grippers instead. An 8-number policy commands the right gripper when
both are in play, and the left holds its start. A 16-number policy commands
left then right.

``--cameras`` chooses which of the checkpoint's views are real pictures.
``left`` and ``right`` are those grippers' lenses. ``overview`` is the desktop
camera ``state_overview`` traces. A camera left out is sent black, since the
checkpoint still has that input. The default sends every camera it lists.
SmolVLA stores those wrists as ``observation.images.camera1`` and ``camera2``:
``camera1`` is the left gripper and ``camera2`` is the right. A rename map in
the checkpoint still wins when it names them differently. A slot the dataset
never filmed stays out of the batch, so the policy can mask it.
A config that still says a 6-number state is ignored when the normalizer's
state is whole grippers.

Run it from the LeRobot environment. MuJoCo is borrowed from the repo's own
venv, which that environment does not carry.

  PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.eval \\
    kavin734/redblocksim_act_20261202_104519 \\
    --task sort --view --episodes 3 --time-limit 30

  PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.eval \\
    kavin734/twohandedsort_act_20261203_164338 --task sort_to_random \\
    --hands both --cameras left,right,overview --view --episodes 3 --time-limit 30

``--task`` is ``sort``, ``sort-lego``, ``sort-lego2``, ``sort_to_random``,
``sort_pile``, ``pick-place``, or ``box-tray``. ``sort-lego`` takes ``--mode drop|pile`` and ``--bricks``;
``sort-lego2`` takes ``--bricks``. ``--fps`` is the rate the checkpoint was
trained at. 30 matches the camera in the export. The wrist images are delayed
by ``--camera-latency``; leave it at 0 when the dataset pairs each frame with
the hand pose at that same frame. The overview is traced at the pose the step
ends on.

``--view`` plays seeds in the browser, one action a frame, until Stop. It
cycles ``--episodes`` seeds from ``--seed`` (0 when omitted). The page's seed
box jumps to another seed and cycles from there. The commanded gripper starts
``--gap`` above object ``--target`` (the red brick on ``sort``). ``--no-hover``
starts from the task's own hand poses instead.

``--n-action-steps`` is how many predicted actions run before the policy looks
again. Leave it out to keep the checkpoint's own count. ``--view`` still draws
one action a frame.

``--residual`` is a ``grasp_residual`` ``.pt``. The checkpoint's weights stay
as they are. An ensemble file adds an x, y and z nudge to the blended action,
and it is passed together with ``--temporal-ensemble-coeff``. An older file
adds an x, y nudge to an open-loop chunk of ``--n-action-steps 50``, and it
is passed without the ensemble.

  PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.eval \\
    ~/portable-train/outputs/train/act/twohandedsortv4/checkpoints/last/pretrained_model \\
    --task sort_to_random --hands both --floating --view \\
    --temporal-ensemble-coeff 0.01 \\
    --residual grasp_residual/runs/twohandedsortv4/residual_best.pt

  PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.eval \\
    ~/portable-train/outputs/train/act/twohandedsortv3/checkpoints/last/pretrained_model \\
    --task sort_to_random --hands both --floating --view --n-action-steps 50 \\
    --residual grasp_residual/runs/twohandedsortfine/residual_best.pt

``--temporal-ensemble-coeff`` replaces that open-loop chunk with ACT's rolling
buffer. The policy is asked every action, and each new chunk is folded into
the ones still in flight, one buffer per env. ``0.01`` is the paper's
coefficient: older actions weigh more. A checkpoint trained without
ensembling can use it. ``--n-action-steps`` stays at 1.
"""

import sys
from pathlib import Path


def _bridge_sim_packages() -> None:
  """Put the repo venv's packages on the path when MuJoCo is not installed here."""
  try:
    import mujoco  # noqa: F401
  except ModuleNotFoundError:
    root = Path(__file__).resolve().parents[3]
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site = root / ".venv" / "lib" / version / "site-packages"
    if not site.is_dir():
      raise
    # After this environment's own packages, so its torch is the one that loads.
    sys.path.append(str(site))


_bridge_sim_packages()

import argparse
import json
import tempfile
import time
from collections.abc import Sequence
from typing import Any, Literal, cast

import mujoco
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from specialist_sim import rotation
from specialist_sim.camera.lens import Lens, Mei
from specialist_sim.camera.render import Renderer
from specialist_sim.embodiment import Embodiment, Floating
from specialist_sim.env import Cfg, Clock, Env, Observation, Start, Task
from specialist_sim.eval import eval_policy, summary
from specialist_sim.gripper import HANDS, OPEN, states
from specialist_sim.handheld.server import Page
from specialist_sim.tasks.box_tray import BoxTray
from specialist_sim.tasks.pick_place import PickPlace
from specialist_sim.tasks.sort import Sort
from specialist_sim.tasks.sort_lego import SortLego
from specialist_sim.tasks.sort_lego2 import SortLego2
from specialist_sim.tasks.sort_pile import SortPile
from specialist_sim.tasks.sort_to_random import SortToRandom
from specialist_sim.ur5 import UR5, UR5Left, UR5Pair

HAND = 8
TASKS = (
  "sort",
  "sort-lego",
  "sort-lego2",
  "sort_to_random",
  "sort_pile",
  "pick-place",
  "box-tray",
)
# Corners of a box whose half-extents are 1, in the geom's own frame.
_BOX = np.array(
  [(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
)


def _allow_config_types() -> None:
  """Let LeRobot's config parser register field types on Python 3.14.

  Draccus passes each annotation to argparse as ``type``. Python 3.14 rejects
  one that is not callable, and ``dict[str, PolicyFeature] | None`` is not.
  The file is decoded afterwards, so a stand-in at registration is enough.
  """
  # Argument groups call _ActionsContainer.add_argument, not ArgumentParser's.
  container = argparse._ActionsContainer
  add_argument = container.add_argument

  def add_argument_callable_type(self: Any, *args: Any, **kwargs: Any) -> Any:
    type_func = kwargs.get("type")
    if type_func is not None and not callable(type_func):
      kwargs["type"] = str
    return add_argument(self, *args, **kwargs)

  container.add_argument = add_argument_callable_type  # type: ignore[method-assign]


def _load_policy_config(policy: str) -> PreTrainedConfig:
  """Read a checkpoint config, dropping ``state_dropout_p``/``state_dropout_prob``.

  Some ACT configs still carry those fields. This LeRobot does not accept
  them, and the checkpoint never used them at inference.
  """
  source = str(policy)
  path = Path(source)
  if path.is_dir():
    file = path / "config.json"
    if not file.is_file():
      raise FileNotFoundError(f"config.json not found in {path.resolve()}")
  else:
    from huggingface_hub import hf_hub_download

    file = Path(hf_hub_download(repo_id=source, filename="config.json"))
  with file.open() as handle:
    raw = json.load(handle)
  raw.pop("state_dropout_p", None)
  raw.pop("state_dropout_prob", None)
  with tempfile.TemporaryDirectory() as directory:
    (Path(directory) / "config.json").write_text(json.dumps(raw))
    cfg = PreTrainedConfig.from_pretrained(directory)
  # The temp directory is gone. Weights and stats still live at the checkpoint.
  cfg.pretrained_path = Path(source)
  return cfg


class _Camera:
  """One image the checkpoint reads."""

  def __init__(
    self, key: str, name: str, size: tuple[int, int], wrist: int | None, blank: bool
  ):
    self.key = key
    self.name = name
    self.size = size
    # Index into ``Observation.image`` for a gripper lens. ``None`` is the overview
    # or a camera ``--cameras`` left out.
    self.wrist = wrist
    self.blank = blank


class _Overview:
  """The desktop camera, traced the way ``state_overview`` traces it.

  The lens is the task's ``overview`` site: a 55 degree pinhole, x right, y
  down, z toward the focus, with no disc mask. A seed that recompiles the room
  builds a new tracer.
  """

  def __init__(self, size: int, supersample: int) -> None:
    self._size = size
    self._supersample = supersample
    self._generation = -1
    self._renderer: Renderer | None = None

  def frame(self, env: Env[Any]) -> np.ndarray:
    """What the overview sees in every env, ``(envs, size, size, 3)``."""
    if self._renderer is None or env.generation != self._generation:
      site = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "overview")
      if site < 0:
        raise SystemExit(
          "the policy wants observation.images.overview, and this task has no overview camera"
        )
      self._renderer = Renderer(
        env.model, [(int(site), _pinhole(), ())], self._size, self._supersample
      )
      self._generation = env.generation
    image, _body = self._renderer.render(
      env.sim.geom_xpos,
      env.sim.geom_xmat,
      env.sim.site_xpos,
      env.sim.site_xmat,
      [0],
    )
    return np.asarray(image[:, 0])


def _pinhole() -> Lens:
  """The desktop page's 55 degree view, the same lens ``state_overview`` uses."""
  fy = 0.5 / float(np.tan(np.deg2rad(55.0) / 2.0))
  return Lens(
    params=Mei(fx=fy, fy=fy, cx=0.5, cy=0.5),
    pos=(0.0, 0.0, 0.0),
    quat=(1.0, 0.0, 0.0, 0.0),
    mask_radius=None,
  )


class _RollingEnsemble:
  """ACT's temporal ensemble, one rolling buffer per env.

  Each call takes the chunk just predicted, ``(envs, chunk, dim)``, folds it
  into that env's buffer, and returns the action to run now. The weights are
  ``exp(-coeff * i)`` with ``i = 0`` the oldest prediction, the online average
  from ``ACTTemporalEnsembler``. A reset drops that env's buffer, and the next
  chunk starts it again.
  """

  def __init__(self, coeff: float, chunk_size: int) -> None:
    self._coeff = coeff
    self._chunk_size = chunk_size
    self._buffers: list[ACTTemporalEnsembler] = []

  def reset(self, env_ids: Sequence[int]) -> None:
    for env_id in env_ids:
      if 0 <= env_id < len(self._buffers):
        self._buffers[env_id].reset()

  def update(self, actions: torch.Tensor) -> torch.Tensor:
    if actions.ndim != 3 or int(actions.shape[1]) != self._chunk_size:
      raise ValueError(
        f"the policy predicted {tuple(actions.shape)}, and the ensemble wants "
        f"(envs, {self._chunk_size}, dim)"
      )
    while len(self._buffers) < int(actions.shape[0]):
      self._buffers.append(ACTTemporalEnsembler(self._coeff, self._chunk_size))
    chosen = [
      cast(torch.Tensor, self._buffers[env].update(actions[env : env + 1]))
      for env in range(int(actions.shape[0]))
    ]
    return torch.cat(chosen, dim=0)


class _Policy:
  """A LeRobot policy as this env's ``Policy``: one chunk of tag poses a call.

  With no ensemble, that chunk is drained from ``select_action`` on one
  observation. ``ensemble_coeff`` asks the model every action instead, and
  keeps a rolling temporal ensemble, one buffer per env.
  """

  def __init__(
    self,
    policy: Any,
    pre: Any,
    post: Any,
    env: Env[Any],
    cameras: Sequence[_Camera],
    state_lens: int | None,
    overview: _Overview | None,
    driven: tuple[str, ...],
    state_hands: tuple[str, ...],
    action_hands: tuple[str, ...],
    instruction: str,
    n_actions: int,
    ensemble_coeff: float | None = None,
    chunk_size: int | None = None,
  ) -> None:
    self._policy = policy
    self._pre = pre
    self._post = post
    self._env = env
    self._cameras = cameras
    self._state_lens = state_lens
    self._overview = overview
    self._driven = driven
    self._state_index = tuple(driven.index(hand) for hand in state_hands)
    self._action_index = tuple(driven.index(hand) for hand in action_hands)
    self._hold_index = tuple(
      index for index, hand in enumerate(driven) if hand not in action_hands
    )
    self._instruction = instruction
    self._n_actions = n_actions
    self._ensemble: _RollingEnsemble | None = None
    if ensemble_coeff is not None:
      if chunk_size is None or chunk_size < 1:
        raise ValueError("temporal ensemble needs the checkpoint's chunk_size")
      self._ensemble = _RollingEnsemble(ensemble_coeff, chunk_size)

  def reset(self, env_ids: Sequence[int], seeds: Sequence[int]) -> None:
    del seeds
    self._policy.reset()
    if self._ensemble is not None:
      self._ensemble.reset(env_ids)

  def predict_action_chunk(self, observation: Observation) -> np.ndarray:
    hands = _at_capture(observation, self._state_lens)
    batch = self._pre(self._batch(observation, hands))
    actions = []
    with torch.inference_mode():
      if self._ensemble is None:
        for _ in range(self._n_actions):
          action = self._post(self._policy.select_action(batch))
          actions.append(np.asarray(action.detach().cpu(), np.float64))
      else:
        # A fresh chunk every action. The buffer blends it with the chunks
        # still in flight, then the postprocessor unnormalizes that one pose.
        chunk = self._policy.predict_action_chunk(batch)
        action = self._post(self._ensemble.update(chunk))
        actions.append(np.asarray(action.detach().cpu(), np.float64))
    flat = np.stack(actions, axis=0)
    if flat.ndim == 2:
      flat = flat[:, None, :]
    # select_action queues one step at a time, so the stack is (n, envs, numbers).
    # The env wants (envs, n, driven, 8). A hand the policy does not command holds
    # the pose it was read at.
    width = HAND * len(self._action_index)
    if flat.shape[-1] != width:
      raise ValueError(
        f"the policy's action is {flat.shape[-1]} numbers, and the commanded "
        f"grippers take {width}"
      )
    commanded = flat.reshape(*flat.shape[:-1], len(self._action_index), HAND)
    full = np.empty((*flat.shape[:-1], len(self._driven), HAND))
    full[..., self._action_index, :] = commanded
    if self._hold_index:
      full[..., self._hold_index, :] = hands[None, :, self._hold_index, :]
    return np.swapaxes(full, 0, 1)

  def _batch(
    self, observation: Observation, hands: np.ndarray
  ) -> dict[str, torch.Tensor | list[str]]:
    state = hands[:, self._state_index].reshape(len(hands), -1)
    batch: dict[str, torch.Tensor | list[str]] = {
      "observation.state": torch.from_numpy(np.ascontiguousarray(state, np.float32)),
      "task": [self._instruction] * len(state),
    }
    for camera in self._cameras:
      if camera.blank:
        height, width = camera.size
        batch[camera.key] = torch.zeros((len(state), 3, height, width))
      elif camera.wrist is not None:
        batch[camera.key] = _picture(observation.image[:, camera.wrist], camera.size)
      else:
        assert self._overview is not None
        batch[camera.key] = _picture(self._overview.frame(self._env), camera.size)
    return batch


def _with_residual(
  policy: Any,
  pre: Any,
  post: Any,
  env: Env[Any],
  cameras: Sequence[_Camera],
  state_lens: int | None,
  overview: _Overview | None,
  driven: tuple[str, ...],
  state_hands: tuple[str, ...],
  action_hands: tuple[str, ...],
  instruction: str,
  path: Path,
  ensemble_coeff: float | None,
  chunk_size: int | None,
) -> Any:
  """The same policy, with a grasp residual on the action it executes."""
  from grasp_residual.model import ChunkResidual, GraspResidual
  from grasp_residual.wrap import CorrectedPolicy

  saved = torch.load(path, map_location="cpu", weights_only=False)
  if not isinstance(saved, dict) or "state_dict" not in saved:
    raise SystemExit(f"--residual {path} has no state_dict")
  state = saved["state_dict"]
  if not isinstance(state, dict) or "hidden.weight" not in state:
    raise SystemExit(f"--residual {path} has no residual weights")
  if "hidden2.weight" in state:
    if ensemble_coeff is None:
      raise SystemExit(
        "--residual nudges the ensembled action, so pass --temporal-ensemble-coeff"
      )
    hidden_weight = state["hidden.weight"]
    hidden2_weight = state["hidden2.weight"]
    residual = GraspResidual(
      hidden=int(hidden_weight.shape[0]),
      hidden2=int(hidden2_weight.shape[0]),
      limit=float(saved.get("limit_m", 0.02)),
      limit_z=float(saved.get("limit_z_m", 0.04)),
      limit_yaw=float(saved.get("limit_yaw_rad", np.pi / 2)),
    )
    outputs = state.get("out.weight")
    shape = getattr(outputs, "shape", None)
    width = 0 if shape is None else int(shape[0])
    if width != 8:
      raise SystemExit(
        f"--residual {path} writes {width} numbers, and this "
        "residual writes 8: x, y, z and yaw for each gripper"
      )
  else:
    if ensemble_coeff is not None:
      raise SystemExit(
        "--residual nudges an open-loop chunk, so leave --temporal-ensemble-coeff unset"
      )
    hidden_weight = state["hidden.weight"]
    residual = ChunkResidual(
      hidden=int(hidden_weight.shape[0]),
      limit=float(saved.get("limit_m", 0.02)),
    )
  residual.load_state_dict(state)
  residual.eval()
  return CorrectedPolicy(
    policy,
    pre,
    post,
    env,
    cameras,
    state_lens,
    overview,
    driven,
    state_hands,
    action_hands,
    instruction,
    residual,
    ensemble_coeff=ensemble_coeff,
    chunk_size=chunk_size,
  )


def _picture(image: np.ndarray, size: tuple[int, int]) -> torch.Tensor:
  """``(envs, size, size, 3)`` uint8 as a channel-first float image in ``[0, 1]``."""
  picture = torch.from_numpy(np.ascontiguousarray(image)).permute(0, 3, 1, 2)
  picture = picture.to(torch.float32) / 255.0
  height, width = size
  if picture.shape[-2:] != (height, width):
    picture = torch.nn.functional.interpolate(
      picture, size=(height, width), mode="bilinear", align_corners=False
    )
  return picture


def _at_capture(observation: Observation, lens: int | None) -> np.ndarray:
  """The driven hands at the row ``lens`` was filed under, ``(envs, driven, 8)``.

  The export files a hand on its camera's frames, so ``lens`` is the right wrist
  when that camera is shown. With no wrist camera, the hands are read at the
  last row of the step.
  """
  if lens is None:
    picked = observation.state[:, -1]
    return np.asarray(cast(Any, picked), dtype=np.float64)
  rows = observation.row
  capture = observation.capture_row[:, lens]
  nearest = np.argmin(np.abs(rows - capture[:, None]), axis=1)
  picked = observation.state[np.arange(len(nearest)), nearest]
  return np.asarray(cast(Any, picked), dtype=np.float64)


def _clock(fps: float, n_actions: int) -> Clock:
  """Actions at ``fps``, and a control step that executes ``n_actions`` of them."""
  product = 1200.0 / fps
  per_action = 1
  while (
    per_action <= 24 and abs(product / per_action - round(product / per_action)) > 1e-6
  ):
    per_action += 1
  per_row = int(round(product / per_action))
  if abs(per_row * per_action - product) > 1e-4:
    raise SystemExit(f"{fps} Hz is not a whole number of the 1200 Hz physics steps")
  return Clock(per_row=per_row, per_action=per_action, per_step=per_action * n_actions)


def _parse_cameras(cameras: str | None, image_key: str | None) -> list[str] | None:
  """Camera names from ``--cameras`` or the single ``--image-key``. ``None``
  means every camera the checkpoint lists."""
  if cameras is None and image_key is None:
    return None
  if cameras is not None and image_key is not None:
    raise SystemExit("pass --cameras or --image-key, not both")
  raw = cameras if cameras is not None else image_key
  assert raw is not None
  names = [part.strip() for part in raw.replace(" ", ",").split(",") if part.strip()]
  if not names:
    raise SystemExit("--cameras names at least one of left, right, overview")
  cleaned = []
  for name in names:
    short = name.split(".")[-1]
    if short not in (*HANDS, "overview"):
      raise SystemExit(f"{name} is not one of left, right, overview")
    if short not in cleaned:
      cleaned.append(short)
  return cleaned


def _rename_map(processor: Any) -> dict[str, str]:
  """Dataset key to policy key, from the checkpoint's rename step."""
  for step in getattr(processor, "steps", ()):
    rename = getattr(step, "rename_map", None)
    if isinstance(rename, dict) and rename:
      return {str(source): str(dest) for source, dest in rename.items()}
  return {}


# Wrist films exported as camera1 and camera2, when the checkpoint has no rename map.
_WRIST_NAMES = {"camera1": "left", "camera2": "right"}


def _sim_name(key: str, rename: dict[str, str]) -> str:
  """The gripper or overview a policy image key is a picture of.

  ``observation.images.right`` is the right wrist. ``camera1`` is the left
  wrist and ``camera2`` is the right, unless the checkpoint's rename map
  points that key somewhere else.
  """
  suffix = key.split(".")[-1]
  if suffix in (*HANDS, "overview"):
    return suffix
  for source, dest in rename.items():
    sim = source.split(".")[-1]
    if sim not in (*HANDS, "overview"):
      continue
    if dest == key or dest.split(".")[-1] == suffix:
      return sim
  return _WRIST_NAMES.get(suffix, suffix)


def _stat_dim(processor: Any, key: str) -> int | None:
  """Length of a vector the checkpoint normalized, when that length is saved."""
  for step in getattr(processor, "steps", ()):
    holders = (getattr(step, "stats", None), getattr(step, "_tensor_stats", None))
    for holder in holders:
      if not isinstance(holder, dict):
        continue
      block = holder.get(key)
      if not isinstance(block, dict):
        continue
      shape = getattr(block.get("mean"), "shape", None)
      if shape is not None and len(shape) == 1 and int(shape[0]) > 0:
        return int(shape[0])
  return None


def _vector_dim(processor: Any, key: str, fallback: int) -> int:
  """The gripper vector width. The config wins when it is whole grippers.

  SmolVLA's saved config can still say the base model's 6-number state after
  a fine-tune on 16-number gripper poses. The normalizer's mean is the width
  training actually used.
  """
  width = _stat_dim(processor, key)
  if fallback % HAND == 0 or width is None or width % HAND != 0:
    return fallback
  return width


def _cameras(
  policy_cfg: PreTrainedConfig,
  selected: list[str] | None,
  rename: dict[str, str] | None = None,
) -> tuple[list[_Camera], tuple[str, ...], int | None]:
  """Every image the checkpoint reads, the wrist lenses to render, and which
  of those the hand state is read at.

  ``selected`` keeps those cameras as pictures. The rest are still handed to
  the policy, black, because ACT indexes every image feature. A key that is
  not a gripper lens or the overview, even after the rename map, is a slot
  the dataset never filmed. It stays out of the batch: SmolVLA masks a
  missing view, and a black tensor would count as a real picture.
  """
  features = policy_cfg.image_features
  if not features:
    raise SystemExit(f"{policy_cfg.type} has no image input")
  known: list[str] = []
  wrists: list[str] = []
  pending: list[tuple[str, str, tuple[int, int], bool]] = []
  for name in features:
    channels, height, width = features[name].shape
    if channels not in (1, 3):
      raise SystemExit(
        f"{name} has shape {features[name].shape}, expected channel-first"
      )
    camera = _sim_name(name, rename or {})
    if camera not in (*HANDS, "overview"):
      continue
    if camera not in known:
      known.append(camera)
    live = selected is None or camera in selected
    if live and camera in HANDS:
      wrists.append(camera)
    pending.append((name, camera, (int(height), int(width)), live))
  if not pending:
    raise SystemExit(
      f"none of {', '.join(features)} is a left, right, or overview camera"
    )
  if selected is not None:
    missing = [name for name in selected if name not in known]
    if missing:
      raise SystemExit(f"{', '.join(missing)} is not one of {', '.join(known)}")
  located = {hand: index for index, hand in enumerate(wrists)}
  cameras = [
    _Camera(
      name,
      camera,
      size,
      located[camera] if live and camera in HANDS else None,
      not live,
    )
    for name, camera, size, live in pending
  ]
  state_lens = located["right"] if "right" in located else (0 if wrists else None)
  return cameras, tuple(wrists), state_lens


def _camera_label(camera: _Camera) -> str:
  """``left`` when the checkpoint already calls it that, else ``left (camera1)``."""
  suffix = camera.key.split(".")[-1]
  if suffix == camera.name:
    return camera.name
  return f"{camera.name} ({suffix})"


def _vector_hands(dim: int, driven: tuple[str, ...], kind: str) -> tuple[str, ...]:
  """Which driven grippers a policy vector of ``dim`` numbers covers.

  The whole rig when the vector has every gripper, and the right gripper when
  both are in play and the vector is one hand. A left-only rig stays the left.
  """
  if dim % HAND != 0:
    raise SystemExit(f"the policy's {kind} is {dim} numbers, and a gripper is {HAND}")
  count = dim // HAND
  if count == len(driven):
    return driven
  if count == 1 and len(driven) > 1:
    return ("right",) if "right" in driven else driven[:1]
  raise SystemExit(
    f"the policy's {kind} is {count} grippers, and --hands names {len(driven)}"
  )


def _build_task(name: str, mode: str | None, bricks: int | None) -> Task:
  """The named task. ``mode`` and ``bricks`` are the sorting desk's layout flags."""
  if bricks is not None and bricks < 1:
    raise SystemExit("--bricks starts at 1")
  if name in ("sort", "sort_to_random", "sort_pile", "pick-place", "box-tray") and (
    mode is not None or bricks is not None
  ):
    raise SystemExit(f"--mode and --bricks belong to sort-lego, and {name} has neither")
  if name == "sort-lego2" and mode is not None:
    raise SystemExit(
      "sort-lego2 draws its own layout, so it takes --bricks and not --mode"
    )
  if name == "sort":
    return Sort()
  if name == "sort_to_random":
    return SortToRandom()
  if name == "sort_pile":
    return SortPile()
  if name == "pick-place":
    return PickPlace()
  if name == "box-tray":
    return BoxTray()
  if name == "sort-lego":
    return _sort_lego(mode, bricks)
  if name == "sort-lego2":
    return SortLego2() if bricks is None else SortLego2(bricks=bricks)
  raise SystemExit(f"unknown task {name}. choose {', '.join(TASKS)}")


def _sort_lego(mode: str | None, bricks: int | None) -> SortLego:
  laid: Literal["drop", "pile"] = "pile" if mode == "pile" else "drop"
  if mode is None and bricks is None:
    return SortLego()
  if bricks is None:
    return SortLego(mode=laid)
  if mode is None:
    return SortLego(bricks=bricks)
  return SortLego(mode=laid, bricks=bricks)


def _branches(task: Task) -> bool:
  """Whether a seed rebuilds the room, which the batch can do for one env only."""
  return type(task).branch is not Task.branch


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
    "policy", type=Path, help="a LeRobot checkpoint directory, or a hub repo id"
  )
  parser.add_argument("--task", choices=TASKS, default="sort")
  parser.add_argument(
    "--mode",
    choices=("drop", "pile"),
    default=None,
    help="sort-lego's tray layout. drop is its default",
  )
  parser.add_argument(
    "--bricks",
    type=int,
    default=None,
    help="bricks sort-lego or sort-lego2 starts on the tray. the default draws 1 to 8",
  )
  parser.add_argument(
    "--episodes",
    type=int,
    default=10,
    help="how many seeds, from 0, or from --seed in the viewer",
  )
  parser.add_argument(
    "--seed",
    type=int,
    default=None,
    help="with --view, open this seed. the page's seed box can change it",
  )
  parser.add_argument("--time-limit", type=float, default=60.0)
  parser.add_argument(
    "--fps", type=float, default=30.0, help="the rate the policy was trained at"
  )
  parser.add_argument(
    "--n-action-steps",
    type=int,
    default=None,
    help="actions the policy runs before it looks again. "
    "default: the checkpoint's n_action_steps",
  )
  parser.add_argument(
    "--residual",
    type=Path,
    default=None,
    help="grasp residual .pt. an ensemble file nudges x, y and z of the blended "
    "action and is passed with --temporal-ensemble-coeff. an older file nudges "
    "x, y on an open-loop chunk",
  )
  parser.add_argument(
    "--temporal-ensemble-coeff",
    type=float,
    default=None,
    help="replace open-loop chunk stepping with ACT's rolling ensemble. "
    "the policy is queried every action and overlapping chunks are averaged "
    "with this coefficient. 0.01 is the ACT paper's value. an ACT checkpoint, "
    "and --n-action-steps stays at 1",
  )
  parser.add_argument("--num-envs", type=int, default=1)
  parser.add_argument(
    "--cameras",
    default=None,
    help="cameras to show the policy, comma-separated: left, right, overview. "
    "default: every camera the checkpoint has. one left out is sent black",
  )
  parser.add_argument(
    "--hands",
    choices=("right", "left", "both"),
    default="right",
    help="grippers in play. right rides the UR5 in front of the desk. left or "
    "both put a UR5 just outside that side of the tray, and both starts each "
    "gripper over its side. --floating flies them instead",
  )
  parser.add_argument(
    "--image-key",
    default=None,
    help="one camera, the same as --cameras with a single name",
  )
  parser.add_argument(
    "--image-size", type=int, default=None, help="render size; default: the policy's"
  )
  parser.add_argument("--supersample", type=int, default=2)
  parser.add_argument(
    "--camera-latency",
    type=float,
    default=0.0,
    help="seconds the wrist frame lags the hand state. 0 matches a synced export",
  )
  parser.add_argument("--instruction", default="pick up the red block")
  parser.add_argument("--device", default=None)
  parser.add_argument(
    "--out", type=Path, default=None, help="where to write the summary json"
  )
  parser.add_argument(
    "--view",
    action="store_true",
    help="play the rollout in a browser. Pause, Reset, Next, Stop, and a seed box",
  )
  parser.add_argument("--port", type=int, default=8013)
  parser.add_argument(
    "--floating",
    action="store_true",
    help="fly the grippers with no arm. leave this off to keep the UR5",
  )
  parser.add_argument(
    "--no-hover",
    action="store_true",
    help="with --view, start from the task's own hand pose",
  )
  parser.add_argument(
    "--target",
    type=int,
    default=0,
    help="object to hover over, in body order. 0 is the red brick on sort, the cube on pick-place",
  )
  parser.add_argument(
    "--gap",
    type=float,
    default=0.08,
    help="with --view, clearance from the object's top to the gripper's lowest point",
  )
  args = parser.parse_args()
  if args.episodes < 1 or args.num_envs < 1:
    raise SystemExit("--episodes and --num-envs start at 1")
  if args.seed is not None and args.seed < 0:
    raise SystemExit("--seed starts at 0")
  if args.seed is not None and not args.view:
    raise SystemExit("--seed is for --view")
  if args.gap < 0:
    raise SystemExit("--gap is a clearance, so it stays at 0 or more")

  task = _build_task(args.task, args.mode, args.bricks)
  viewing = args.view
  if not viewing and args.num_envs > 1 and _branches(task):
    raise SystemExit(
      f"{args.task} rebuilds the room for each seed, so --num-envs stays at 1"
    )

  device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
  _allow_config_types()
  cfg = _load_policy_config(args.policy)
  cfg.device = device
  ensemble = args.temporal_ensemble_coeff
  ensemble_chunk: int | None = None
  if ensemble is not None:
    if not np.isfinite(ensemble):
      raise SystemExit("--temporal-ensemble-coeff is a finite number")
    if cfg.type != "act":
      raise SystemExit("--temporal-ensemble-coeff is for an ACT checkpoint")
    if args.n_action_steps not in (None, 1):
      raise SystemExit(
        "--n-action-steps stays at 1 when --temporal-ensemble-coeff is set"
      )
    chunk_size = getattr(cfg, "chunk_size", None)
    if (
      not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1
    ):
      raise SystemExit("this checkpoint has no action chunk to ensemble")
    ensemble_chunk = chunk_size
  if args.n_action_steps is not None:
    if args.n_action_steps < 1:
      raise SystemExit("--n-action-steps starts at 1")
    chunk = getattr(cfg, "chunk_size", None)
    if chunk is not None and args.n_action_steps > int(chunk):
      raise SystemExit(
        f"--n-action-steps is {args.n_action_steps}, and this checkpoint predicts {int(chunk)}"
      )
    if (
      getattr(cfg, "temporal_ensemble_coeff", None) is not None
      and args.n_action_steps > 1
    ):
      raise SystemExit(
        "--n-action-steps stays at 1 when the checkpoint ensembles actions"
      )
    cfg.n_action_steps = args.n_action_steps
  policy = get_policy_class(cfg.type).from_pretrained(args.policy, config=cfg)
  pre, post = make_pre_post_processors(
    policy_cfg=cfg,
    pretrained_path=str(args.policy),
    preprocessor_overrides={"device_processor": {"device": device}},
    postprocessor_overrides={"device_processor": {"device": "cpu"}},
  )
  cameras, image_hands, state_lens = _cameras(
    cfg, _parse_cameras(args.cameras, args.image_key), _rename_map(pre)
  )
  driven = HANDS if args.hands == "both" else (args.hands,)
  state_dim = _vector_dim(
    pre,
    "observation.state",
    int(cfg.robot_state_feature.shape[0])
    if cfg.robot_state_feature is not None
    else HAND,
  )
  action_dim = _vector_dim(
    post,
    "action",
    int(cfg.action_feature.shape[0]) if cfg.action_feature is not None else HAND,
  )
  state_hands = _vector_hands(state_dim, driven, "state")
  action_hands = _vector_hands(action_dim, driven, "action")
  if args.residual is not None:
    if action_dim != HAND * 2:
      raise SystemExit(
        f"--residual nudges both grippers, and this checkpoint acts with {action_dim} numbers"
      )
    if not viewing and args.num_envs != 1:
      raise SystemExit("--residual plays one env")
    if not args.residual.is_file():
      raise SystemExit(f"--residual {args.residual} is not a file")
  # The ensemble is one action per observation. --view already steps that way.
  # Either residual was trained one action a step.
  n_actions = (
    1
    if viewing or ensemble is not None or args.residual is not None
    else int(getattr(cfg, "n_action_steps", 1))
  )
  clock = _clock(args.fps, n_actions)
  height, width = cameras[0].size
  render = args.image_size or (height if height == width else max(height, width))
  embodiment: type[Embodiment]
  if args.floating:
    embodiment = Floating
  elif args.hands == "both":
    embodiment = UR5Pair
  elif args.hands == "left":
    embodiment = UR5Left
  else:
    embodiment = UR5
  env = Env(
    task,
    Cfg(
      clock=clock,
      embodiment=embodiment,
      driven=driven,
      image_hands=image_hands or ("right",),
      image_size=render,
      supersample=args.supersample,
      camera_latency=args.camera_latency,
      autoreset=False,
    ),
    num_envs=1 if viewing else args.num_envs,
  )
  overview = (
    _Overview(render, args.supersample)
    if any(camera.name == "overview" and not camera.blank for camera in cameras)
    else None
  )
  if args.residual is not None:
    wrapped = _with_residual(
      policy,
      pre,
      post,
      env,
      cameras,
      state_lens,
      overview,
      driven,
      state_hands,
      action_hands,
      args.instruction,
      args.residual,
      ensemble,
      ensemble_chunk,
    )
  else:
    wrapped = _Policy(
      policy,
      pre,
      post,
      env,
      cameras,
      state_lens,
      overview,
      driven,
      state_hands,
      action_hands,
      args.instruction,
      n_actions,
      ensemble_coeff=ensemble,
      chunk_size=ensemble_chunk,
    )
  shown = [_camera_label(camera) for camera in cameras if not camera.blank]
  blank = [_camera_label(camera) for camera in cameras if camera.blank]
  listed = ", ".join(shown) + (f"  blank {', '.join(blank)}" if blank else "")
  rig = "floating" if args.floating else "ur5"
  print(f"{args.task} on {rig}  hands {', '.join(driven)}  cameras {listed}")
  if ensemble is not None:
    print(f"temporal ensemble {ensemble:g}  one action a step")
  if args.residual is not None:
    where = (
      f"on the ensembled action {ensemble:g}"
      if ensemble is not None
      else f"queue {int(getattr(cfg, 'n_action_steps', 1))}"
    )
    print(f"residual {args.residual}  {where}")
  if viewing:
    _view(
      env,
      wrapped,
      args.episodes,
      0 if args.seed is None else args.seed,
      args.time_limit,
      args.port,
      args.task,
      hover=not args.no_hover,
      target=args.target,
      gap=args.gap,
      hover_hand="right" if "right" in driven else driven[0],
    )
    return
  seeds = range(args.episodes)
  outcomes = eval_policy(env, wrapped, seeds, args.time_limit)
  report = summary(outcomes, env, args.time_limit)
  for outcome in outcomes:
    print(
      f"seed {outcome.seed:4d}  success {int(outcome.success)}  "
      f"progress {outcome.progress:.2f}  time {outcome.time:.1f}s  "
      f"unstable {int(outcome.unstable)}"
    )
  print(
    f"success {report['success_rate']:.3f}  progress {report['progress']:.3f}  "
    f"unstable {report['unstable_rate']:.3f}  "
    f"time_to_success {report['time_to_success']:.1f}s  "
    f"tracking {report['tracking_error'] * 1000:.1f} mm"
  )
  if args.out is not None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=_json))
    print(f"wrote {args.out}")


def _geom_top(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> float:
  """World z of the highest point of one geom."""
  pos = data.geom_xpos[geom]
  mat = data.geom_xmat[geom].reshape(3, 3)
  size = model.geom_size[geom]
  kind = int(model.geom_type[geom])
  if kind == mujoco.mjtGeom.mjGEOM_BOX:
    return float((pos + (_BOX * size) @ mat.T)[:, 2].max())
  if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
    return float(pos[2] + size[0])
  if kind == mujoco.mjtGeom.mjGEOM_MESH:
    mesh = int(model.geom_dataid[geom])
    adr = int(model.mesh_vertadr[mesh])
    count = int(model.mesh_vertnum[mesh])
    if count:
      verts = model.mesh_vert[adr : adr + count]
      return float((pos + verts @ mat.T)[:, 2].max())
  return float(pos[2] + model.geom_rbound[geom])


def _object_top(env: Env[Any], index: int) -> float:
  """The highest point of object ``index`` after the last reset, in meters."""
  data = mujoco.MjData(env.model)
  data.qpos[:] = env.sim.qpos[0]
  mujoco.mj_forward(env.model, data)
  body = int(env._object_bodies[index])
  geoms = np.flatnonzero(env.model.body_rootid[env.model.geom_bodyid] == body)
  if len(geoms) == 0:
    return float(data.xpos[body, 2])
  return max(_geom_top(env.model, data, int(geom)) for geom in geoms)


def _above(env: Env[Any], seed: int, index: int, gap: float, hand: str) -> Start:
  """``hand`` over object ``index``, fingers down, jaws open.

  ``gap`` is the clearance from the object's top to the lowest point of the
  gripper. The other hands keep the pose the reset laid: a driven gripper over
  its side of the tray, an undriven one aside.
  """
  n_objects = len(env._object_bodies)
  if index < 0 or index >= n_objects:
    raise SystemExit(f"--target {index} is outside this task's {n_objects} objects")
  env.reset([seed])
  top = _object_top(env, index)
  center = env.objects().poses[0, index]
  down = rotation.pointing(np.array([0.0, 0.0, -1.0]))
  hands = np.array(states(env.hands, env.sim.qpos, env.sim.xpos, env.sim.xquat)[0])
  hands[HANDS.index(hand)] = np.array([center[0], center[1], top + 0.30, *down, OPEN])
  laid = env.objects().laid[0].copy()
  env.reset([seed], start=Start(hands, laid))
  fingers = [
    i
    for i in range(env.model.nbody)
    if env.model.body(i).name.startswith(f"{hand}_gripper")
    and "finger" in env.model.body(i).name
  ]
  if not fingers:
    raise SystemExit(f"the {hand} gripper has no finger bodies to measure")
  geoms = np.flatnonzero(np.isin(env.model.geom_bodyid, fingers))
  lowest = float(env.sim.geom_xpos[0, geoms, 2].min())
  hands[HANDS.index(hand), 2] -= lowest - (top + gap)
  return Start(hands, laid)


def _seed_command(command: str) -> int | None:
  """The seed a ``seed:<int>`` command names, or None when the text is not one."""
  text = command.removeprefix("seed:")
  if not text.isdigit():
    return None
  return int(text)


def _view(
  env: Env[Any],
  policy: _Policy,
  episodes: int,
  first_seed: int,
  time_limit: float,
  port: int,
  task_name: str,
  hover: bool,
  target: int,
  gap: float,
  hover_hand: str,
) -> None:
  """Play ``episodes`` seeds from ``first_seed`` in the browser, one action a
  frame, until Stop. The page's seed box jumps to a seed and continues from it."""
  anchor = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
  green, amber = "rgba(25, 135, 60, 0.9)", "rgba(200, 120, 0, 0.9)"
  data = mujoco.MjData(env.model)
  scene_gen = -1
  page: Page | None = None

  def open_episode(seed: int) -> Observation:
    start = _above(env, seed, target, gap, hover_hand) if hover else None
    observation, _ = env.reset(seed=[seed], start=start)
    policy.reset(env_ids=[0], seeds=[seed])
    return observation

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

  seed = first_seed
  cycle = first_seed
  observation = open_episode(seed)
  paint()
  page = Page(
    env.model, data.geom_xpos, data.geom_xmat, env.task.focus, port, None, None
  )
  step_dt = env.cfg.clock.step_dt
  limit = max(1, round(time_limit / step_dt))
  steps, paused, stopped = 0, False, False

  def restart(chosen: int) -> None:
    nonlocal observation, seed, steps
    seed = chosen
    observation = open_episode(seed)
    steps = 0

  def advance() -> None:
    nxt = seed + 1
    restart(cycle if nxt >= cycle + episodes else nxt)

  print(f"open http://localhost:{port}")
  due = time.perf_counter()
  while not stopped:
    for command in page.poll().commands:
      print(f"command {command}", flush=True)
      if command == "pause":
        paused = not paused
      elif command == "reset":
        restart(seed)
      elif command == "next":
        advance()
      elif command == "stop":
        stopped = True
      elif command.startswith("seed:"):
        chosen = _seed_command(command)
        if chosen is None:
          continue
        cycle = chosen
        restart(chosen)
    if not paused and not stopped:
      action = policy.predict_action_chunk(observation)
      observation, info = env.step(action)
      steps += 1
      if bool(info["done"][0]) or steps >= limit:
        advance()
        print(f"seed {seed}")
    paint()
    detail = f"{task_name}   seed {seed}   {steps * step_dt:.1f}s"
    extra = getattr(policy, "status", None)
    if extra is not None:
      detail += "\n" + extra(0)
    page.show(
      data.geom_xpos,
      data.geom_xmat,
      anchor,
      {
        "headline": "Paused" if paused else "Playing",
        "color": amber if paused else green,
        "detail": detail,
        "buttons": "",
        "progress": steps / limit,
        "ended": 0,
        "controls": [
          {"name": "seed", "label": "seed", "input": "number", "value": seed},
          {"name": "pause", "label": "Play" if paused else "Pause"},
          {"name": "reset", "label": "Reset"},
          {"name": "next", "label": "Next"},
          {"name": "stop", "label": "Stop"},
        ],
      },
    )
    due += step_dt
    wait = due - time.perf_counter()
    if wait > 0:
      time.sleep(wait)
  print("stopped")


def _json(value: object) -> object:
  if isinstance(value, np.ndarray):
    return value.tolist()
  if isinstance(value, np.generic):
    return value.item()
  raise TypeError(type(value).__name__)


if __name__ == "__main__":
  main()
