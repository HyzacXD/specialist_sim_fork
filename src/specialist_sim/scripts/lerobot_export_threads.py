"""Pack exported episodes into one LeRobot dataset.

Each ``.parquet`` beside its camera films becomes one episode. A film is
``<name>.<camera>.mp4``; a lone ``<name>.mp4`` is the right camera. One
gripper's eight numbers, or both grippers' sixteen (``left`` then ``right``),
are ``observation.state`` and ``action`` (quaternion ``wxyz``). Each film is
``observation.images.<camera>``. LeRobot stores every episode in shared parquet
and video files, with ``meta/info.json`` beside them.

Install LeRobot in its own environment. Its pins are older than this repo's.

  uv venv .venv-lerobot --python .venv/bin/python
  uv pip install --python .venv-lerobot/bin/python 'lerobot[dataset]'
  PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.lerobot_export_threads \\
    ~/dataset_export --out ~/dataset_lerobot --gpu

``--push`` uploads that dataset to the hub afterwards. ``--repo-id`` is then
``namespace/name``, and ``--private`` makes the repository private.

``--gpu`` encodes the films as AV1 on the NVIDIA GPU (``av1_nvenc``) instead of
CPU ``libsvtav1``. The file stays AV1, ``yuv420p``, with the same keyframe
interval and the same CRF. Without ``--gpu``, encoding is unchanged.

``--rename-cameras`` stores the left film as ``observation.images.camera1`` and
the right film as ``observation.images.camera2``. An overview film keeps its
name. Gripper state columns stay ``left`` and ``right``.

An export whose tables carry ``expert_id`` (a plan tagged with experts) also
stores ``observation.expert_id``, one ``int64`` a frame, beside the state and
never inside it. Either every episode has it or none does.

This copy of ``lerobot_export`` does the same packing on several threads. Each
episode's cameras decode together, the next episode decodes while this one is
written, and the frame files are saved on a pool. ``--threads`` is that pool,
one per core when omitted. The dataset matches the other script.

With no paths, in a terminal, the script lists export folders. The folder you
pick is packed whole, every episode in it, and then it asks where to write
and whether to upload.

  PYTHONPATH=src .venv-lerobot/bin/python -m specialist_sim.scripts.lerobot_export_threads --gpu
"""

import argparse
import inspect
import os
import sys
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset

try:
  from lerobot.configs.video import LIBSVTAV1_DEFAULT_PRESET, RGBEncoderConfig
except ImportError:
  # LeRobot before encoder configs. --gpu needs them; the CPU path does not.
  LIBSVTAV1_DEFAULT_PRESET = 12
  RGBEncoderConfig = None

_PARTS = ["x", "y", "z", "qw", "qx", "qy", "qz", "opening"]
IMAGES = "observation.images"
# The training-only router label, kept out of observation.state's normalization.
EXPERT = "observation.expert_id"
_EXPERT_COLUMN = "expert_id"
# A film with no camera suffix is the one rrd_export used to write.
_LONE = "right"
_RANK = {"left": 0, "right": 1, "overview": 2}
# SmolVLA names the wrist films camera1 and camera2. Overview is unchanged.
_CAMERA_NAMES = {"left": "camera1", "right": "camera2"}
# Home directories that are never an export of episodes.
_SKIP = frozenset({"node_modules", "__pycache__", "site-packages", "snap", "miniforge3"})
_TASK = "pick up the cube"
# FFmpeg's integer values for av1_nvenc. Names: rc=vbr, preset=p7, tune=hq.
# p7 is NVENC's slowest preset, so cq can meet libsvtav1's CRF. It is not that
# encoder's preset scale; the value stored in the dataset stays libsvtav1's.
_NVENC_RC_VBR = 1
_NVENC_PRESET_P7 = 18
_NVENC_TUNE_HQ = 1


def _gpu_resolve_vcodec(self: Any) -> None:
  """Use ``av1_nvenc`` and keep the preset value libsvtav1 would record.

  The stream's codec name is ``av1``. LeRobot reads that back as libsvtav1, so
  the stored preset has to be that encoder's preset, not NVENC's.
  """
  self.vcodec = "av1_nvenc"
  if not self.detect_available_encoders(self.vcodec):
    raise ValueError("av1_nvenc is not in this ffmpeg. --gpu needs the NVIDIA AV1 encoder.")
  if self.preset is None:
    self.preset = LIBSVTAV1_DEFAULT_PRESET


def _gpu_codec_options(
  self: Any, encoder_threads: int | None = None, as_strings: bool = False
) -> dict[str, Any]:
  """NVENC options for LeRobot's AV1 settings.

  GOP 2 needs ``bf`` 0, or NVENC refuses to open: a GOP must be longer than the
  B-frame count. libsvtav1 at that GOP writes I, P, I, P. ``cq`` is the CRF.
  ``preset`` here is the hardware preset. ``self.preset`` is left for info.json.
  """
  del encoder_threads
  options: dict[str, Any] = {
    "bf": 0,
    "rc": _NVENC_RC_VBR,
    "preset": _NVENC_PRESET_P7,
    "tune": _NVENC_TUNE_HQ,
    "strict_gop": 1,
    "forced-idr": 1,
  }
  if self.g is not None:
    options["g"] = self.g
  if self.crf is not None:
    options["cq"] = self.crf
  for key, value in self.extra_options.items():
    if key not in options:
      options[key] = value
  if as_strings:
    return {key: str(value) for key, value in options.items()}
  return options


def _install_gpu_encoder() -> None:
  """A ``RGBEncoderConfig`` subclass process pools can import by name.

  Built with ``type`` so this module still loads, and still typechecks, when
  the installed LeRobot has no encoder config.
  """
  if RGBEncoderConfig is None:
    return
  encoder = type(
    "_GpuAv1Encoder",
    (RGBEncoderConfig,),
    {
      "resolve_vcodec": _gpu_resolve_vcodec,
      "get_codec_options": _gpu_codec_options,
      "__doc__": "LeRobot's AV1 settings, encoded by NVIDIA's AV1 encoder.",
    },
  )
  encoder.__module__ = __name__
  globals()["_GpuAv1Encoder"] = encoder


_install_gpu_encoder()


def _encoder_kwargs(gpu: bool) -> dict[str, Any]:
  """Encoder arguments for ``LeRobotDataset.create``. Empty keeps the CPU default."""
  if not gpu:
    return {}
  encoder = globals().get("_GpuAv1Encoder")
  if RGBEncoderConfig is None or encoder is None:
    raise RuntimeError("this lerobot has no video encoder config, so --gpu cannot select av1_nvenc")
  if "rgb_encoder" not in inspect.signature(LeRobotDataset.create).parameters:
    raise RuntimeError("this lerobot cannot take an rgb_encoder, so --gpu cannot select av1_nvenc")
  return {"rgb_encoder": encoder()}


def main() -> None:
  parser = _parser()
  args = parser.parse_args()
  threads = max(1, args.threads or os.cpu_count() or 1)
  encoder_kwargs = _encoder_kwargs(args.gpu)
  if args.gpu:
    print("video  AV1 on the GPU (av1_nvenc)")
  if args.rename_cameras:
    print("images  left as camera1, right as camera2")
  print(f"threads  {threads}")
  paths, out, task, repo_id, push, private = _resolve(parser, args)
  if out.exists():
    raise FileExistsError(f"{out} already exists")
  if not paths:
    raise FileNotFoundError("no episodes")
  with ThreadPoolExecutor(max_workers=1) as loader:
    started = loader.submit(_episode, paths[0], threads)
    first = started.result()
    coming: Future[Any] | None = None
    fps = args.fps if args.fps is not None else round(first[0])
    first_frames = _image_names(first[3], args.rename_cameras)
    cameras = list(first_frames)
    names = first[4]
    labeled = first[5] is not None
    if labeled:
      print(f"labels  {EXPERT}")
    dataset = _create(
      repo_id, fps, _features(first_frames, names, labeled), out, threads, encoder_kwargs
    )
    for index, path in enumerate(paths):
      if index == 0:
        episode = first
      else:
        if coming is None:
          raise RuntimeError(f"no decode started for {path.name}")
        episode = coming.result()
      # Decode the next episode while this one is written and encoded.
      coming = (
        loader.submit(_episode, paths[index + 1], threads) if index + 1 < len(paths) else None
      )
      rate, state, action, frames, episode_names, expert = episode
      frames = _image_names(frames, args.rename_cameras)
      if args.fps is None and round(rate) != fps:
        raise ValueError(f"{path} is {rate:.3f} fps, the first episode is {fps}")
      if list(frames) != cameras:
        raise ValueError(
          f"{path.name} has cameras {list(frames)}, the first episode has {cameras}"
        )
      if episode_names != names:
        raise ValueError(
          f"{path.name} has state {', '.join(episode_names)}, the first episode has {', '.join(names)}"
        )
      if (expert is not None) != labeled:
        has = "has" if expert is not None else "has no"
        first_has = "has" if labeled else "has no"
        raise ValueError(
          f"{path.name} {has} expert_id, and the first episode {first_has} expert_id"
        )
      for frame_index in range(len(state)):
        row = {
          "observation.state": state[frame_index],
          "action": action[frame_index],
          "task": task,
        }
        if expert is not None:
          row[EXPERT] = expert[frame_index : frame_index + 1]
        row |= {f"{IMAGES}.{name}": frames[name][frame_index] for name in cameras}
        dataset.add_frame(row)
      dataset.save_episode()
      print(f"{path.stem}  {len(state)} frames  {', '.join(cameras)}")
  dataset.finalize()
  print(f"wrote {out}  {dataset.meta.total_episodes} episodes, {dataset.meta.total_frames} frames")
  if not push:
    return
  print(f"uploading {repo_id}")
  try:
    dataset.push_to_hub(private=private)
  except Exception:
    print(f"upload failed, the dataset is still at {out}")
    raise
  print(f"https://huggingface.co/datasets/{repo_id}")


def _parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
    "data",
    type=Path,
    nargs="*",
    help="folders of paired .mp4 and .parquet files. omitted in a terminal: pick a folder",
  )
  parser.add_argument("--out", type=Path, help="new dataset directory. omitted in a terminal: ask")
  parser.add_argument("--repo-id", help="hub id namespace/name, or a local name when not uploading")
  parser.add_argument("--task", help=f"sentence stored on every frame. default: {_TASK}")
  parser.add_argument("--fps", type=int, default=None, help="default: the video rate, rounded")
  parser.add_argument(
    "--threads",
    type=int,
    default=None,
    help="worker threads for decoding and saving frames. default: one per core",
  )
  parser.add_argument(
    "--gpu",
    action="store_true",
    help="encode AV1 on the NVIDIA GPU (av1_nvenc) instead of CPU libsvtav1. same format and CRF",
  )
  parser.add_argument(
    "--rename-cameras",
    action="store_true",
    help="store the left film as observation.images.camera1 and the right as camera2",
  )
  parser.add_argument(
    "--push", action="store_true", help="upload the dataset to the Hugging Face hub after writing it"
  )
  parser.add_argument("--private", action="store_true", help="with --push, create a private repository")
  return parser


def _resolve(
  parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[list[Path], Path, str, str, bool, bool | None]:
  """Fill anything the command line left open, asking when the terminal can.

  A named folder is packed whole. With none, a terminal lists the export
  folders and the one you pick is packed the same way, every episode in it.
  """
  prompting = not args.data or args.out is None
  if prompting and not sys.stdin.isatty():
    parser.error("pass data and --out, or run in a terminal")
  folders = [Path(path) for path in args.data] if args.data else _pick_folders(_find())
  paths = _folder_episodes(folders)
  out = Path(args.out) if args.out is not None else _pick_out(_default_out(paths))
  task = args.task if args.task is not None else _ask("task", _TASK) if prompting else _TASK
  repo_id = args.repo_id
  push = bool(args.push)
  private: bool | None = True if args.private else None
  if prompting and not push:
    push = _yes("upload to the hub")
  if push and not _logged_in():
    print("not logged in to the Hugging Face hub. run: hf auth login")
    if not prompting or not _yes("write the dataset locally anyway"):
      raise SystemExit(1)
    push = False
  if push:
    if repo_id is None or not _hub_id(repo_id):
      if not prompting:
        parser.error("--push needs --repo-id namespace/name")
      repo_id = _ask_repo(out)
    if prompting and not args.private:
      private = _yes("private repo")
  elif repo_id is None:
    repo_id = "local/specialist_sim"
  if prompting:
    _confirm(paths, out, task, repo_id, push, private)
  return paths, out, task, repo_id, push, private


def _folder_episodes(folders: list[Path]) -> list[Path]:
  """Every ``.parquet`` in ``folders``, in name order. The video is checked later."""
  paths: list[Path] = []
  for folder in folders:
    found = sorted(Path(folder).glob("*.parquet"))
    if not found:
      raise FileNotFoundError(f"{folder} has no .parquet files")
    paths.extend(found)
  return paths


def _find() -> list[tuple[Path, int]]:
  """Export folders under the home directory and here, newest first.

  A folder counts when it holds a ``.parquet`` with an ``.mp4`` of the same
  name. The search is the folder itself, its children, and one level further
  where the name looks like a dataset.
  """
  found: dict[Path, int] = {}
  roots = {Path.home().resolve(), Path.cwd().resolve()}
  for root in roots:
    _scan(root, found, 0)
  ranked: list[tuple[float, Path, int]] = []
  for path, count in found.items():
    try:
      ranked.append((path.stat().st_mtime, path, count))
    except OSError:
      continue
  ranked.sort(key=lambda item: item[0], reverse=True)
  return [(path, count) for _, path, count in ranked]


def _scan(folder: Path, found: dict[Path, int], depth: int) -> None:
  count = _episode_count(folder)
  if count:
    found[folder.resolve()] = count
  if depth >= 2:
    return
  try:
    children = list(folder.iterdir())
  except OSError:
    return
  for child in children:
    if child.is_symlink() or not child.is_dir():
      continue
    if child.name.startswith(".") or child.name in _SKIP:
      continue
    if depth >= 1 and not _deeper(child.name):
      continue
    _scan(child, found, depth + 1)


def _deeper(name: str) -> bool:
  """True when a directory name is worth one more level of search."""
  text = name.lower()
  return any(word in text for word in ("dataset", "export", "lerobot", "record"))


def _episode_count(folder: Path) -> int:
  """How many paired episodes ``folder`` holds."""
  return len(_pairs(folder))


def _pairs(folder: Path) -> list[Path]:
  """``folder``'s ``.parquet`` files that have at least one camera film."""
  try:
    paths = sorted(folder.glob("*.parquet"))
  except OSError:
    return []
  return [path for path in paths if _videos(path)]


def _pick_folders(found: list[tuple[Path, int]]) -> list[Path]:
  """Ask for export folders. Every episode in each one is packed."""
  if found:
    print("dataset folders, newest first")
    width = max(len(_show(path)) for path, _ in found)
    for index, (path, count) in enumerate(found, 1):
      noun = "episode" if count == 1 else "episodes"
      print(f"  {index:2d}  {_show(path).ljust(width)}  {count} {noun}")
    print("number, several numbers, or a path. every episode in the folder is packed")
  else:
    print("no dataset folders under ~ or here. type a path")
  while True:
    picked = _folder_choice(input("folder: ").strip(), found)
    if picked is not None:
      return picked


def _folder_choice(raw: str, found: list[tuple[Path, int]]) -> list[Path] | None:
  """Folders named by ``raw``. ``None`` means ask again; a reason was printed."""
  if not raw:
    print("number, several numbers, or a path")
    return None
  parts = raw.replace(",", " ").split()
  if all(part.isdigit() for part in parts):
    indexes = [int(part) for part in parts]
    if found and all(1 <= index <= len(found) for index in indexes):
      return [found[index - 1][0] for index in indexes]
    print(f"pick a number from 1 to {len(found)}" if found else "type a path")
    return None
  path = Path(raw).expanduser()
  if _episode_count(path):
    return [path]
  print(f"{path} has no .parquet with a camera .mp4")
  return None


def _default_out(paths: list[Path]) -> Path:
  """A free sibling of the source folder for the packed dataset."""
  folders = list(dict.fromkeys(path.parent for path in paths))
  first = folders[0]
  if len(folders) == 1 and first.name.startswith("dataset_export"):
    name = "dataset_lerobot" + first.name.removeprefix("dataset_export")
  elif len(folders) == 1:
    name = f"{first.name}_lerobot"
  else:
    name = "dataset_lerobot"
  return _unused(first.parent / name)


def _unused(path: Path) -> Path:
  """``path``, or ``path_2`` and on, until one name is not taken."""
  if not path.exists():
    return path
  for index in range(2, 100):
    candidate = path.with_name(f"{path.name}_{index}")
    if not candidate.exists():
      return candidate
  return path


def _pick_out(default: Path) -> Path:
  while True:
    raw = input(f"out [{_show(default)}]: ").strip()
    path = Path(raw).expanduser() if raw else default
    if path.exists():
      print(f"{path} already exists")
      default = _unused(path)
      continue
    return path


def _ask_repo(out: Path) -> str:
  user = _hub_name()
  guess = f"{user}/{out.name}" if user else None
  while True:
    repo_id = _ask("repo-id", guess)
    if _hub_id(repo_id):
      return repo_id
    print("repo-id is namespace/name")


def _hub_id(repo_id: str) -> bool:
  """True for a hub id ``namespace/name`` that is not the local placeholder."""
  namespace, _, name = repo_id.partition("/")
  return bool(namespace and name and "/" not in name and namespace != "local")


def _logged_in() -> bool:
  try:
    from huggingface_hub import get_token
  except ImportError:
    return False
  return bool(get_token())


def _hub_name() -> str | None:
  """The logged-in hub user, or ``None`` when the name cannot be read."""
  if not _logged_in():
    return None
  try:
    from huggingface_hub import whoami
  except ImportError:
    return None
  try:
    info = whoami()
  except Exception:
    return None
  name = info.get("name") if isinstance(info, dict) else None
  return name if isinstance(name, str) and name else None


def _confirm(
  paths: list[Path],
  out: Path,
  task: str,
  repo_id: str,
  push: bool,
  private: bool | None,
) -> None:
  noun = "episode" if len(paths) == 1 else "episodes"
  folders = list(dict.fromkeys(path.parent for path in paths))
  print(f"{len(paths)} {noun}  {', '.join(_show(folder) for folder in folders)}")
  if len(paths) <= 12:
    for path in paths:
      print(f"  {path.stem}")
  print(f"out  {_show(out)}")
  print(f"task  {task}")
  if push:
    scope = "private" if private else "public"
    print(f"upload  {repo_id}  {scope}")
  else:
    print("local only")
  if not _yes("go", default=True):
    raise SystemExit(0)


def _ask(prompt: str, default: str | None = None) -> str:
  hint = f" [{default}]" if default else ""
  while True:
    raw = input(f"{prompt}{hint}: ").strip()
    if raw:
      return raw
    if default is not None:
      return default


def _yes(prompt: str, default: bool = False) -> bool:
  hint = "Y/n" if default else "y/N"
  raw = input(f"{prompt}? [{hint}] ").strip().lower()
  if not raw:
    return default
  return raw in {"y", "yes"}


def _show(path: Path) -> str:
  """``path`` with the home directory written as ``~``."""
  try:
    relative = path.expanduser().resolve().relative_to(Path.home())
  except (OSError, ValueError):
    return str(path)
  return "~" if relative == Path(".") else f"~/{relative}"


def _image_names(
  cameras: dict[str, list[np.ndarray]], rename: bool
) -> dict[str, list[np.ndarray]]:
  """``left`` and ``right`` as ``camera1`` and ``camera2`` when ``rename`` is set.

  Other films keep their names. Two films that land on one name are an error.
  """
  if not rename:
    return cameras
  named: dict[str, list[np.ndarray]] = {}
  sources: dict[str, str] = {}
  for name, frames in cameras.items():
    new = _CAMERA_NAMES.get(name, name)
    if new in named:
      raise ValueError(f"films {sources[new]} and {name} both become {new}")
    sources[new] = name
    named[new] = frames
  return named


def _features(
  cameras: dict[str, list[np.ndarray]], names: list[str], labeled: bool = False
) -> dict:
  """Feature schema: the state numbers, one video per camera, and the expert label."""
  features: dict = {
    "observation.state": {"dtype": "float32", "shape": (len(names),), "names": names},
    "action": {"dtype": "float32", "shape": (len(names),), "names": names},
  }
  if labeled:
    features[EXPERT] = {"dtype": "int64", "shape": (1,), "names": None}
  for name, frames in cameras.items():
    height, width, channels = frames[0].shape
    features[f"{IMAGES}.{name}"] = {
      "dtype": "video",
      "shape": (height, width, channels),
      "names": ["height", "width", "channels"],
    }
  return features


def _videos(path: Path) -> dict[str, Path]:
  """Camera name to the film beside the parquet ``path``.

  ``<name>.right.mp4`` is the right view. A lone ``<name>.mp4``, from an export
  that filmed one camera, is that same view.
  """
  stem = path.stem
  named = {}
  for film in sorted(path.parent.glob(f"{stem}.*.mp4")):
    camera = film.name[len(stem) + 1 : -len(".mp4")]
    if camera:
      named[camera] = film
  if named:
    return {name: named[name] for name in _ordered(named)}
  lone = path.with_suffix(".mp4")
  return {_LONE: lone} if lone.is_file() else {}


def _ordered(names: Iterable[str]) -> list[str]:
  """Grippers, then the overview, then anything else by name."""
  return sorted(names, key=lambda name: (_RANK.get(name, 9), name))


def _vector(names: list[str]) -> list[str]:
  """State columns in ``names``: one gripper's eight, or ``left`` then ``right``."""
  if "x" in names:
    return list(_PARTS)
  found = [hand for hand in ("left", "right") if f"{hand}_x" in names]
  if not found:
    raise ValueError("the parquet has no gripper state")
  return [f"{hand}_{part}" for hand in found for part in _PARTS]


_Episode = tuple[
  float, np.ndarray, np.ndarray, dict[str, list[np.ndarray]], list[str], np.ndarray | None
]


def _create(
  repo_id: str,
  fps: int,
  features: dict[str, Any],
  out: Path,
  threads: int,
  encoder_kwargs: dict[str, Any],
) -> LeRobotDataset:
  """Open the dataset. Frame files are written on ``threads`` when LeRobot allows it."""
  kwargs: dict[str, Any] = {
    "repo_id": repo_id,
    "fps": fps,
    "robot_type": "specialist",
    "root": out,
    "features": features,
    **encoder_kwargs,
  }
  if "image_writer_threads" in inspect.signature(LeRobotDataset.create).parameters:
    kwargs["image_writer_threads"] = threads
  return LeRobotDataset.create(**kwargs)


def _episode(path: Path, threads: int = 1) -> _Episode:
  """``path`` and its camera films: fps, state, action, RGB frames, state names,
  and the expert label of each frame when the table has one.

  The cameras decode at the same time. The parquet is read while they decode.
  """
  films = _videos(path)
  if not films:
    raise FileNotFoundError(f"{path} has no camera .mp4")
  schema_names = pq.read_schema(path).names
  state_names = _vector(schema_names)
  action_names = [f"action_{name}" for name in state_names]
  missing = [name for name in (*state_names, *action_names) if name not in schema_names]
  if missing:
    raise ValueError(f"{path.name} is missing {', '.join(missing)}")
  per_film = max(1, threads // len(films))
  with ThreadPoolExecutor(max_workers=len(films)) as pool:
    decoding = {name: pool.submit(_frames, film, per_film) for name, film in films.items()}
    table = pq.read_table(path, columns=[*state_names, *action_names])
    state = np.stack([table[name].to_numpy() for name in state_names], axis=1).astype(np.float32)
    action = np.stack([table[name].to_numpy() for name in action_names], axis=1).astype(np.float32)
    expert = None
    if _EXPERT_COLUMN in schema_names:
      column = pq.read_table(path, columns=[_EXPERT_COLUMN])[_EXPERT_COLUMN]
      expert = column.to_numpy().astype(np.int64)
    decoded = {name: decoding[name].result() for name in films}
  rate = 0.0
  cameras: dict[str, list[np.ndarray]] = {}
  for name, film in films.items():
    film_rate, frames = decoded[name]
    if not cameras:
      rate = film_rate
    if len(frames) != len(state):
      raise ValueError(
        f"{path.name} has {len(state)} rows and {film.name} has {len(frames)} frames"
      )
    cameras[name] = frames
  return rate, state, action, cameras, state_names, expert


def _frames(path: Path, threads: int = 1) -> tuple[float, list[np.ndarray]]:
  """Decode ``path`` to uint8 RGB frames and return its frame rate.

  ``threads`` is ffmpeg's decoder thread count. The pixels match a single thread.
  """
  frames = []
  with av.open(str(path)) as container:
    stream = container.streams.video[0]
    if threads > 1:
      stream.codec_context.thread_count = threads
      stream.codec_context.thread_type = "AUTO"
    rate = float(stream.average_rate) if stream.average_rate else 30.0
    for frame in container.decode(stream):
      frames.append(np.ascontiguousarray(frame.to_ndarray(format="rgb24")))
  if not frames:
    raise ValueError(f"{path} has no frames")
  return rate, frames


if __name__ == "__main__":
  main()
