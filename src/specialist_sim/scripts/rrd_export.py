"""Turn a state-layer ``.rrd`` into one ``.mp4`` per camera and a ``.parquet`` table.

One row of the table is one video frame of ``--hand``, and every gripper in the
recording is sampled on that frame's capture row. The quaternion is ``wxyz``,
the simulator's order. A recording with one gripper keeps the columns
``x y z qw qx qy qz opening``. One with both writes ``left_*`` then ``right_*``,
eight numbers a gripper, so the two hands stay separate. ``action_*`` is that
same state at the next frame; the last frame holds still.

Every camera in the recording is its own film, ``<name>.<camera>.mp4``, with the
same frames as the table. A gripper is ``left`` or ``right``. The desktop camera
that ``sim-state-overview`` files as ``cam02`` is ``overview``.

``--recordings`` is the folder of episode ``.npz`` files. With it, each hand's
``action_*_opening`` is the commanded setpoint at the next frame, which stays
fully shut while the trigger is held. The ``opening`` column stays the finger
angle the physics reached. An episode a plan tagged with experts also gets an
``expert_id`` column, the label at each frame's capture row
(``top1_moe_act.phase``).

  uv run --extra dataset python -m specialist_sim.scripts.rrd_export \\
    ~/dataset_sim/state_s8_r100/*.rrd --out ~/dataset_export \\
    --recordings ~/recordings/NAME
"""

import argparse
import io
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from specialist_dataset import schema
from specialist_dataset.read import Recording

from specialist_sim import episode, video
from specialist_sim.gripper import HANDS

# Stored quaternion is xyzw. The simulator's hand vector stores wxyz.
WXYZ = [3, 0, 1, 2]
_PARTS = ["x", "y", "z", "qw", "qx", "qy", "qz", "opening"]
# sim-state-overview files the desktop camera here, beside the two grippers.
OVERVIEW_SLOT = "cam02"
_RANK = {"left": 0, "right": 1, "overview": 2}


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("episodes", type=Path, nargs="+")
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument(
    "--hand",
    choices=("left", "right"),
    default="right",
    help="whose frames the rows follow. every gripper in the recording is written",
  )
  parser.add_argument(
    "--recordings",
    type=Path,
    help="folder of <episode>.npz files; each hand's action opening is its setpoint",
  )
  args = parser.parse_args()
  if args.recordings is not None:
    if not args.recordings.is_dir():
      parser.error(
        f"--recordings {args.recordings} is not a folder of episode .npz files"
      )
    missing = [
      args.recordings / f"{path.stem}.npz"
      for path in args.episodes
      if not (args.recordings / f"{path.stem}.npz").is_file()
    ]
    if missing:
      shown = ", ".join(str(missing_path) for missing_path in missing[:3])
      more = f" (+{len(missing) - 3} more)" if len(missing) > 3 else ""
      parser.error(
        f"no .npz in {args.recordings} for {len(missing)} episode(s): {shown}{more}"
      )
  args.out.mkdir(parents=True, exist_ok=True)
  for path in args.episodes:
    films, table = convert(path, args.out, args.hand, args.recordings)
    print(f"{'  '.join(str(film) for film in films)}  {table}")


def convert(
  path: Path, out: Path, hand: str, recordings: Path | None = None
) -> tuple[list[Path], Path]:
  """Write each of ``path``'s cameras, and every gripper's state, under ``out``.

  ``hand`` is the clock: its frames are the rows, and each gripper is read at
  those capture rows. A lone gripper keeps the unprefixed columns. Both are
  ``left`` then ``right``.
  """
  recording_path = recordings / f"{path.stem}.npz" if recordings is not None else None
  if recording_path is not None and not recording_path.is_file():
    raise FileNotFoundError(
      f"{path} has no recording at {recording_path}; --recordings must be the "
      "folder holding <episode>.npz files (or omit it to use the next frame's "
      "state as action_opening)"
    )
  with Recording(path) as recorded:
    views = _views(recorded)
    if hand not in views:
      found = ", ".join(views) or "none"
      raise ValueError(f"{path} has no {hand} camera (found {found})")
    grippers = [name for name in HANDS if name in views]
    decoded = {name: _frames(recorded, entity) for name, entity in views.items()}
    rows = decoded[hand][1]
    states = {name: _state(recorded, name, rows) for name in grippers}
  stamps, _, images = decoded[hand]
  fps = 1.0 / float(np.median(np.diff(stamps))) if len(stamps) > 1 else 30.0
  films = []
  for name in views:
    view_stamps, _, view_images = decoded[name]
    frames = images if name == hand else _matched(stamps, view_stamps, view_images)
    film = out / f"{path.stem}.{name}.mp4"
    height, width = frames[0].shape[:2]
    with video.writer(film, width, height, fps) as write:
      for image in frames:
        write(image)
    films.append(film)
  actions = {name: np.vstack([states[name][1:], states[name][-1:]]) for name in grippers}
  if recording_path is not None:
    for name in grippers:
      actions[name][:, 7] = _commanded_opening(recording_path, name, rows)
  prefixed = len(grippers) > 1
  columns = {
    "timestamp": stamps,
    "frame_index": np.arange(len(stamps)),
    "capture_row": rows,
  }
  for name in grippers:
    prefix = f"{name}_" if prefixed else ""
    for part, value, commanded in zip(_PARTS, states[name].T, actions[name].T, strict=True):
      columns[f"{prefix}{part}"] = value
      columns[f"action_{prefix}{part}"] = commanded
  if recording_path is not None:
    expert = _expert_ids(recording_path, rows)
    if expert is not None:
      columns["expert_id"] = expert
  table = out / f"{path.stem}.parquet"
  pq.write_table(pa.table(columns), table)
  return films, table


def _views(recorded: Recording) -> dict[str, str]:
  """Camera name to the entity that holds its frames, grippers then overview."""
  found: dict[str, str] = {}
  for raw in recorded.entity_paths():
    parts = raw.strip("/").split("/")
    if len(parts) == 3 and parts[0] == "state" and parts[2] == "image":
      name, entity = parts[1], raw.strip("/")
    elif parts[0] == "camera" and parts[-1] == "video" and len(parts) >= 3:
      slot = parts[1]
      name, entity = ("overview" if slot == OVERVIEW_SLOT else slot), raw.strip("/")
    else:
      continue
    if name in found:
      raise ValueError(f"{recorded.path} has two {name} cameras")
    found[name] = entity
  return dict(sorted(found.items(), key=lambda item: (_RANK.get(item[0], 9), item[0])))


def _matched(
  stamps: np.ndarray, view_stamps: np.ndarray, images: list[np.ndarray]
) -> list[np.ndarray]:
  """``images`` lined up with ``stamps``. Equal counts stay in order; otherwise
  each stamp takes the frame with the nearest shutter."""
  if len(images) == len(stamps):
    return images
  index = np.abs(view_stamps[:, None] - stamps[None, :]).argmin(axis=0)
  return [images[int(i)] for i in index]


def _frames(
  recorded: Recording, entity: str
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
  """Shutter times, the recorded row of each frame, and the frames themselves."""
  table = recorded.series(f"/{entity}")
  times = recorded.seconds(table)
  capture = table.column(schema.selector(entity, schema.CAPTURE_ROW)).combine_chunks()
  blobs = table.column(schema.selector(entity, "EncodedImage:blob")).combine_chunks()
  stamps, rows, images = [], [], []
  for index in range(table.num_rows):
    blob = blobs[index].as_py()
    if not blob:
      continue
    while isinstance(blob[0], list):
      blob = blob[0]
    stamps.append(float(times[index]))
    rows.append(int(np.asarray(capture[index].as_py()).reshape(-1)[0]))
    images.append(_jpeg(bytes(blob)))
  if not images:
    raise ValueError(f"{recorded.path} has no frames at {entity}")
  return np.asarray(stamps), np.asarray(rows, np.int64), images


def _jpeg(blob: bytes) -> np.ndarray:
  """One JPEG as RGB, ``(height, width, 3)``."""
  with av.open(io.BytesIO(blob), format="mjpeg") as container:
    frame = next(container.decode(video=0))
  return frame.to_ndarray(format="rgb24")


def _commanded_opening(path: Path, hand: str, rows: np.ndarray) -> np.ndarray:
  """The setpoint opening at the next frame's capture row, ``(frames,)``.

  The last frame repeats its own command. A finger stalled on an object still
  reports that stalled angle as state; this is the close the trigger asked for.
  """
  opening = episode.load(path).rows.setpoint[:, HANDS.index(hand), 7]
  nxt = np.concatenate([rows[1:], rows[-1:]])
  return opening[np.clip(nxt, 0, len(opening) - 1)]


def _expert_ids(path: Path, rows: np.ndarray) -> np.ndarray | None:
  """The expert label at each frame's capture row, or ``None`` for an untagged episode."""
  if "expert_id" not in episode.load(path).meta:
    return None
  from top1_moe_act.phase import frame_labels

  return frame_labels(path, rows)


def _state(recorded: Recording, hand: str, rows: np.ndarray) -> np.ndarray:
  """The hand at ``rows``, ``(frames, 8)``: position, ``wxyz``, opening."""
  pose = schema.state_pose(hand)
  translation = recorded.values(pose, schema.POSE_TRANSLATION, 3)[1]
  quaternion = recorded.values(pose, schema.POSE_QUATERNION, 4)[1][:, WXYZ]
  opening = recorded.scalars(schema.state_opening(hand), 1)[1]
  picked = np.clip(rows, 0, len(translation) - 1)
  return np.hstack([translation[picked], quaternion[picked], opening[picked]])


if __name__ == "__main__":
  main()
