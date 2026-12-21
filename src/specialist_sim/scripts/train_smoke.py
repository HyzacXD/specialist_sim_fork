"""Overfit a tiny net on exported episodes, as a check that the files train.

This is not ACT. Each step predicts the next gripper target, the eight
``action_*`` numbers, from that frame's picture and the eight state numbers.
A falling loss means the files load and a network can memorize them.

  uv pip install torch --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/python -m specialist_sim.scripts.train_smoke ~/dataset_export --steps 200
"""

import argparse
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

NAMES = ["x", "y", "z", "qw", "qx", "qy", "qz", "opening"]
STATE = NAMES
ACTION = [f"action_{name}" for name in NAMES]
SIZE = 64


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("data", type=Path, help="folder of paired .mp4 and .parquet files")
  parser.add_argument("--steps", type=int, default=200)
  parser.add_argument("--batch", type=int, default=16)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--out", type=Path, default=Path("smoke.pt"))
  args = parser.parse_args()

  images, state, action = load(args.data)
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  model = Net().to(device)
  opt = torch.optim.Adam(model.parameters(), lr=args.lr)
  loss_fn = nn.MSELoss()
  print(f"{len(images)} frames on {device}")

  for step in range(1, args.steps + 1):
    pick = torch.randint(len(images), (args.batch,))
    pred = model(images[pick].to(device), state[pick].to(device))
    loss = loss_fn(pred, action[pick].to(device))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step == 1 or step % 20 == 0 or step == args.steps:
      print(f"step {step:4d}  loss {loss.item():.6f}")

  args.out.parent.mkdir(parents=True, exist_ok=True)
  torch.save({"model": model.state_dict(), "names": NAMES}, args.out)
  print(f"wrote {args.out}")


class Net(nn.Module):
  """A small conv net on a 64 px frame, joined with the gripper's 8 numbers."""

  def __init__(self) -> None:
    super().__init__()
    self.conv = nn.Sequential(
      nn.Conv2d(3, 16, 5, stride=2),
      nn.ReLU(),
      nn.Conv2d(16, 32, 3, stride=2),
      nn.ReLU(),
      nn.AdaptiveAvgPool2d(4),
    )
    self.fc = nn.Sequential(nn.Linear(32 * 4 * 4 + 8, 64), nn.ReLU(), nn.Linear(64, 8))

  def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    seen = self.conv(image).flatten(1)
    return self.fc(torch.cat([seen, state], dim=1))


def load(folder: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Every frame in ``folder``, as image ``(n, 3, 64, 64)``, state and action."""
  images, state, action = [], [], []
  tables = sorted(folder.glob("*.parquet"))
  if not tables:
    raise FileNotFoundError(f"{folder} has no .parquet files")
  for table_path in tables:
    film = table_path.with_suffix(".mp4")
    if not film.exists():
      raise FileNotFoundError(film)
    table = pq.read_table(table_path)
    pose = np.stack([table[name].to_numpy() for name in STATE], axis=1)
    target = np.stack([table[name].to_numpy() for name in ACTION], axis=1)
    frames = _frames(film)
    count = min(len(frames), len(pose))
    images.append(frames[:count])
    state.append(pose[:count])
    action.append(target[:count])
  return (
    torch.from_numpy(np.concatenate(images)),
    torch.from_numpy(np.concatenate(state).astype(np.float32)),
    torch.from_numpy(np.concatenate(action).astype(np.float32)),
  )


def _frames(path: Path) -> np.ndarray:
  """``path`` decoded to ``(frames, 3, 64, 64)`` float RGB in ``[0, 1]``."""
  frames = []
  with av.open(str(path)) as container:
    for frame in container.decode(video=0):
      small = frame.reformat(width=SIZE, height=SIZE, format="rgb24")
      frames.append(small.to_ndarray(format="rgb24"))
  if not frames:
    raise ValueError(f"{path} has no frames")
  array = np.stack(frames).astype(np.float32) / 255.0
  return np.moveaxis(array, -1, 1)


if __name__ == "__main__":
  main()
