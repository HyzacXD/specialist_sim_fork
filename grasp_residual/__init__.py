"""A two-layer grasp nudge on a frozen ACT policy.

The package bridge runs first so MuJoCo can be imported from the LeRobot
environment, which does not carry it.
"""

import sys
from pathlib import Path


def bridge() -> None:
  """Put the repo venv's packages on the path when MuJoCo is not installed here."""
  try:
    import mujoco  # noqa: F401
  except ModuleNotFoundError:
    root = Path(__file__).resolve().parents[1]
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site = root / ".venv" / "lib" / version / "site-packages"
    if not site.is_dir():
      raise
    sys.path.append(str(site))
