"""Top1MoEACT: DINOv2 tokens, a shared encoder with three router readouts, and
three expert decoders picked one at a time by a supervised router.

``phase`` labels a sort episode's rows from the simulator and imports no torch,
so ``pathing`` and the exports can use it from the repo's own venv. Everything
else needs torch and runs from ``.venv-lerobot``.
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
