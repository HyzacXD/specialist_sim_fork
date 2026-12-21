"""Point imports at this checkout's src and editor, ahead of any installed copy."""

import sys
from pathlib import Path

EDITOR = Path(__file__).resolve().parents[1]
for path in (EDITOR, EDITOR.parent / "src", EDITOR.parent / "tests"):
  if str(path) not in sys.path:
    sys.path.insert(0, str(path))
