"""Test setup: make vlu (from a vla-unlearning clone) and groot_interp importable, then load that
repo's GR00T stand-ins (its tests/stubs.py: temp run dir, fake base checkpoint, empty gr00t modules).
Import first.   VLU_REPO=/path/to/vla-unlearning python tests/test_interp.py
"""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
VLU_REPO = Path(os.environ.get("VLU_REPO", ROOT.parent / "vla-unlearning")).expanduser()
if not (VLU_REPO / "vlu" / "tasks.py").is_file() or not (VLU_REPO / "tests" / "stubs.py").is_file():
    sys.exit(f"vla-unlearning not found at {VLU_REPO}: set VLU_REPO to your clone (its main branch)")

sys.path[:0] = [str(ROOT), str(VLU_REPO / "tests")]
import stubs  # noqa: E402,F401  (puts VLU_REPO on sys.path)
