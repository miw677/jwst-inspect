"""Test paths.

`dtlib` and `programs` are installed packages, so neither needs help. The shape checker `nbshape` lives beside
the tests rather than in the installed tree, so this directory is made importable for it alone.
"""

from __future__ import annotations

import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent

if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
