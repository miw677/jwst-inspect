"""Test paths.

`dtlib` and `programs` are installed packages, so neither needs help. The shape checker `nbshape` lives beside
the tests rather than in the installed tree, so this directory is made importable for it alone.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
TEAM_ROOT = Path(os.environ.get("DT_TEAM_ROOT", str(TESTS_DIR.parent)))
# The historical live interface sits inside the milestone execution record; the suite guard digests it there.
HISTORICAL_INTERFACE = Path(os.environ.get("DT_HISTORICAL_INTERFACE", "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/interface"))
PROTECTED_INTERFACE = (
    HISTORICAL_INTERFACE / "downstream_smoke_records.json",
    HISTORICAL_INTERFACE / "glare_review_record.json",
)

if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
# The shared environment installs dtlib from the published group root; the suite must test the package it sits in.
sys.path.insert(0, str(TESTS_DIR.parent / "src"))


def digest_or_absent(path: Path) -> str:
    """Hash a protected interface artifact without creating it; a denied path reads as a stable sentinel."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "absent"
    except OSError:
        return "unreadable"


@pytest.fixture(scope="session", autouse=True)
def preserve_published_interface() -> None:
    """Fail the suite if any test changes the published glare or downstream records."""
    before = {str(path): digest_or_absent(path) for path in PROTECTED_INTERFACE}
    yield
    after = {str(path): digest_or_absent(path) for path in PROTECTED_INTERFACE}
    assert after == before, f"pytest changed the published interface: before={before} after={after}"
