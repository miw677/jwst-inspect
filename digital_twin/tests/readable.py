"""Whether a path the suite reads is reachable from the running account: a missing path and one it may not read or traverse both mean not mounted here."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# the CI principal reads published assets only, so a test that reads the group records skips there and runs in member checkouts
RECORDS = Path("/data/groups/digital_twin/records")


def _reachable(path: Path, *, directory: bool) -> bool:
    """One path of the wanted kind that this account may read, and search when it is a directory."""
    try:
        kind = path.is_dir() if directory else path.is_file()
    except PermissionError:
        return False
    return kind and os.access(path, os.R_OK | (os.X_OK if directory else 0))


def is_file(path: str | Path) -> bool:
    """A regular file this account can read; a refused lookup is a skip, not a crash."""
    return _reachable(Path(path), directory=False)


def is_dir(path: str | Path) -> bool:
    """A directory this account can read and search, under the same rule as is_file."""
    return _reachable(Path(path), directory=True)


def needs(*paths: str | Path) -> pytest.MarkDecorator:
    """Skip a test unless every path it reads, directly or through a published file that cites it, is reachable here."""
    missing = [str(p) for p in paths if not (is_file(p) or is_dir(p))]
    return pytest.mark.skipif(bool(missing), reason=f"not readable by this account: {', '.join(missing)}")


needs_records = needs(RECORDS / "runs")
