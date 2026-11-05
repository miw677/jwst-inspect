"""Private scratch roots: new work goes to the configured scratch area, and work written to an earlier one stays where it was found."""

from __future__ import annotations

import getpass
import os
import re
from pathlib import Path

# /data/scratch shares a nearly full pool with the team trees, so new work defaults to scratch2 on its own pool
SCRATCH_DEFAULT = "/data/scratch2"
# earlier attempts, caches and environments stay readable in the first scratch area
LEGACY_SCRATCH = "/data/scratch"
# both scratch parents, for patterns that recognise a member's private folder
PARENT_PATTERN = r"data/scratch2?"
PRIVATE_PREFIX = re.compile(r"^/data/scratch2?/")


def scratch_parent() -> Path:
    """Scratch area new private work is written to, from JWST_SCRATCH_ROOT."""
    return Path(os.environ.get("JWST_SCRATCH_ROOT") or SCRATCH_DEFAULT)


def scratch_parents() -> tuple[Path, ...]:
    """Every scratch area that can hold an account's private work, the configured one first."""
    return tuple(dict.fromkeys((scratch_parent(), Path(SCRATCH_DEFAULT), Path(LEGACY_SCRATCH))))


def private_scratch(account: str | None = None) -> Path:
    """The account's private folder in the scratch area new work is written to."""
    return scratch_parent() / (account or getpass.getuser())


def private_scratches(account: str | None = None) -> tuple[Path, ...]:
    """The account's private folder in every scratch area, the configured one first."""
    return tuple(parent / (account or getpass.getuser()) for parent in scratch_parents())


def is_private_scratch(path) -> bool:
    """True for a path under either scratch area."""
    return bool(PRIVATE_PREFIX.match(str(path)))


def executions_root() -> Path:
    """Attempt root new attempts are allocated under, from DT_EXECUTIONS_ROOT or the private scratch."""
    explicit = os.environ.get("DT_EXECUTIONS_ROOT")
    return Path(explicit) if explicit else private_scratch() / "digital_twin" / "executions"


def executions_roots() -> tuple[Path, ...]:
    """Every attempt root an attempt id may live under: DT_EXECUTIONS_ROOT alone when set, otherwise the private executions folder in each scratch area."""
    explicit = os.environ.get("DT_EXECUTIONS_ROOT")
    if explicit:
        return (Path(explicit),)
    return tuple(folder / "digital_twin" / "executions" for folder in private_scratches())


def find_attempt(attempt: str, roots=None) -> Path:
    """The attempt folder for an id: the first root that holds it, otherwise where a new attempt with that id would be allocated."""
    roots = tuple(roots or executions_roots())
    return next((root / attempt for root in roots if (root / attempt).exists()), roots[0] / attempt)
