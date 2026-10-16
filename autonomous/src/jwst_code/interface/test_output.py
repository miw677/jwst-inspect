"""Classify test artifacts without changing normal task storage or historical results."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import secrets

from interface.task_storage import default_output_root


@dataclass(frozen=True)
class TestOutput:
    """One test invocation: reports, generated runs, logs and disposable working files."""

    root: Path

    @classmethod
    def named(cls, purpose, *, parent=None):
        """Choose a unique readable name without creating it; safe for dry-run previews."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", purpose):
            raise ValueError("Test purpose must use letters, digits, underscores or hyphens (1-96 characters)")
        parent = Path(parent) if parent is not None else Path(default_output_root()) / "test"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
        return cls(parent.expanduser().resolve() / f"{stamp}_{purpose}_{secrets.token_hex(4)}")

    @property
    def reports(self):
        return self.root / "reports"

    @property
    def runs(self):
        return self.root / "runs"

    @property
    def logs(self):
        return self.root / "logs"

    @property
    def tmp(self):
        return self.root / "tmp"

    def prepare(self, *, fresh=False):
        """Create folders, refusing a collision when this invocation owns a new root."""
        self.root.mkdir(parents=True, exist_ok=not fresh)
        for path in (self.reports, self.runs, self.logs, self.tmp):
            path.mkdir(exist_ok=True)
        return self
