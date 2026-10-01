"""Name and locate managed flight/learning results for Dashboard and CLI without moving old artifacts."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import secrets
from zoneinfo import ZoneInfo


TASK_TIMEZONE = ZoneInfo("America/New_York")
FLIGHT_LABEL = r"(?:scripted|ppo|bc)_(?:headless|webrtc)"
LEARNING_LABEL = r"bc_(?:optimize|collect|train|validate|pipeline)"
RECORD_NAMES = {"flight": "comparison.json", "learning": "request.json"}


class TaskStorage:
    """Own result layout, safe historical lookup and atomic creation; never run or schedule jobs."""

    def __init__(self, root, *, layout="dashboard"):
        """Resolve a root without creating it, so CLI previews and history reads remain read-only."""
        if layout not in {"dashboard", "cli"}:
            raise ValueError("Unknown task output layout")
        self.root = Path(root).expanduser().resolve()
        self.layout = layout

    @property
    def learning_root(self):
        """Return the destination for new learning tasks and their artifact registry."""
        return self._checked(self.root / ("headless/bc" if self.layout == "cli" else "learning"))

    def create(self, kind, label):
        """Reserve a minute-stamped directory atomically; retry numeric suffixes on collisions."""
        stamp = datetime.now(TASK_TIMEZONE).strftime("%Y%m%d_%H%M")
        for _ in range(128):
            task_id = f"{stamp}_{label}_{secrets.randbelow(10000):04d}"
            directory = self.directory(task_id, kind)
            directory.parent.mkdir(parents=True, exist_ok=True)
            self._checked(directory)
            try:
                directory.mkdir()
            except FileExistsError:
                continue
            return task_id, directory
        raise RuntimeError("Could not reserve a unique task ID; retry the submission")

    def directory(self, task_id, kind):
        """Resolve new or legacy IDs, rejecting ambiguous copies, links and paths outside the root."""
        label_pattern = FLIGHT_LABEL if kind == "flight" else LEARNING_LABEL if kind == "learning" else None
        if label_pattern is None:
            raise ValueError("Unknown task kind")
        match = (re.fullmatch(rf"[0-9]{{8}}_[0-9]{{4}}_({label_pattern})_[0-9]{{4}}", task_id)
                 if isinstance(task_id, str) else None)
        legacy = isinstance(task_id, str) and re.fullmatch(r"[a-f0-9]{32}", task_id)
        if match is None and not legacy:
            raise ValueError("Invalid run ID" if kind == "flight" else "Invalid learning job ID")
        if kind == "learning":
            parents = [self.learning_root, self.root / "learning", self.root / "headless/bc"]
        elif match:
            policy, mode = match[1].split("_")
            parents = [self.root / mode / policy, self.root]
            if self.layout == "dashboard":
                parents.reverse()
        else:
            parents = [self.root]
        candidates = [self._checked(parent / task_id) for parent in dict.fromkeys(parents)]
        existing = [path for path in candidates if path.exists()]
        if len(existing) > 1:
            raise ValueError("Ambiguous task ID: multiple result directories exist")
        return existing[0] if existing else candidates[0]

    def records(self, kind):
        """Find only managed records at known depths; never scan datasets or checkpoint subtrees."""
        if kind == "flight":
            patterns = ("*/comparison.json", "headless/*/*/comparison.json", "webrtc/*/*/comparison.json")
        elif kind == "learning":
            patterns = ("learning/*/request.json", "headless/bc/*/request.json")
        else:
            raise ValueError("Unknown task kind")
        for pattern in patterns:
            for path in self.root.glob(pattern):
                directory = self.directory(path.parent.name, kind)
                if directory != path.parent:
                    raise ValueError("Task record is outside its declared layout")
                yield self._checked(path)

    def artifact_registries(self):
        """Include existing Dashboard and CLI learning registries without relocating artifact paths."""
        return [self._checked(self.root / relative / "artifacts.json")
                for relative in ("learning", "headless/bc")]

    def _checked(self, path):
        """Reject symlink/junction traversal in every managed path component beneath this root."""
        current = self.root
        for part in path.relative_to(self.root).parts:
            current = current / part
            if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
                raise ValueError("Task path contains a link or junction")
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Task path escapes its root")
        return path
