"""Three-phase stage reporting: every stage announces, streams, and concludes with current values."""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

# The status vocabulary is closed on purpose: a layer that was written is AUTHORED, a number that was
# taken from an instrument or a run is MEASURED, an image that came off the renderer is RENDERED, a check
# that passed against an authority is VALIDATED, and none of these may stand in for another.
STATUSES = ("AUTHORED", "MEASURED", "RENDERED", "VALIDATED", "CACHED", "SKIPPED", "BLOCKED", "FAILED")


def fields(**values: Any) -> str:
    """Render keyword values as scannable key=value text."""
    parts = []
    for key, value in values.items():
        if isinstance(value, float):
            rendered = f"{value:,.4g}"
        elif isinstance(value, int) and not isinstance(value, bool):
            rendered = f"{value:,}"
        else:
            rendered = str(value)
        parts.append(f"{key}={rendered}")
    return " ".join(parts)


@dataclass
class Stage:
    """One reporting stage, holding its own monotonic clock and step counter."""

    name: str
    started: float = field(default_factory=time.perf_counter)
    steps: int = 0

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self.started

    def step(self, **values: Any) -> None:
        """Report progress while the work is still running."""
        self.steps += 1
        print(f"[{self.name} step] {fields(**values)} elapsed_s={self.elapsed_s:,.1f}", flush=True)

    def note(self, message: str, **values: Any) -> None:
        """Report a decision or warning that is not a progress step."""
        suffix = f" {fields(**values)}" if values else ""
        print(f"[{self.name} note] {message}{suffix}", flush=True)

    def done(self, status: str = "MEASURED", **values: Any) -> None:
        """Close the stage with its status, its results, and its elapsed time; returns None so a trailing call adds no cell output."""
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}, expected one of {', '.join(STATUSES)}")
        print(f"[{self.name} done] status={status} {fields(**values)} elapsed_s={self.elapsed_s:,.1f}", flush=True)


def start(name: str, **values: Any) -> Stage:
    """Announce a stage with its inputs and parameters, and return its handle."""
    print(f"[{name} start] {fields(**values)}", flush=True)
    return Stage(name)


def defined(name: str, **values: Any) -> None:
    """Report what a definition-only stage put into scope."""
    print(f"[{name} defined] {fields(**values)}", flush=True)


def track(stage: Stage, items: Iterable[Any], *, total: int | None = None, every: int = 1) -> Iterator[Any]:
    """Iterate while emitting a during-phase line at the requested cadence."""
    if total is None:
        materialised = list(items)
        total = len(materialised)
        items = materialised
    for index, item in enumerate(items, start=1):
        yield item
        if index % every == 0 or index == total:
            stage.step(item=index, of=total)


def blocked(name: str, reason: str, **values: Any) -> None:
    """Report a stage that cannot run, naming the exact blocker."""
    print(f"[{name} done] status=BLOCKED reason={reason} {fields(**values)}", flush=True)
