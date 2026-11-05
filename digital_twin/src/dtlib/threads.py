"""Background threads whose prints reach the notebook cell that started the work, from whatever thread starts them."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from typing import Any


def spawn(target: Callable[..., Any], *args: Any, name: str | None = None, daemon: bool = True) -> threading.Thread:
    """Start a background thread attributed to the main thread for notebook output, and return it."""
    # ipykernel routes a thread's prints by walking thread ids to parents and prunes dead ids only at garbage collection, so a thread started from a short-lived thread can take a dead id and close a cycle that walk never leaves (D-apmc5-725)
    def run() -> None:
        for stream in (sys.stdout, sys.stderr):
            parents = getattr(stream, "_thread_to_parent", None)
            if isinstance(parents, dict):
                parents.pop(threading.get_ident(), None)
        target(*args)

    thread = threading.Thread(target=run, name=name, daemon=daemon)
    # outside ipykernel this attribute is never read
    thread._ipykernel_parent_thread_ident = threading.main_thread().ident  # type: ignore[attr-defined]
    thread.start()
    return thread
