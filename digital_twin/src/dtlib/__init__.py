"""Digital Twin stage notebook harness: parameters, run identity, reporting, figures, allocation, container steps, acceptance."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

__all__ = ["acceptance", "allocation", "config", "container", "figures", "mlflow_run", "report", "run", "telemetry"]

VERSION = "1.0.0"


def __getattr__(name: str) -> ModuleType:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{name}", __name__)
    globals()[name] = module
    return module
