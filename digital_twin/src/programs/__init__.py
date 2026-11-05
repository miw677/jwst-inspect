"""Programs the stage notebooks invoke: some run on the host, some run inside the pinned Isaac Sim container as job steps.

Kept import-light on purpose. Each program is imported by name, so importing this package must not pull in the
Isaac Sim modules that only exist inside the container.
"""

from __future__ import annotations

__all__ = [
    "asset_validate",
    "capture_suite",
    "contract_rules",
    "convert_textures",
    "devicemem",
    "exposure",
    "imagestats",
    "kit_app",
    "kit_probe",
    "lod_sweep",
    "render_baseline",
]
