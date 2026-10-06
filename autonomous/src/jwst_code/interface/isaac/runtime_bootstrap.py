"""Prepare Isaac version metadata and isolated caches without importing Torch or Kit."""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path


def prepare_isaac_runtime(args: argparse.Namespace) -> None:
    """Record installed Isaac versions and configure one versioned Kit cache before application startup.

    Flight and training entry points share this dependency-light preparation. Help and
    control-only commands never call it or create runtime directories.
    """
    try:
        sim_version, lab_version = version("isaacsim"), version("isaaclab")
    except PackageNotFoundError as exc:
        raise ValueError("Select a Python environment containing Isaac Sim and compatible Isaac Lab") from exc

    kit_args = getattr(args, "kit_args", "") or ""
    if any(value == "--portable-root" or value.startswith("--portable-root=") for value in kit_args.split()):
        raise ValueError("Set KIT_PORTABLE_ROOT for the cache base instead of passing --portable-root in --kit_args")
    cache_base = Path(os.environ.get("KIT_PORTABLE_ROOT") or Path.home() / ".cache" / "jwst_inspect")
    cache = cache_base.expanduser().resolve() / f"isaac-sim-{sim_version}" / args.scene_source
    # AppLauncher splits Kit arguments on whitespace; reject rather than silently truncate a path.
    if any(character.isspace() for character in str(cache)):
        raise ValueError("KIT_PORTABLE_ROOT must resolve to a path without whitespace")
    cache.mkdir(parents=True, exist_ok=True)
    args.kit_args = f"{kit_args} --portable-root {cache}".strip()
    args.runtime_metadata = {
        "isaac_sim_version": sim_version, "isaac_lab_version": lab_version,
        "kit_portable_root": str(cache),
    }
    print(f"Isaac runtime: Sim {sim_version}; Lab {lab_version}; cache {cache}", flush=True)
