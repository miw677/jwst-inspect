"""Load personal BC add-ons after platform packages and check them before GPU preparation."""
from __future__ import annotations

import getpass
import importlib
from importlib import metadata
import os
from pathlib import Path
import sys


REQUIREMENTS = Path(__file__).resolve().parents[2] / "requirements-learning.txt"


def enable_learning_packages():
    """Append an optional per-user package directory; never shadow Isaac packages or execute .pth files."""
    configured = os.environ.get("JWST_LEARNING_PACKAGES")
    directory = None
    if configured:
        directory = Path(configured).expanduser()
    elif sys.platform == "linux":
        suffix = f"learning-py{sys.version_info.major}{sys.version_info.minor}"
        directory = Path("/data/scratch") / getpass.getuser() / "python" / suffix
    if directory is not None:
        directory = directory.resolve()
        if directory.is_dir() and str(directory) not in sys.path:
            sys.path.append(str(directory))
            importlib.invalidate_caches()
    return directory


def check_learning_dependencies(stages, *, training_automl=True):
    """Check direct pins and installed packages' declared requirements; record resolved runtime versions."""
    directory = enable_learning_packages()
    versions, locations = {}, {}
    try:
        for name in ("numpy", "torch"):
            module = importlib.import_module(name)
            versions[name] = module.__version__
            locations[name] = str(module.__file__)
        if "optimize" in stages or "train" in stages and training_automl:
            from packaging.requirements import Requirement
            from packaging.utils import canonicalize_name

            pending = [Requirement(line.strip()) for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines()
                       if line.strip() and not line.lstrip().startswith("#")]
            visited = set()
            while pending:
                requirement = pending.pop()
                if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                    continue
                name = canonicalize_name(requirement.name)
                distribution = metadata.distribution(name)
                version = distribution.version
                if requirement.specifier and not requirement.specifier.contains(version, prereleases=True):
                    raise RuntimeError(f"{requirement}: found {version}")
                versions[name] = version
                locations[name] = str(distribution.locate_file(""))
                if name not in visited:
                    visited.add(name)
                    # Metadata can exist while a native extension cannot load (for example, a
                    # different Python/NumPy ABI). Check the declared analysis package itself too.
                    module_name = {"optuna": "optuna", "scikit-learn": "sklearn"}.get(name)
                    if module_name:
                        importlib.import_module(module_name)
                    pending.extend(Requirement(value) for value in (distribution.requires or []))
    except (ImportError, OSError, RuntimeError, ValueError, metadata.PackageNotFoundError) as exc:
        target = str(directory) if directory else "a directory selected with JWST_LEARNING_PACKAGES"
        raise RuntimeError(
            f"BC dependency preflight failed in {sys.executable}: {exc}. "
            f"Install requirements-learning.txt into {target}; see HOW_TO_USE.md#learning-dependencies. "
            "Keep the existing Isaac, Torch and NumPy packages."
        ) from exc
    return {"python": sys.executable, "python_version": sys.version.split()[0],
            "learning_packages": str(directory) if directory else None,
            "versions": versions, "locations": locations}
