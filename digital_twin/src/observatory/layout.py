"""Resolve the observatory's place in the package so one code path serves the clone and a frozen runtime snapshot."""

import json
import os
import subprocess
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent
# package-relative subtrees the observatory owns; a runtime snapshot mirrors exactly these under its own root
SUBTREES = {
    "source": "src/observatory",
    "extension": "src/exts/dt.solar.observatory",
    "config": "config/observatory",
    "materials": "assets/materials/observatory",
    "tools": "tools/observatory",
    # the shared library modules the session imports in Kit (the LWIR Sensor window's sensor chain and state reader) run from the snapshot too
    "library": "src/dtlib",
}


def package_root():
    """The digital_twin package root, or the snapshot root a native session was frozen into."""
    return Path(os.environ.get("OBS_PACKAGE_ROOT", SOURCE_DIR.parents[1]))


def source_revision(package):
    """The commit a package tree holds: the HEAD of a git checkout, or the commit the publisher materialized into a published group root."""
    package = Path(package)
    process = subprocess.run(["git", "-C", str(package), "rev-parse", "HEAD"], capture_output=True, text=True)
    if process.returncode == 0:
        return process.stdout.strip()
    generation = package / "SOURCE_GENERATION.json"
    if generation.is_file():
        return json.loads(generation.read_text())["commit"]
    raise RuntimeError(f"{package} is neither a git checkout nor a published tree with SOURCE_GENERATION.json: {process.stderr.strip()}")


def source_dir():
    return SOURCE_DIR


def native_dir():
    return SOURCE_DIR / "native"


def cli_dir(group):
    return SOURCE_DIR / "cli" / group


def config_dir():
    return Path(os.environ.get("OBS_CONFIG_DIR", package_root() / SUBTREES["config"]))


def materials_dir():
    return Path(os.environ.get("OBS_MATERIALS_DIR", package_root() / SUBTREES["materials"]))


def tools_dir():
    return Path(os.environ.get("OBS_TOOLS_DIR", package_root() / SUBTREES["tools"]))


def extension_dir():
    return Path(os.environ.get("OBS_EXTENSION_DIR", package_root() / SUBTREES["extension"]))


def subtree_roots(root=None):
    """Absolute paths of every owned subtree under a package or snapshot root."""
    root = Path(root) if root is not None else package_root()
    return {name: root / relative for name, relative in SUBTREES.items()}


def scenario_path(config):
    """An encounter scenario named by file name resolves in the observatory configuration directory; a path is used as given."""
    if config is None:
        return None
    path = Path(config)
    return str(config_dir() / path.name) if path.suffix == ".json" and not path.is_absolute() and path.parent == Path() else str(config)
