"""Observatory test paths and collection guard.

The observatory component suite runs under the pinned CPU validation interpreters (the Isaac Sim container
python or the attempt validation environment built from environment/observatory-validation.requirements.txt),
submitted with tools/observatory/run_component_suite.py and retained as a receipt under the attempt root. The
package pytest gate runs in the jwst-dt kernel, which lacks those pins (OpenEXR, spiceypy, pyshtools, rasterio,
netCDF4, sunpy), so collection here is refused with a printed reason unless OBS_COMPONENT_SUITE=1 names a runtime
that carries them. Refusal is a visible skip in the gate output, never a silent pass.

The maintained entry-point scripts under tools/observatory import each other as siblings (control, mcp_server,
run_native), so that directory is made importable for the tests that exercise them.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = PACKAGE_ROOT / "tools" / "observatory"
REQUIRED_MODULES = ("OpenEXR", "spiceypy", "pyshtools", "rasterio", "netCDF4", "sunpy", "pxr")

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


def _missing_modules() -> list[str]:
    return [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]


def pytest_ignore_collect(collection_path, config):  # noqa: ARG001
    """Refuse the observatory suite outside its pinned runtime and say so once."""
    if os.environ.get("OBS_COMPONENT_SUITE") == "1":
        return False
    missing = _missing_modules()
    if not missing:
        return False
    if collection_path.suffix == ".py" and collection_path.name.startswith("test_") and not getattr(config, "_obs_refusal_printed", False):
        config._obs_refusal_printed = True
        print(
            f"observatory component suite not collected: interpreter {sys.executable} lacks {', '.join(missing)}; "
            "run tools/observatory/run_component_suite.py --attempt <root> --lane container|venv for the retained receipt",
            flush=True,
        )
    return collection_path.suffix == ".py" and collection_path.name.startswith("test_")


@pytest.fixture(scope="session")
def package_root() -> Path:
    return PACKAGE_ROOT
