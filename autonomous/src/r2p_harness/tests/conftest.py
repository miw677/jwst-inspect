"""We make the harness importable under pytest from any working directory and share the real-artifact fixtures that skip when the artifact is absent."""

from __future__ import annotations

import getpass
import shutil
import sys
import uuid
from pathlib import Path
import os

import pytest

# tests -> r2p_harness -> src, the directory that holds the r2p_harness package
SRC = Path(__file__).resolve().parents[2]
if SRC.as_posix() not in sys.path:
    sys.path.insert(0, SRC.as_posix())

PROBE_ROOT = Path(os.environ.get("R2P_TEST_PROBE_ROOT") or f"/data/scratch/{getpass.getuser()}/jwst_output/g3_08_probe")
LATEST_RUN = PROBE_ROOT / "patched_latest2" / "R2_factoryroot_20261004T022312Z"
HEADLESS_RUN = PROBE_ROOT / "headless_cameras" / "20261004T034401Z_10138"
OLD_GROUP1_RUNS = (PROBE_ROOT / "old_snapshot" / "Q1_old_cap4_20261003T215438Z", PROBE_ROOT / "webrtc" / "probeC4_group1_cap6_20261003T211203Z")
SIMPLE_NOCAPTURE_RUN = PROBE_ROOT / "webrtc" / "probeC2_nocapture_20261003T210604Z"
GPU_SAMPLER_TXT = PROBE_ROOT / "latest" / "P1_cap6a_20261003T215215Z.gpu.txt"
SCRATCH_TEST_BASE = Path(f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_pytest")


def _require(path: Path) -> Path:
    """We skip the calling test when a real artifact is absent instead of failing or fabricating it."""
    if not path.exists():
        pytest.skip(f"real artifact absent: {path}")
    return path


@pytest.fixture
def latest_run_root() -> Path:
    """We point at the latest-code capture run (flat metrics/ layout, 3 pairs at 2464x2056)."""
    return _require(LATEST_RUN)


@pytest.fixture
def headless_run_root() -> Path:
    """We point at the older-snapshot headless run (nested metrics/<run_id>/metrics and mode_3/ capture layout)."""
    return _require(HEADLESS_RUN)


@pytest.fixture
def old_group1_run_roots() -> tuple[Path, Path]:
    """We point at the two older same-configuration group1 runs used for the null-control comparison."""
    return tuple(_require(path) for path in OLD_GROUP1_RUNS)


@pytest.fixture
def simple_nocapture_run_root() -> Path:
    """We point at the simple-scene run with capture off, the different-scene comparison partner."""
    return _require(SIMPLE_NOCAPTURE_RUN)


@pytest.fixture
def gpu_sampler_txt() -> Path:
    """We point at a real sampler file in the probe-script format (T epoch, pid rows, device rows)."""
    return _require(GPU_SAMPLER_TXT)


@pytest.fixture
def scratch_tmp_root() -> Path:
    """We yield a fresh directory under the member's private scratch, the only run root the harness accepts, and remove it afterwards."""
    try:
        SCRATCH_TEST_BASE.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        pytest.skip(f"private scratch not writable: {SCRATCH_TEST_BASE} ({exc})")
    root = SCRATCH_TEST_BASE / f"t_{uuid.uuid4().hex[:8]}"
    root.mkdir()
    yield root
    shutil.rmtree(root, ignore_errors=True)
