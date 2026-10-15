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

from r2p_harness import base  # noqa: E402  the shared base-root resolver behind the base fixtures
from r2p_harness.knobs import knob_bool, knob_str  # noqa: E402  the test knobs of change plan section 8, refused when unparseable

PROBE_ROOT = Path(os.environ.get("R2P_TEST_PROBE_ROOT") or f"/data/scratch/{getpass.getuser()}/jwst_output/g3_08_probe")
LATEST_RUN = PROBE_ROOT / "patched_latest2" / "R2_factoryroot_20261004T022312Z"
HEADLESS_RUN = PROBE_ROOT / "headless_cameras" / "20261004T034401Z_10138"
OLD_GROUP1_RUNS = (PROBE_ROOT / "old_snapshot" / "Q1_old_cap4_20261003T215438Z", PROBE_ROOT / "webrtc" / "probeC4_group1_cap6_20261003T211203Z")
SIMPLE_NOCAPTURE_RUN = PROBE_ROOT / "webrtc" / "probeC2_nocapture_20261003T210604Z"
GPU_SAMPLER_TXT = PROBE_ROOT / "latest" / "P1_cap6a_20261003T215215Z.gpu.txt"
SCRATCH_TEST_BASE = Path(f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_pytest")
# the v1 proof attempt on the GitLab base (Slurm job 10451) and the v1.1 GPU probes on the in-tree base (jobs 11103 and 11109)
V1_ATTEMPT = Path(os.environ.get("R2P_TEST_V1_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/r2p_20261004T204910Z_f57f67f2")
V11_PROBE_ROOT = Path(os.environ.get("R2P_TEST_V11_PROBE_ROOT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_probe_v11")
V11_PROBE_ROUTES = ("livestream", "headless_cameras")
# the base the v1.1 probes and proof flew, the in-tree base of the member's GitTemu clone, built from HOME at run time so no account name is written here
V11_BASE_ROOT_DEFAULT = Path.home() / "jwst_inspect_gittemu" / "autonomous" / "src" / "jwst_code"
V11_PROBE_ARM = "rasterized"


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


@pytest.fixture(scope="session")
def base_root() -> base.BaseRoot:
    """We resolve the base under test through the harness resolver and fail, not skip, when it or the Isaac Lab interpreter is missing while R2P_TEST_REQUIRE_BASE is on."""
    # read outside the guarded block so an unparseable value errors loudly instead of turning a missing base into a skip
    require = knob_bool("R2P_TEST_REQUIRE_BASE", True)
    try:
        root = base.resolve_base_root()
        python = base.interpreter()
    except (FileNotFoundError, ValueError) as exc:
        message = f"base under test unavailable: {exc}; R2P_TEST_REQUIRE_BASE={require}"
        if require:
            pytest.fail(message)
        pytest.skip(message)
    print(f"base_root fixture path={root.path} source={root.source} interpreter={python}", flush=True)
    return root


@pytest.fixture(scope="session")
def old_base_root() -> base.BaseRoot:
    """We point at the GitLab base named by R2P_TEST_OLD_BASE_ROOT, skipping when it is unset and failing when it names no base."""
    configured = knob_str("R2P_TEST_OLD_BASE_ROOT", "")
    if not configured:
        pytest.skip("R2P_TEST_OLD_BASE_ROOT is unset, so the GitLab base is not under test")
    try:
        root = base.base_root_from(configured, base.SOURCE_KNOB)
        base.interpreter()
    except (FileNotFoundError, ValueError) as exc:
        pytest.fail(f"R2P_TEST_OLD_BASE_ROOT={configured!r} is not usable: {exc}")
    print(f"old_base_root fixture path={root.path}", flush=True)
    return root


@pytest.fixture(scope="session")
def v11_base_root() -> base.BaseRoot:
    """We point at the base the v1.1 probe arms flew, named by R2P_TEST_V11_BASE_ROOT, skipping by name when it is absent so attempts arranged from those arms are planned on the code they ran."""
    configured = knob_str("R2P_TEST_V11_BASE_ROOT", V11_BASE_ROOT_DEFAULT.as_posix())
    try:
        root = base.base_root_from(configured, base.SOURCE_KNOB)
    except FileNotFoundError as exc:
        pytest.skip(f"real artifact absent: the base the v1.1 probes flew, R2P_TEST_V11_BASE_ROOT={configured!r}: {exc}")
    print(f"v11_base_root fixture path={root.path}", flush=True)
    return root


@pytest.fixture(scope="session")
def v1_arm_roots() -> dict:
    """We point at the two arm roots of the v1 proof attempt, whose single pair ran on the GitLab base."""
    pairs_dir = _require(V1_ATTEMPT / "pairs")
    pair_dirs = sorted(path for path in pairs_dir.iterdir() if path.is_dir())
    if len(pair_dirs) != 1:
        pytest.fail(f"v1 attempt {V1_ATTEMPT} holds {len(pair_dirs)} pairs, expected 1: {[path.name for path in pair_dirs]}")
    return {arm: _require(pair_dirs[0] / arm) for arm in ("rasterized", "path_traced")}


@pytest.fixture(scope="session")
def probe_arm_roots() -> dict:
    """We point at the rasterized arm root of each v1.1 probe route on the in-tree base, livestream (job 11103) and headless_cameras (job 11109)."""
    roots = {}
    for route in V11_PROBE_ROUTES:
        found = sorted(_require(V11_PROBE_ROOT / route).glob(f"r2p_*/pairs/*/{V11_PROBE_ARM}"))
        if len(found) != 1:
            pytest.skip(f"real artifact absent or ambiguous: {len(found)} {V11_PROBE_ARM} arm roots under {V11_PROBE_ROOT / route}")
        roots[route] = found[0]
    return roots
