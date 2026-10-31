"""We make the harness importable under pytest from any working directory and share the real-artifact fixtures that skip when the artifact is absent."""

from __future__ import annotations

import getpass
import hashlib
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

from r2p_harness import base, identity  # noqa: E402  the shared base-root resolver behind the base fixtures and the Factory pin names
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
# the version 1.2 livestream probe on GitLab main 409842c (Slurm job 26417), whose arms the in-tree base of this head recorded, built from USER at run time so no account name is written here
V13_ATTEMPT = Path(os.environ.get("R2P_TEST_V13_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_probe_v13/r2p_20261026T052032Z_0b341d56")
# O interface/dashboard/dashboard_config.py:308: the GitLab base e62cbf7 loads its Factory from Group 2's live source, which Group 2 republished on 2026-10-25
OLD_BASE_FACTORY_ROOT = Path("/data/groups/benchmark/source/src/generation")
# the first version 1.3 attempt with two arm workers on viz_kit (Slurm job 26431, one 600-step pair on 12 slices), built from USER at run time
V13_WORKERS_ATTEMPT = Path(os.environ.get("R2P_TEST_V13_WORKERS_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_probe_v13/r2p_20261026T062254Z_7f775cd9")
# the second two-worker attempt (Slurm job 26433, one 2400-step pair on 12 slices), whose arms captured at once
V13_CONCURRENT_ATTEMPT = Path(os.environ.get("R2P_TEST_V13_CONCURRENT_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_probe_v13/r2p_20261026T070042Z_e2aa36ca")
# the two-worker attempt whose workers each held their own Kit cache slot (Slurm job 26469, one 600-step pair on 8 slices, warm slots)
V13_ISOLATED_ATTEMPT = Path(os.environ.get("R2P_TEST_V13_ISOLATED_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_probe_v13/r2p_20261026T074422Z_b8b0d1db")
# the ladder attempt whose job 26524 the workstation's reboot of 2026-10-26 ended after one accepted arm, leaving job/ecc_start.json without an end snapshot
V13_REBOOT_ATTEMPT = Path(os.environ.get("R2P_TEST_V13_REBOOT_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_g309_ladder/r2p_20261026T134818Z_9b61099f")
# the attempts cli run was interrupted in with SIGINT mid-flight, with two workers and with one, each holding the run's own log under interrupt_probe/
V13_INTERRUPT_ATTEMPTS = {
    "workers2": Path(os.environ.get("R2P_TEST_V13_INTERRUPT2_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_probe_v13/r2p_20261026T071109Z_61027c01"),
    "workers1": Path(os.environ.get("R2P_TEST_V13_INTERRUPT1_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_probe_v13/r2p_20261026T071111Z_e4ea1717"),
}
# a collected ungated attempt flown with R2P_CONFIG_SET='stop_on_coverage_target=true' (design item 3, version 1.5), absent until one is flown and named here
STOP_ATTEMPT = os.environ.get("R2P_TEST_STOP_ATTEMPT", "")
# the Group 2 Factory files each base pins by hash, as (identity record name, path under the Factory root, capture pin attribute)
FACTORY_PINNED_FILES = (
    (identity.RECORD_FACTORY_REPLICATOR, identity.FACTORY_REPLICATOR, identity.FACTORY_PIN),
    (identity.RECORD_FACTORY_LABELS, identity.FACTORY_LABELS, identity.LABELS_PIN),
)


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
def v13_arm_roots() -> dict:
    """We point at the two arm roots of the job 26417 attempt, the single pair the in-tree base of this head flew through the livestream launch."""
    pairs_dir = _require(V13_ATTEMPT / "pairs")
    pair_dirs = sorted(path for path in pairs_dir.iterdir() if path.is_dir())
    if len(pair_dirs) != 1:
        pytest.fail(f"job 26417 attempt {V13_ATTEMPT} holds {len(pair_dirs)} pairs, expected 1: {[path.name for path in pair_dirs]}")
    return {arm: _require(pair_dirs[0] / arm) for arm in ("rasterized", "path_traced")}


@pytest.fixture(scope="session")
def v13_workers_attempt() -> Path:
    """We point at the two-worker attempt of Slurm job 26431, whose receipts, ECC snapshots, sampler and exports version 1.3 wrote."""
    return _require(V13_WORKERS_ATTEMPT / "plan.json").parent


@pytest.fixture(scope="session")
def v13_concurrent_attempt() -> Path:
    """We point at the two-worker attempt of Slurm job 26433, collected and receipted with the ten checks."""
    return _require(V13_CONCURRENT_ATTEMPT / "exports" / "validation_report.json").parents[1]


@pytest.fixture(scope="session")
def v13_isolated_attempt() -> Path:
    """We point at the two-worker attempt of Slurm job 26469, whose arms flew on their own Kit cache slots."""
    return _require(V13_ISOLATED_ATTEMPT / "plan.json").parent


@pytest.fixture(scope="session")
def v13_reboot_attempt() -> Path:
    """We point at the attempt of Slurm job 26524, which the reboot ended after one accepted arm with only a start snapshot written."""
    return _require(V13_REBOOT_ATTEMPT / "job" / "ecc_start.json").parents[1]


@pytest.fixture(scope="session")
def v13_interrupt_attempts() -> dict:
    """We point at the two attempts whose cli run was interrupted mid-flight, each with its run summary."""
    return {name: _require(root / "job" / "run_summary.json").parents[1] for name, root in V13_INTERRUPT_ATTEMPTS.items()}


@pytest.fixture(scope="session")
def old_base_factory_root() -> Path:
    """We name the Factory root the GitLab base loads, Group 2's live source."""
    return OLD_BASE_FACTORY_ROOT


@pytest.fixture(scope="session")
def factory_pin_drift():
    """We return a function naming every Group 2 Factory record whose live bytes under a Factory root differ from the pin a probed profile reports, hashed here apart from identity.input_identity, so a base reading Group 2's live source names the republish of 2026-10-25 instead of passing."""
    def drift(profile: dict, factory_root) -> list[str]:
        """We list the record names of the pinned Factory files whose sha256 under FACTORY_ROOT differs from PROFILE's capture pins."""
        pins = profile["capture_pins"]
        names = []
        for record, relative, pin in FACTORY_PINNED_FILES:
            path = Path(factory_root) / relative
            detected = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""
            if detected != pins[pin]:
                names.append(record)
        print(f"factory_pin_drift factory_root={factory_root} drifted={names}", flush=True)
        return names
    return drift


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


@pytest.fixture(scope="session")
def stop_attempt() -> Path:
    """We point at the collected attempt R2P_TEST_STOP_ATTEMPT names, flown with stop_on_coverage_target on, skipping by name until one is flown, since its arms are the only evidence an accepted stop arm may come from."""
    if not STOP_ATTEMPT:
        pytest.skip("R2P_TEST_STOP_ATTEMPT is unset: no collected attempt flown with R2P_CONFIG_SET='stop_on_coverage_target=true' is named")
    return _require(Path(STOP_ATTEMPT) / "exports" / "pair_manifest.csv").parents[1]
