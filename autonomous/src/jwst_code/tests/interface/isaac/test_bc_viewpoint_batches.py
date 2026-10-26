"""GPU BC batches and viewpoint goals: the scene's table is checked before Isaac starts and pinned in case identity."""
import pytest

from interface.group1 import viewpoint_table as vt
from interface.isaac import bc_search_runner
from interface.isaac.bc_search_runner import BatchSearchRunner, _profile_scenario, validate_batch_capabilities
from interface.isaac.isaac_bc_search import batch_viewpoint_table
from interface.run_config import defaults
from tests.interface.group1.test_viewpoint_table import applied_geometry


@pytest.fixture
def table(tmp_path, monkeypatch):
    """A repository JWST table built from the calibrated planner fixture."""
    from autonomous.environment.definitions import FreeFlyerConfig

    monkeypatch.setattr(vt, "TABLE_DIRECTORY", tmp_path / "group1")
    built = vt.build_viewpoint_table(applied_geometry(), FreeFlyerConfig(), scene_mode="jwst")
    vt.write_viewpoint_table(built, vt.table_path("jwst"))
    return built


def batch_config(**changes):
    config = {**defaults(), "controller": "scripted", "stream": False, **changes}
    config["capture"] = {**config["capture"], "enabled": False}
    return config


def cases(sha=None):
    """One Total case and, with a table identity, one pure viewpoint case naming it."""
    plans = [{"name": "nominal_1", "seed": 3, "commands": [], "base_steps": 1000}]
    if sha is not None:
        plans.append({"name": "viewpoint_1", "seed": 5, "commands": [], "base_steps": 1000,
                      "coverage_required": False, "viewpoint_table": sha})
    return plans


def test_profile_copies_fly_total_cruise_but_keep_the_viewpoint_table():
    case = {"name": "viewpoint_2", "seed": 7, "base_steps": 12000, "coverage_required": False,
            "viewpoint_table": "ab" * 32, "commands": [{"command": "viewpoint", "phase": "inspect"}]}
    profile = _profile_scenario(case, 500)
    assert profile == {"name": "viewpoint_2", "seed": 7, "base_steps": 500, "viewpoint_table": "ab" * 32,
                       "commands": []}
    assert case["coverage_required"] is False and case["commands"], "the full plan is unchanged"


def test_component_flights_never_run_as_gpu_batches():
    with pytest.raises(ValueError, match="exported viewpoint goals; component checks use the process backend"):
        validate_batch_capabilities(batch_config(inspection_mode="segment_total_nbv"))


def test_only_cases_naming_a_table_load_the_scene_table_and_it_must_be_theirs(table):
    config = batch_config()
    assert batch_viewpoint_table(config, [{"scenarios": cases()}]) is None
    loaded = batch_viewpoint_table(config, [{"scenarios": cases(table["table_sha256"])}])
    assert loaded["table_sha256"] == table["table_sha256"] and loaded["candidates"]["direction"].shape[1] == 3
    with pytest.raises(ValueError, match="another viewpoint table"):
        batch_viewpoint_table(config, [{"scenarios": cases("cd" * 32)}])
    with pytest.raises(ValueError, match="simple has no viewpoint table"):
        batch_viewpoint_table(batch_config(scene="simple"), [{"scenarios": cases(table["table_sha256"])}])


@pytest.mark.parametrize("viewpoints", [False, True])
def test_case_identity_names_the_table_only_for_viewpoint_batches(tmp_path, monkeypatch, table, viewpoints):
    identities = []
    original = bc_search_runner.CaseCheckpoint

    def checkpoint(folder, identity, **options):
        identities.append(identity)
        return original(folder, identity, **options)

    def execute(command, **kwargs):
        raise RuntimeError("native batch stopped by the test")

    monkeypatch.setattr(bc_search_runner, "CaseCheckpoint", checkpoint)
    settings = {"base_config": batch_config(), "limits": {}, "batch_environments": 2, "timeout_seconds": 60}
    plans = cases(table["table_sha256"] if viewpoints else None)
    with pytest.raises(RuntimeError, match="stopped by the test"):
        BatchSearchRunner(settings, execute=execute).run(tmp_path / "flights", {}, plans)
    (identity,) = identities
    assert identity.get("viewpoint_table") == (table["table_sha256"] if viewpoints else None)
    assert ("viewpoint_table" in identity) is viewpoints


def test_a_stale_table_fails_before_any_native_batch_starts(tmp_path, table):
    settings = {"base_config": batch_config(), "limits": {}, "batch_environments": 2, "timeout_seconds": 60}
    launched = []
    with pytest.raises(ValueError, match="another viewpoint table"):
        BatchSearchRunner(settings, execute=lambda *a, **k: launched.append(a)).run(
            tmp_path / "flights", {}, cases("cd" * 32))
    assert not launched and not (tmp_path / "flights").exists()
