"""New attempts go to the configured scratch area, and an attempt written to an earlier one is still found by its id."""

import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dtlib import scratch  # noqa: E402
from dtlib import stage_cards as sc  # noqa: E402


def areas(tmp_path, monkeypatch):
    """Point both scratch areas into tmp_path with no knob set, and return (new, legacy) executions roots."""
    for name in ("JWST_SCRATCH_ROOT", "DT_EXECUTIONS_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(scratch, "SCRATCH_DEFAULT", str(tmp_path / "scratch2"))
    monkeypatch.setattr(scratch, "LEGACY_SCRATCH", str(tmp_path / "scratch"))
    user = getpass.getuser()
    return tmp_path / "scratch2" / user / "digital_twin/executions", tmp_path / "scratch" / user / "digital_twin/executions"


def test_new_work_defaults_to_scratch2_and_follows_the_knob(monkeypatch):
    for name in ("JWST_SCRATCH_ROOT", "DT_EXECUTIONS_ROOT"):
        monkeypatch.delenv(name, raising=False)
    user = getpass.getuser()
    assert scratch.executions_root() == Path(f"/data/scratch2/{user}/digital_twin/executions")
    assert scratch.private_scratches() == (Path(f"/data/scratch2/{user}"), Path(f"/data/scratch/{user}"))
    monkeypatch.setenv("JWST_SCRATCH_ROOT", "/data/elsewhere")
    assert scratch.private_scratch("member_1") == Path("/data/elsewhere/member_1")
    assert scratch.scratch_parents() == (Path("/data/elsewhere"), Path("/data/scratch2"), Path("/data/scratch"))
    monkeypatch.setenv("DT_EXECUTIONS_ROOT", "/tmp/explicit")
    assert scratch.executions_root() == Path("/tmp/explicit")
    assert scratch.executions_roots() == (Path("/tmp/explicit"),)


def test_both_scratch_areas_are_private():
    assert scratch.is_private_scratch("/data/scratch2/member_1/x")
    assert scratch.is_private_scratch("/data/scratch/member_1/x")
    assert not scratch.is_private_scratch("/data/shared/assets/x")
    assert not scratch.is_private_scratch("/data/scratch3/member_1/x")


def test_an_attempt_is_found_in_whichever_area_holds_it(tmp_path, monkeypatch):
    new, legacy = areas(tmp_path, monkeypatch)
    (legacy / "old_run").mkdir(parents=True)
    (new / "new_run").mkdir(parents=True)
    assert scratch.find_attempt("old_run") == legacy / "old_run"
    assert scratch.find_attempt("new_run") == new / "new_run"
    assert scratch.find_attempt("unknown_run") == new / "unknown_run"


def test_stage_card_runs_resolve_across_areas_unless_a_root_is_named(tmp_path, monkeypatch):
    new, legacy = areas(tmp_path, monkeypatch)
    (legacy / "old_run").mkdir(parents=True)
    assert sc.run_root({"attempt": "old_run"}) == legacy / "old_run"
    assert sc.run_root({"attempt": "old_run"}, sc.executions_root()) == legacy / "old_run"
    named = tmp_path / "named"
    assert sc.run_root({"attempt": "old_run"}, named) == named / "old_run"
    assert sc.run_root({"attempt": "old_run", "sealed_record": "/data/groups/x"}) == Path("/data/groups/x")
