"""J.2 R2P campaign: per-cell attempts, resume after interruption, retries, failure accounting and finalize."""

from autonomous.evaluation import r2p_campaign as rc
from pathlib import Path
import json
import time
import pytest


CONFIG = {"name": "t", "max_tries": 2, "cells": [
    {"id": "scripted-nominal", "pairs": 1, "policy": "scripted", "knobs": {"R2P_EPISODES": 2}},
    {"id": "scripted-delay", "pairs": 1, "policy": "scripted", "knobs": {"R2P_OBSERVATION_DELAY_STEPS": 50}},
]}


class FakeHarness:
    """Mimic plan / r2p_pairs.sbatch / receipt on disk. `fail_arms` cells never get their path_traced arm accepted."""

    def __init__(self, *, fail_arms=(), fail_plan=(), invalid=(), interrupt=(), refuse=(), tainted=()):
        self.fail_arms, self.fail_plan, self.invalid, self.interrupt = set(fail_arms), set(fail_plan), set(invalid), set(interrupt)
        self.refuse, self.tainted = set(refuse), set(tainted)   # receipt: refused (exit 3) / only the job's accounting failed
        self.calls = []

    def __call__(self, argv, env, log_path):
        root = Path(env["R2P_RUN_ROOT"])
        cell = root.name
        self.calls.append((cell, argv[-1] if argv[0] == "bash" else argv[3]))
        if "plan" in argv:
            if cell in self.fail_plan:
                return 1, "plan refuses"
            n = 1
            while (root / f"r2p_{n}").exists():                       # the real harness mints fresh attempt ids
                n += 1
            attempt = root / f"r2p_{n}"
            (attempt / "pairs" / "p1").mkdir(parents=True)
            (attempt / "plan.json").write_text(json.dumps({"pairs": [{"arms": [{"arm": "rasterized"}, {"arm": "path_traced"}]}]}))
            return 0, f"plan done\nATTEMPT_ROOT={attempt}\n"
        if argv[0] == "bash":
            attempt = Path(argv[-1])
            for arm in ("rasterized", "path_traced"):
                folder = attempt / "pairs" / "p1" / arm
                if (folder / "arm_receipt.json").exists() and json.loads((folder / "arm_receipt.json").read_text())["accepted"]:
                    continue                                        # R2P_SKIP_COMPLETED
                folder.mkdir(parents=True, exist_ok=True)
                ok = not (arm == "path_traced" and (cell in self.fail_arms or cell in self.interrupt))
                (folder / "arm_receipt.json").write_text(json.dumps({"accepted": ok}))
                if cell in self.interrupt and arm == "path_traced":
                    self.interrupt.discard(cell)
                    self.stop = True
            # the in-job collect step leaves a provisional report: the accounting check cannot run yet
            (attempt / "exports").mkdir(exist_ok=True)
            (attempt / "exports" / "validation_report.json").write_text(json.dumps(
                {"overall": "fail", "checks": [{"name": "clean_headless_export", "status": "not_run"}]}))
            return 0, ""
        attempt = Path(argv[-1])                                    # receipt
        if cell in self.refuse:
            return 3, "receipt refuses: accounting states include non-final"      # nothing written
        (attempt / "exports").mkdir(exist_ok=True)
        if cell in self.tainted:
            report = {"overall": "fail", "checks": [{"name": "clean_headless_export", "status": "fail"},
                                                    {"name": "native.schema", "status": "pass"}]}
        elif cell in self.invalid:
            report = {"overall": "fail", "checks": [{"name": "native.schema", "status": "fail"}]}
        else:
            report = {"overall": "pass", "checks": [{"name": "clean_headless_export", "status": "pass"}]}
        (attempt / "exports" / "validation_report.json").write_text(json.dumps(report))
        return (0 if report["overall"] == "pass" else 1), ""


def _run(root, harness, **kw):
    return rc.run_cells(root, harness, Path("/x/autonomous/src"), python="py", log=lambda _: None, **kw)


@pytest.mark.parametrize("change,message", [
    ({"cells": []}, "non-empty"),
    ({"cells": [CONFIG["cells"][0], CONFIG["cells"][0]]}, "unique"),
    ({"cells": [{**CONFIG["cells"][0], "id": "bad id"}]}, "id of letters"),
    ({"cells": [{**CONFIG["cells"][0], "pairs": 0}]}, "pairs"),
    ({"cells": [{**CONFIG["cells"][0], "knobs": {"R2P_RUN_ROOT": "/tmp"}}]}, "per-cell isolation"),
    ({"cells": [{**CONFIG["cells"][0], "knobs": {"SEED": 1}}]}, "R2P_"),
])
def test_invalid_configs_are_refused(change, message):
    assert any(message in p for p in rc.validate_config({**CONFIG, **change}))


def test_init_is_idempotent_and_refuses_a_different_campaign(tmp_path):
    rc.init_campaign(tmp_path, CONFIG)
    rc.init_campaign(tmp_path, CONFIG)
    with pytest.raises(ValueError, match="different campaign"):
        rc.init_campaign(tmp_path, {**CONFIG, "max_tries": 3})


def test_every_cell_gets_its_own_attempt_and_finalize_validates(tmp_path):
    rc.init_campaign(tmp_path, CONFIG)
    result = _run(tmp_path, FakeHarness())
    assert result["counts"] == {"ran": 2} and result["failed"] == {}
    attempts = [rc.cell_state(tmp_path, c["id"])["attempt"] for c in CONFIG["cells"]]
    assert all(Path(a).parent == tmp_path / "cells" / c["id"] for a, c in zip(attempts, CONFIG["cells"]))
    final = rc.finalize(tmp_path, FakeHarness(), python="py", log=lambda _: None)
    assert final["counts"] == {"validated": 2}


def test_rerun_skips_finished_cells(tmp_path):
    rc.init_campaign(tmp_path, CONFIG)
    _run(tmp_path, FakeHarness())
    again = FakeHarness()
    _run(tmp_path, again)
    assert again.calls == []


def test_interrupted_cell_resumes_the_same_attempt_without_reflying_accepted_arms(tmp_path):
    rc.init_campaign(tmp_path, CONFIG)
    first = FakeHarness(interrupt={"scripted-nominal"})
    first.stop = False
    _run(tmp_path, first, should_stop=lambda: first.stop)
    state = rc.cell_state(tmp_path, "scripted-nominal")
    assert state["state"] == "planned" and "interrupted" in state["detail"]
    raster = Path(state["attempt"]) / "pairs" / "p1" / "rasterized" / "arm_receipt.json"
    before = raster.stat().st_mtime_ns
    second = FakeHarness()
    _run(tmp_path, second)
    assert rc.cell_state(tmp_path, "scripted-nominal")["attempt"] == state["attempt"]     # same attempt
    assert raster.stat().st_mtime_ns == before                                           # accepted arm not reflown
    assert rc.summary(tmp_path)["counts"] == {"ran": 2}


def test_a_failing_cell_is_retried_in_the_same_job_then_marked_failed_and_others_continue(tmp_path):
    rc.init_campaign(tmp_path, CONFIG)
    harness = FakeHarness(fail_arms={"scripted-delay"})
    _run(tmp_path, harness)                                                              # both tries in one run
    result = rc.summary(tmp_path)
    assert result["counts"] == {"ran": 1, "failed": 1}
    assert "1/2 arms accepted" in result["failed"]["scripted-delay"]
    assert len(rc.cell_state(tmp_path, "scripted-delay")["attempts"]) == 2               # a fresh attempt per try


def test_plan_failure_and_invalid_receipt_are_reported_not_dropped(tmp_path):
    rc.init_campaign(tmp_path, {**CONFIG, "max_tries": 1})
    _run(tmp_path, FakeHarness(fail_plan={"scripted-delay"}))
    rc.finalize(tmp_path, FakeHarness(invalid={"scripted-nominal"}), python="py", log=lambda _: None)
    failed = rc.summary(tmp_path)["failed"]
    assert set(failed) == {"scripted-delay", "scripted-nominal"}
    assert "native.schema" in failed["scripted-nominal"] and "plan exit 1" in failed["scripted-delay"]


def test_finalize_defers_a_refused_receipt_and_validates_it_later(tmp_path):
    # Slurm accounting lags the job's end; a refused receipt must not read the provisional report as a failure.
    rc.init_campaign(tmp_path, CONFIG)
    _run(tmp_path, FakeHarness())
    rc.finalize(tmp_path, FakeHarness(refuse={"scripted-nominal"}), python="py", log=lambda _: None)
    state = rc.cell_state(tmp_path, "scripted-nominal")
    assert state["state"] == "ran" and state["receipt_exit"] == 3 and "deferred" in state["detail"]
    assert rc.summary(tmp_path)["counts"] == {"ran": 1, "validated": 1}
    rc.finalize(tmp_path, FakeHarness(), python="py", log=lambda _: None)
    assert rc.summary(tmp_path)["counts"] == {"validated": 2}


def test_a_receipt_failing_only_on_the_jobs_accounting_sends_the_cell_back_for_a_fresh_attempt(tmp_path):
    rc.init_campaign(tmp_path, CONFIG)
    _run(tmp_path, FakeHarness())
    rc.finalize(tmp_path, FakeHarness(tainted={"scripted-delay"}), python="py", log=lambda _: None)
    state = rc.cell_state(tmp_path, "scripted-delay")
    assert state["state"] == "pending" and state["tries"] == 1 and "accounting" in state["last_error"]
    _run(tmp_path, FakeHarness())                                                        # a fresh attempt
    assert len(rc.cell_state(tmp_path, "scripted-delay")["attempts"]) == 2
    rc.finalize(tmp_path, FakeHarness(), python="py", log=lambda _: None)
    assert rc.summary(tmp_path)["counts"] == {"validated": 2}


def test_no_cell_starts_when_less_than_a_cell_budget_remains_before_the_jobs_end(tmp_path):
    rc.init_campaign(tmp_path, CONFIG)
    logs = []
    result = rc.run_cells(tmp_path, FakeHarness(), Path("/x/autonomous/src"), python="py", log=logs.append,
                          deadline_unix=time.time() + 60, budget_s=600)                  # 1 min left, 10 min needed
    assert result["counts"] == {"pending": 2} and any("end time" in line for line in logs)
    result = rc.run_cells(tmp_path, FakeHarness(), Path("/x/autonomous/src"), python="py", log=logs.append,
                          deadline_unix=time.time() + 3600, budget_s=600)
    assert result["counts"] == {"ran": 2}
    assert all(rc.cell_state(tmp_path, c)["duration_s"] >= 0 for c in ("scripted-nominal", "scripted-delay"))
    assert rc.cell_budget_s(tmp_path) == rc.DEFAULT_CELL_BUDGET_S                       # fake cells are instant


def test_cell_knobs_reach_the_harness_with_a_per_cell_run_root(tmp_path):
    rc.init_campaign(tmp_path, CONFIG)
    seen = []

    def spy(argv, env, log):
        seen.append(env)
        return FakeHarness()(argv, env, log)
    _run(tmp_path, spy)
    nominal = seen[0]
    assert nominal["R2P_EPISODES"] == "2" and nominal["R2P_CONTROLLER"] == "scripted"
    assert nominal["R2P_RUN_ROOT"] == str(tmp_path / "cells" / "scripted-nominal")
