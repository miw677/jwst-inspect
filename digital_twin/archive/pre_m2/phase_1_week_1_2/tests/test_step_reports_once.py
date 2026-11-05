"""One step, one place on the bar, however many times it reports itself in one execution.

A resumed run restores brdf_calibration from a checkpoint (which reports) and then runs the unguarded tail of
that same step (which measures and reports), so a bar sized to 65 steps ended at 67/65 and two steps held two
timing rows apiece.
"""
from __future__ import annotations

import re
import time
import types

import nbsource


def step_done_under_test():
    """The notebook's own step_done, over stand-ins for the bar, the clock and the telemetry it touches."""
    _index, cell = nbsource.cell_containing("def step_done(")
    start = cell.index("def step_done(")
    end = cell.index("def step_progress(")
    source = cell[start:end]

    class Bar:
        def __init__(self, total):
            self.n, self.total, self.postfix = 0, total, ""

        def update(self, count):
            self.n += count

        def set_postfix_str(self, text, refresh=False):
            self.postfix = text

    logged = []
    namespace = {
        "time": time, "PBAR": Bar(65), "STEP_TIMES": [], "STEP_ORIGIN": {}, "_LAST_STEP_T": time.time(),
        "PIPELINE_STEPS": ["tex_inventory", "tex_convert", "brdf_calibration", "physics_authoring", "brdf_factorial"],
        "TEL": types.SimpleNamespace(phase="measure"), "utc_now": lambda: "2026-08-09T00:00:00+00:00",
        "mlflow_parent_metric": lambda *a, **k: None,
        "logger": types.SimpleNamespace(info=logged.append),
    }
    exec(source, namespace)
    return namespace, logged


def test_a_restored_step_that_then_measures_advances_the_bar_once():
    namespace, _logged = step_done_under_test()
    step_done = namespace["step_done"]
    step_done("brdf_calibration", resumed_from_checkpoint="2026-08-09T03:24:36+00:00")
    step_done("brdf_calibration", eccentricities=7, response_r2=0.99962)
    assert namespace["PBAR"].n == 1, "the bar counted one step twice, which is how a 65-step run reported 67"
    assert len(namespace["STEP_TIMES"]) == 1, "the step holds two timing rows, and every table that reads them double-counts it"


def test_the_measured_report_is_the_one_that_survives():
    namespace, _logged = step_done_under_test()
    step_done = namespace["step_done"]
    step_done("brdf_factorial", resumed_from_checkpoint="2026-08-09T07:14:12+00:00")
    step_done("brdf_factorial", cells=16, r2=0.9952)
    row = namespace["STEP_TIMES"][0]
    assert row["origin"] == "measured", "the row still says the numbers were restored when this process measured them"
    assert namespace["STEP_ORIGIN"]["brdf_factorial"] == "measured", \
        "registry rows and figure sidecars stamped after this would claim a restored origin"


def test_the_step_keeps_its_place_and_its_time():
    namespace, _logged = step_done_under_test()
    step_done = namespace["step_done"]
    step_done("tex_convert", files=12)
    step_done("brdf_calibration", resumed_from_checkpoint="2026-08-09T03:24:36+00:00")
    time.sleep(0.05)
    step_done("brdf_calibration", eccentricities=7)
    step_done("physics_authoring", colliders=31)
    orders = [(row["step"], row["order"]) for row in namespace["STEP_TIMES"]]
    assert orders == [("tex_convert", 1), ("brdf_calibration", 2), ("physics_authoring", 3)], \
        "the steps no longer sit in the order they finished"
    assert namespace["STEP_TIMES"][1]["elapsed_s"] >= 0.05, \
        "the tail's own time was dropped, so the step looks free on a resumed run"


def test_a_first_report_is_untouched():
    namespace, logged = step_done_under_test()
    namespace["step_done"]("tex_inventory", textures=118)
    row = namespace["STEP_TIMES"][0]
    assert (row["step"], row["order"], row["origin"]) == ("tex_inventory", 1, "measured")
    assert namespace["PBAR"].n == 1
    assert re.match(r"step tex_inventory done \(1/65\)", logged[0]), "the line the log and the watchdog read changed shape"


def test_the_second_report_says_so_in_the_log():
    namespace, logged = step_done_under_test()
    step_done = namespace["step_done"]
    step_done("brdf_calibration", resumed_from_checkpoint="2026-08-09T03:24:36+00:00")
    step_done("brdf_calibration", eccentricities=7)
    assert logged[-1].startswith("step brdf_calibration done (1/65)"), \
        "the second report claims a position on the bar the step does not hold"


def test_the_registry_total_is_what_a_full_run_can_reach():
    _index, cell = nbsource.cell_containing("PBAR = tqdm(total=len(PIPELINE_STEPS)")
    assert "total=len(PIPELINE_STEPS)" in cell, "the bar is no longer sized to the registry"
