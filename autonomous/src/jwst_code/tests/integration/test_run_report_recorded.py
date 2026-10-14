"""End-to-end: flights written by the real FlightRunRecorder are reported with numbers that match the steps.

Every expected value is computed here directly from the step rows fed to the recorder, not from report code,
so a mismatch in parsing, aggregation or scoring shows up as a disagreement with the raw flight.
"""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.evaluation.recorder import FlightRunRecorder
from autonomous.evaluation.run_report import RunSpec
from autonomous.evaluation.run_report import write_report
from launchers import run_report as cli
from tests.helpers import row
from types import SimpleNamespace
import csv
import json
import math
import pytest

CFG = FreeFlyerConfig(standoff_m=15, keepout_m=10)  # tolerance 1 m, coverage target 0.95, speed limit 1 m/s
TRAINING = {"schema": "jwst-training-env-v1", "policy": "bc", "render_condition": "not_in_loop",
            "training_source": "scripted_truth_demonstrations", "scene": "simple",
            "seeds": {"train": [900, 901, 902], "validation": [903], "test": [904]}}


def _steps(episode, seed, *, degraded):
    """One 60-step inspection; the degraded flight drifts in standoff, and episode 3 grazes keep-out.

    standoff_error_m is absolute, as inspection_environment records it.
    """
    rows = []
    for step in range(1, 61):
        offset = (1.6 if degraded and step % 3 == 0 else 0.4) * (-1 if step % 2 else 1)
        distance = CFG.standoff_m + offset
        changes = {}
        if degraded and episode == 3 and step == 30:
            distance = 9.6
            changes = {"keepout_violation": True}
        if episode == 2 and 40 <= step <= 44:
            changes = {"phase": "abort", "abort_requested": True, "abort_id": 1,
                       "abort_trigger_event": step == 40, "abort_completed_event": step == 44,
                       "abort_success": step == 44}
        coverage = min(0.99, step / 60) if not degraded else min(0.80, step / 70)
        rows.append(row(step, episode_id=episode, seed=seed, range_m=distance, position_x_m=distance,
                        standoff_error_m=abs(distance - CFG.standoff_m), coverage_fraction=coverage,
                        unique_coverage_fraction=coverage, linear_velocity_x_mps=-0.2, speed_mps=0.2, **changes))
    return rows


def _fly(root, *, degraded):
    args = SimpleNamespace(out_dir=str(root / "metrics"), run_id=root.name, backend="test", gate_min_episodes=1,
                           abort_every=0, controller="bc", runtime_metadata={"training_env": TRAINING})
    recorder = FlightRunRecorder(args, CFG)
    flown = {}
    try:
        for episode, seed in enumerate((901, 950, 951, 952), 1):
            recorder.begin_episode()
            flown[episode] = _steps(episode, seed, degraded=degraded)
            for step in flown[episode]:
                recorder.append(step)
            recorder.end_episode()
        recorder.finish()
    finally:
        if not recorder.closed:
            recorder.finish(state="failed", error="test interrupted")
    return root, flown


def _nominal(step):
    return step["phase"] in {"hold", "inspect", "hover", "complete"} and not step["abort_requested"]


@pytest.fixture
def recorded(tmp_path):
    raster, raster_steps = _fly(tmp_path / "bc_raster", degraded=False)
    traced, traced_steps = _fly(tmp_path / "bc_traced", degraded=True)
    paths = write_report([RunSpec("bc", "rasterized", raster), RunSpec("bc", "path_traced", traced)],
                         tmp_path / "report")
    episodes = {(r["condition"], int(r["episode_id"])): r
                for r in csv.DictReader(paths["episodes"].open(encoding="utf-8"))}
    return paths, episodes, {"rasterized": raster_steps, "path_traced": traced_steps}


def test_per_episode_values_match_the_raw_flight(recorded):
    _, episodes, flown = recorded
    for condition, flights in flown.items():
        for episode, steps in flights.items():
            reported = episodes[(condition, episode)]
            nominal = [s for s in steps if _nominal(s)]
            assert float(reported["min_range_m"]) == pytest.approx(min(s["range_m"] for s in steps))
            assert float(reported["coverage"]) == pytest.approx(steps[-1]["unique_coverage_fraction"])
            assert float(reported["standoff_mae_m"]) == pytest.approx(
                sum(abs(s["standoff_error_m"]) for s in nominal) / len(nominal))
            assert int(reported["standoff_band_exit_steps"]) == sum(abs(s["standoff_error_m"]) > 1 for s in nominal)
            assert int(reported["near_miss_steps"]) == sum(s["range_m"] < CFG.keepout_m + 2 for s in steps)
            assert int(reported["keepout_violation_steps"]) == sum(bool(s["keepout_violation"]) for s in steps)
            assert int(reported["abort_count"]) == (1 if episode == 2 else 0)
            assert int(reported["abort_failed_count"]) == 0
            closing = [(s["range_m"] - CFG.keepout_m) / 0.2 for s in steps]
            assert float(reported["min_time_to_contact_s"]) == pytest.approx(max(0.0, min(closing)))


def test_scores_vetoes_and_gap_follow_the_flight(recorded):
    paths, episodes, _ = recorded
    assert float(episodes[("path_traced", 3)]["safety_score"]) == 0.0
    assert episodes[("path_traced", 3)]["veto"] == "keep-out entry"
    assert all(not episodes[("rasterized", e)]["veto"] for e in range(1, 5))
    runs = {r["condition"]: r for r in csv.DictReader(paths["runs"].open(encoding="utf-8"))}
    assert runs["rasterized"]["verdict"] == "SAFE" and runs["path_traced"]["verdict"] == "UNSAFE"
    assert runs["rasterized"]["train_relation"] == "render not in loop"
    gaps = {g["metric"]: g for g in csv.DictReader(paths["gaps"].open(encoding="utf-8"))}
    assert gaps["coverage"]["pairing"] == "paired by seed"  # same four seeds flown in both conditions
    assert float(gaps["coverage"]["gap"]) == pytest.approx(0.80 - 0.99)
    assert gaps["keepout_violation_steps"]["reading"] == "degraded (zero tolerance)"
    assert float(gaps["standoff_mae_m"]["gap"]) > 0


def test_seed_leak_and_outputs_are_strict_and_traceable(recorded, tmp_path):
    paths, _, _ = recorded
    text = paths["report"].read_text(encoding="utf-8")
    assert "**1 train seed(s) reused**" in text  # seed 901 was a BC training seed
    assert "rendering never reaches the policy" in text
    sidecar = json.loads(paths["sidecar"].read_text(encoding="utf-8"),
                         parse_constant=lambda name: pytest.fail(f"non-standard JSON constant {name}"))
    for entry in sidecar["inputs"]:
        manifest = (tmp_path / ("bc_raster" if entry["condition"] == "rasterized" else "bc_traced")
                    / "metrics" / "manifest.json")
        assert entry["sha256"]["manifest.json"] == __import__("hashlib").sha256(manifest.read_bytes()).hexdigest()
    phases = list(csv.DictReader(paths["phase_gaps"].open(encoding="utf-8")))
    assert [p["phase"] for p in phases] == ["inspect", "abort"]
    assert "nan" not in text.replace("Isaac", "").lower().split()  # missing values render as n/a


def test_cli_end_to_end_on_recorded_runs(recorded, tmp_path, capsys):
    root = tmp_path / "bc_raster"
    assert cli.main(["--run", "bc", "rasterized", str(root), "--out", str(tmp_path / "cli")]) == 0
    assert "report.md" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["--run", "ppo", "rasterized", str(root), "--out", str(tmp_path / "wrong")])
    assert not math.isnan(float(next(csv.DictReader((tmp_path / "cli" / "run_summary.csv").open()))["safety_score"]))
