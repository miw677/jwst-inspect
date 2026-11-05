from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from dtlib.fault_pack import (
    budget_report,
    core_coverage_report,
    private_paths,
    rebase_capture_close_receipt,
    rebase_fault_plan_units,
    rebase_temporal_run_summary,
    resolve_run,
    sha256_file,
    validate_temporal_command,
    visual_label,
)

PACKAGE = Path(__file__).resolve().parents[1]


def sample(status, footprint=34.0, threshold=2.0, damage=64, contrast=12, purpose="closeup"):
    return {"id": f"x_{purpose}", "purpose": purpose, "detectability": {"status": status, "projected_footprint_px": footprint, "resolvable_threshold_px": threshold,
                                                                          "damage_pixels": damage, "contrast_pixels": contrast}}


def test_below_resolution_outranks_a_visible_measurement():
    with pytest.raises(ValueError, match="below resolution must win"):
        visual_label(sample("visible", footprint=1.0))
    assert visual_label(sample("below_resolution", footprint=0.5, purpose="below_resolution"))["as_declared"] is True


def test_occluded_is_kept_and_never_positive():
    label = visual_label(sample("occluded", damage=0, contrast=0, purpose="occlusion_control"))
    assert label["status"] == "occluded" and label["observable_positive"] is False and label["as_declared"] is True


def test_visible_needs_measured_contrast_and_unknown_states_are_refused():
    with pytest.raises(ValueError, match="without damage and contrast"):
        visual_label(sample("visible", contrast=0))
    with pytest.raises(ValueError, match="unknown visibility status"):
        visual_label(sample("measured"))
    assert visual_label(sample("unresolved"))["as_declared"] is False


def test_budget_report_names_short_cells():
    registry = yaml.safe_load((PACKAGE / "config/targets/roman/fault_registry.yaml").read_text())
    achieved = {"visual": {f: dict.fromkeys(registry["severity_bands"], 4) for f in registry["families"]["visual"]},
                "temporal": {f: dict.fromkeys(fam["bands"], 100) for f, fam in registry["families"]["temporal"].items()}}
    assert budget_report(registry, achieved)["all_met"] is True
    achieved["temporal"]["power_deviation"]["severe"] = 99
    report = budget_report(registry, achieved)
    assert not report["all_met"] and report["short_cells"] == [{"group": "temporal", "family": "power_deviation", "severity": "severe", "frozen": 100, "achieved": 99, "met": False}]


def test_private_paths_and_run_resolution(tmp_path):
    assert private_paths('{"a": "/data/scratch/alice/x", "b": "/data/shared/assets/y", "c": "/home/bob/z"}') == ["/data/scratch/alice", "/home/bob"]
    attempt = tmp_path / "scratch" / "run_a"
    attempt.mkdir(parents=True)
    (attempt / "attempt.json").write_text(json.dumps({"id": "run_a"}))
    records = tmp_path / "records"
    assert resolve_run(attempt, records, "s")["sealed"] is False
    sealed = records / "runs" / "s" / "run_a"
    (sealed / "attempt").mkdir(parents=True)
    (sealed / "seal.json").write_text("{}")
    resolved = resolve_run(attempt, records, "s")
    assert resolved["sealed"] is True and resolved["root"] == sealed / "attempt"



def test_capture_close_receipt_rebases_and_verifies_its_report(tmp_path):
    output_root = tmp_path / "outputs"
    report = output_root / "renders" / "sunshield_backlit" / "capture_report.json"
    report.parent.mkdir(parents=True)
    report.write_text("{}", encoding="utf-8")
    receipt = report.with_name("capture_report.close.json")
    receipt.write_text(json.dumps({"report": str(report), "report_sha256": sha256_file(report)}), encoding="utf-8")

    rebased = rebase_capture_close_receipt(receipt, output_root)

    assert rebased["report"] == "renders/sunshield_backlit/capture_report.json"
    assert not private_paths(json.dumps(rebased))
    receipt.write_text(json.dumps({"report": str(tmp_path / "outside.json"), "report_sha256": sha256_file(report)}), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes the packaged outputs"):
        rebase_capture_close_receipt(receipt, output_root)


def test_fault_plan_unit_command_paths_are_rebased_and_verified(tmp_path):
    output_root = tmp_path / "outputs"
    command = output_root / "commands" / "jwst" / "fault.json"
    command.parent.mkdir(parents=True)
    command.write_text("{}", encoding="utf-8")
    plan = output_root / "plan" / "units.jsonl"
    plan.parent.mkdir(parents=True)
    healthy = {"unit_id": "healthy-0", "kind": "healthy"}
    faulted = {"unit_id": "fault-0", "kind": "faulted", "command_path": str(command)}
    plan.write_text("\n".join(json.dumps(row) for row in (healthy, faulted)) + "\n", encoding="utf-8")

    rebased = rebase_fault_plan_units(plan, output_root)
    rows = [json.loads(line) for line in rebased.splitlines()]

    assert rows[0] == healthy
    assert rows[1]["command_path"] == "commands/jwst/fault.json"
    assert not private_paths(rebased)
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    plan.write_text(json.dumps({"unit_id": "fault-0", "kind": "faulted", "command_path": str(outside)}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="command escapes the packaged outputs"):
        rebase_fault_plan_units(plan, output_root)


def test_temporal_run_summary_paths_are_portable(tmp_path):
    attempt = tmp_path / "scratch" / "temporal_attempt"
    output_root = attempt / "outputs"
    output_root.mkdir(parents=True)
    (output_root / "episodes_index.parquet").write_bytes(b"parquet")
    (output_root / "detection_summary.csv").write_text("target\njwst\n", encoding="utf-8")
    summary_path = output_root / "run_summary.json"
    summary_path.write_text(json.dumps({
        "attempt": str(attempt),
        "episodes_index": str(output_root / "episodes_index.parquet"),
        "detection_summary": str(output_root / "detection_summary.csv"),
    }), encoding="utf-8")

    rebased = rebase_temporal_run_summary(summary_path, output_root)

    assert rebased == {
        "episodes_index": "episodes_index.parquet",
        "detection_summary": "detection_summary.csv",
        "attempt_id": "temporal_attempt",
    }
    assert not private_paths(json.dumps(rebased))

    summary_path.write_text(json.dumps({
        "attempt": str(attempt),
        "episodes_index": str(tmp_path / "outside.parquet"),
        "detection_summary": str(output_root / "detection_summary.csv"),
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="episodes_index escapes"):
        rebase_temporal_run_summary(summary_path, output_root)


def _core_fixture():
    registry = {
        "target": "jwst", "status": "pilot", "severity_bands": {"minor": {}, "moderate": {}, "severe": {}},
        "no_fault": {"truth": {"fault_present": False}},
        "sample_budget": {"status": "frozen", "visual": {"variants_per_cell": {"value": 1},
                          "matched_pairs_per_variant": ["closeup", "reference", "occlusion_control", "below_resolution"]},
                          "temporal": {"episodes_per_cell": {"value": 2}, "horizon_s": {"value": 1800.0}}},
        "families": {"visual": {"tear": {}}, "temporal": {"bias": {"bands": {"minor": {}, "moderate": {}, "severe": {}}}}},
    }
    handoffs = {}
    for severity in registry["severity_bands"]:
        samples = {}
        for purpose, state in (("closeup", "visible"), ("reference", "visible"),
                               ("occlusion_control", "occluded"), ("below_resolution", "below_resolution")):
            sample_id = f"tear_{purpose}"
            samples[sample_id] = {"id": sample_id, "family": "tear", "purpose": purpose, "physical_damage_present": True,
                                  "healthy_view": "healthy", "damaged_view": "damaged", "truth_record": "truth/tear.json",
                                  "detectability": {"status": state, "projected_footprint_px": 34 if state != "below_resolution" else 0.5,
                                                    "resolvable_threshold_px": 2, "damage_pixels": 64, "contrast_pixels": 12}}
        handoffs[severity] = {"schema": "g1_12s_group2_handoff_v2", "target": "jwst", "severity": severity,
                              "samples": samples, "missing_controls": []}
    temporal = []
    for episode in range(2):
        temporal.append({"target": "jwst", "kind": "healthy", "episode": episode, "start_index": episode,
                         "start_et": episode * 2000.0, "end_et": episode * 2000.0 + 1800.0})
        for severity in registry["families"]["temporal"]["bias"]["bands"]:
            temporal.append({"target": "jwst", "kind": "faulted", "family": "bias", "severity": severity, "episode": episode,
                             "unit_id": f"bias_{severity}_{episode}", "record": "truth.json", "start_index": episode,
                             "start_et": episode * 2000.0, "end_et": episode * 2000.0 + 1800.0, "inertial_parquet": "inertial.parquet",
                             "state_parquet": "state.parquet", "command": "command.json"})
    return registry, handoffs, temporal


def test_core_coverage_report_requires_the_complete_core():
    registry, handoffs, temporal = _core_fixture()
    report = core_coverage_report(registry, handoffs, temporal)
    assert report["status"] == "complete"
    assert report["all_met"] is True
    assert len(report["cells"]) == 6

    handoffs["minor"]["samples"]["tear_closeup"]["detectability"]["status"] = "unresolved"
    assert core_coverage_report(registry, handoffs, temporal)["all_met"] is True
    del handoffs["severe"]["samples"]["tear_below_resolution"]
    with pytest.raises(ValueError, match="needs one below_resolution pair"):
        core_coverage_report(registry, handoffs, temporal)


def test_core_coverage_report_requires_one_healthy_control_per_episode():
    registry, handoffs, temporal = _core_fixture()
    temporal = [row for row in temporal if not (row["kind"] == "healthy" and row["episode"] == 1)]
    report = core_coverage_report(registry, handoffs, temporal)
    assert report["status"] == "incomplete"
    assert report["cells_missing_healthy_controls"]



def test_core_coverage_report_rejects_temporal_rows_shorter_than_frozen_horizon():
    registry, handoffs, temporal = _core_fixture()
    temporal[0]["end_et"] -= 1
    with pytest.raises(ValueError, match="does not cover the frozen 1800.0-second horizon"):
        core_coverage_report(registry, handoffs, temporal)


def test_temporal_command_is_checked_against_registered_physics_bounds():
    registry = {"truth_access": {"register_field": "simulator_truth.damage_labels"},
                "families": {"temporal": {"power_deviation": {
                    "kind": "inspector_fault", "channel": "power", "parameter": {"name": "power_scale"},
                    "bands": {"minor": {"min": 1.1, "max": 1.5}},
                    "onset": {"min_fraction": 0.1, "max_fraction": 0.6},
                    "duration": {"min_fraction": 0.2, "max_fraction": 0.9},
                }}}}
    command = {"family": "power_deviation", "kind": "inspector_fault", "channel": "power", "severity": "minor",
               "truth_access": "simulator_truth.damage_labels", "power_scale": 1.3, "horizon_s": 1800,
               "onset_s": 500, "duration_s": 700}
    checked = validate_temporal_command(registry, command)
    assert checked["causal_check"] == "parameter_and_window_within_registered_bounds"
    command["power_scale"] = 1.6
    with pytest.raises(ValueError, match="outside"):
        validate_temporal_command(registry, command)



def test_core_coverage_report_rejects_unmatched_counterfactual_start():
    registry, handoffs, temporal = _core_fixture()
    next(row for row in temporal if row["kind"] == "faulted")["start_index"] = 999
    report = core_coverage_report(registry, handoffs, temporal)
    assert report["status"] == "incomplete"
    assert report["counterfactual_pair_mismatches"]
