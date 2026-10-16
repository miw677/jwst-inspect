"""Tests for interface/group2/u2_handoff.py: generation, validation, consumer example and negative cases."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from interface.group2 import u2_handoff as u2
from interface.group2 import u2_validation as validation

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[3]
SMALL = {"seed": 7, "max_steps": 60, "fault_onset_step": 30, "fault_duration_steps": 5}


# ---- fixtures ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def package(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("u2") / "pkg"
    u2.generate(out, **SMALL, source_revision="test-revision", source_branch="test")
    return out


def _rewrite_hashes(package_dir: Path) -> None:
    """After mutating a fixture file, refresh manifest hashes so semantic checks, not integrity, are exercised."""
    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    for rel in list(manifest["file_sha256"]):
        manifest["file_sha256"][rel] = u2.sha256_file(package_dir / rel)
    (package_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _mutate_csv(path: Path, edit) -> None:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        header, rows = list(reader.fieldnames), list(reader)
    header, rows = edit(header, rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _copy(package: Path, tmp_path: Path) -> Path:
    target = tmp_path / "mutated"
    shutil.copytree(package, target)
    return target


def _failed_checks(package_dir: Path) -> set[str]:
    return {check for check, _, _ in u2.validate_package(package_dir).failed}


# ---- positive path ----------------------------------------------------------------------------------
def test_generated_package_passes_validator(package):
    report = u2.validate_package(package)
    assert not report.failed, report.text()
    skipped = {check for check, status, _ in report.entries if status == "SKIP"}
    assert "package.external_contract_compliance" in skipped  # a local pass is not receiving-team acceptance


def test_package_layout_and_streams(package):
    for fixture in (u2.NOMINAL_DIR, u2.FAULT_DIR):
        for file in u2.FIXTURE_FILES:
            assert (package / fixture / file).is_file()
    assert (package / u2.CONTRACT_RELATIVE).is_file()
    assert (package / u2.TOOL_RELATIVE).is_file()
    assert (package / u2.VALIDATOR_RELATIVE).is_file()
    assert (package / "README.md").is_file()
    assert not (package / u2.NOMINAL_DIR / "fault.json").exists()
    assert (package / u2.FAULT_DIR / "fault.json").is_file()
    header, _ = u2.read_csv(package / u2.NOMINAL_DIR / "observations.csv")
    assert not set(header) & set(u2.TRUTH_KINEMATIC_COLUMNS)


def test_manifest_declares_provenance_and_no_acceptance(package):
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_revision"]["commit"] == "test-revision"
    assert manifest["generation"]["measured_simulator_output"] is False
    assert manifest["acceptance"]["acceptance_receipt"] == "not issued"
    assert all("UNVERIFIED" in value for value in manifest["external_contracts"].values())
    assert manifest["package_version"] == "v0.2-provisional"
    assert set(manifest["source_files_sha256"]) >= {
        "autonomous/environment/definitions.py", "autonomous/environment/inspection_environment.py",
        "autonomous/controllers/scripted_controller.py",
    }
    for rel, digest in manifest["file_sha256"].items():
        assert u2.sha256_file(package / rel) == digest


def test_fault_window_rows_are_blank_and_zero_order_held(package):
    _, obs = u2.read_csv(package / u2.FAULT_DIR / "observations.csv")
    fault = json.loads((package / u2.FAULT_DIR / "fault.json").read_text(encoding="utf-8"))
    window = range(fault["onset_step"], fault["cleared_step"])
    for row in obs:
        step = int(row["step"])
        if step in window:
            assert row["obs_valid"] == "0" and row["receipt_time_s"] == ""
            assert all(row[c] == "" for c in u2.OBS_FIELD_NAMES)
            assert int(row["controller_input_step"]) == fault["onset_step"] - 1
        else:
            assert row["obs_valid"] == "1" and int(row["controller_input_step"]) == step
    _, events = u2.read_csv(package / u2.FAULT_DIR / "events.csv")
    assert [int(r["step"]) for r in events if r["event_type"] == "fault_onset"] == [fault["onset_step"]]
    assert [int(r["step"]) for r in events if r["event_type"] == "fault_cleared"] == [fault["cleared_step"]]


def test_nominal_and_fault_share_history_before_onset(package):
    _, nominal = u2.read_csv(package / u2.NOMINAL_DIR / "truth_state.csv")
    _, faulted = u2.read_csv(package / u2.FAULT_DIR / "truth_state.csv")
    onset = SMALL["fault_onset_step"]
    assert nominal[: onset + 1] == faulted[: onset + 1]
    assert nominal[-1] != faulted[-1]  # the held controller input changes the later trajectory


def test_commanded_versus_applied_and_next_state(package):
    _, cmds = u2.read_csv(package / u2.NOMINAL_DIR / "commands.csv")
    _, truth = u2.read_csv(package / u2.NOMINAL_DIR / "truth_state.csv")
    assert all(float(cmds[0][c]) == 0.0 for c in u2.APPLIED_COLUMNS)
    for previous, current in zip(cmds, cmds[1:], strict=False):
        for applied, commanded in zip(u2.APPLIED_COLUMNS, u2.COMMANDED_COLUMNS, strict=True):
            assert float(current[applied]) == pytest.approx(float(previous[commanded]), abs=1e-9)
        assert int(current["next_state_step"]) == int(current["step"]) + 1
    assert len(truth) == len(cmds) + 1


def test_consumer_uses_permitted_windows_and_separate_truth_preflight(package):
    summary = u2.consume(package / u2.FAULT_DIR, window=6)
    assert summary["future_timestamp_leaks"] == 0
    assert summary["gaps_match_labels"] is True
    assert summary["gaps_detected_from_validity"] == [[SMALL["fault_onset_step"],
                                                       SMALL["fault_onset_step"] + SMALL["fault_duration_steps"]]] \
        or summary["gaps_detected_from_validity"] == [(SMALL["fault_onset_step"],
                                                       SMALL["fault_onset_step"] + SMALL["fault_duration_steps"])]
    assert summary["truth_state_opened"] is True  # integrity/semantic preflight may inspect the answer key
    assert summary["truth_used_by_preflight_validator"] is True
    assert summary["truth_used_for_input_windows"] is False
    assert summary["events_usage"] == "offline_scoring_only"


def test_generation_is_deterministic(tmp_path):
    first = u2.generate(tmp_path / "a", **SMALL, source_revision="x")
    second = u2.generate(tmp_path / "b", **SMALL, source_revision="x")
    for fixture in (u2.NOMINAL_DIR, u2.FAULT_DIR):
        for file in u2.FIXTURE_FILES:
            assert u2.sha256_file(first / fixture / file) == u2.sha256_file(second / fixture / file), file


def test_append_only_regional_telemetry_preserves_u2_streams_and_contract(monkeypatch, package):
    """Current regional columns do not change U2's four fixed streams or rewrite its vocabulary baseline."""
    from autonomous.evaluation import recorder

    current_schema = recorder.TELEMETRY_SCHEMA_VERSION
    current = u2.simulate(seed=7, max_steps=5, fault=None)
    monkeypatch.setattr(recorder, "TELEMETRY_SCHEMA_VERSION", u2.EXPECTED_TELEMETRY_SCHEMA)
    baseline = u2.simulate(seed=7, max_steps=5, fault=None)
    for stream in ("truth", "observations", "commands", "events"):
        assert current[stream] == baseline[stream]
    contract = json.loads((package / u2.CONTRACT_RELATIVE).read_text(encoding="utf-8"))
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    assert contract["vocabulary_reused_from"]["telemetry_schema"] == u2.EXPECTED_TELEMETRY_SCHEMA
    assert manifest["generation"]["source_telemetry_schema"] == current_schema


def test_unknown_telemetry_revision_still_requires_compatibility_review(monkeypatch):
    from autonomous.evaluation import recorder

    monkeypatch.setattr(recorder, "TELEMETRY_SCHEMA_VERSION", "jwst-telemetry-v999")
    with pytest.raises(RuntimeError, match="telemetry schema changed"):
        u2.simulate(seed=7, max_steps=5, fault=None)


def test_generate_refuses_non_empty_directory(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "keep.txt").write_text("existing work", encoding="utf-8")
    with pytest.raises(FileExistsError):
        u2.generate(tmp_path / "x", **SMALL)


def test_tool_copy_validates_standalone_without_repository(package, tmp_path):
    """The shipped copy must run with the standard library only, outside the package tree."""
    code = (
        "import importlib.abc, runpy, sys\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in {'torch', 'numpy', 'autonomous', 'interface', 'launchers'}:\n"
        "            raise RuntimeError('tool imported ' + name)\n"
        "sys.meta_path.insert(0, Block())\n"
        f"sys.path.insert(0, {str(package / 'tools')!r})\n"
        f"sys.argv = ['u2_handoff.py', 'validate', {str(package)!r}]\n"
        f"runpy.run_path({str(package / u2.TOOL_RELATIVE)!r}, run_name='__main__')\n"
    )
    result = subprocess.run([sys.executable, "-S", "-B", "-c", code], cwd=tmp_path, capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FAIL=0" in result.stdout


# ---- negative cases ---------------------------------------------------------------------------------
def test_negative_malformed_numeric_field(package, tmp_path):
    bad = _copy(package, tmp_path)
    _mutate_csv(bad / u2.NOMINAL_DIR / "truth_state.csv",
                lambda h, rows: (h, [dict(r, position_x_m="not-a-number") if r["step"] == "3" else r for r in rows]))
    _rewrite_hashes(bad)
    assert "nominal.truth_state.finite_kinematics" in _failed_checks(bad)


def test_negative_unnormalized_quaternion(package, tmp_path):
    bad = _copy(package, tmp_path)
    _mutate_csv(bad / u2.NOMINAL_DIR / "truth_state.csv",
                lambda h, rows: (h, [dict(r, quaternion_w="0.5") if r["step"] == "3" else r for r in rows]))
    _rewrite_hashes(bad)
    assert "nominal.truth_state.unit_quaternion_xyzw" in _failed_checks(bad)


def test_negative_missing_column(package, tmp_path):
    bad = _copy(package, tmp_path)
    _mutate_csv(bad / u2.NOMINAL_DIR / "commands.csv",
                lambda h, rows: ([c for c in h if c != "next_state_step"],
                                 [{k: v for k, v in r.items() if k != "next_state_step"} for r in rows]))
    _rewrite_hashes(bad)
    assert "nominal.commands.header" in _failed_checks(bad)


def test_negative_receipt_before_acquisition(package, tmp_path):
    bad = _copy(package, tmp_path)
    _mutate_csv(bad / u2.NOMINAL_DIR / "observations.csv",
                lambda h, rows: (h, [dict(r, receipt_time_s="0.000000") if r["step"] == "5" else r for r in rows]))
    _rewrite_hashes(bad)
    assert "nominal.observations.receipt_after_acquisition" in _failed_checks(bad)


def test_negative_time_not_step_times_dt(package, tmp_path):
    bad = _copy(package, tmp_path)
    _mutate_csv(bad / u2.NOMINAL_DIR / "truth_state.csv",
                lambda h, rows: (h, [dict(r, t_sim_s="0.250000") if r["step"] == "2" else r for r in rows]))
    _rewrite_hashes(bad)
    assert "nominal.truth_state.time_is_step_times_dt" in _failed_checks(bad)


def test_negative_future_observation_used_by_command(package, tmp_path):
    bad = _copy(package, tmp_path)
    _mutate_csv(bad / u2.NOMINAL_DIR / "commands.csv",
                lambda h, rows: (h, [dict(r, controller_input_step="9") if r["step"] == "4" else r for r in rows]))
    _rewrite_hashes(bad)
    assert "nominal.commands.input_causal" in _failed_checks(bad)


def test_negative_wrong_next_state_index(package, tmp_path):
    bad = _copy(package, tmp_path)
    _mutate_csv(bad / u2.NOMINAL_DIR / "commands.csv",
                lambda h, rows: (h, [dict(r, next_state_step="4") if r["step"] == "4" else r for r in rows]))
    _rewrite_hashes(bad)
    assert "nominal.commands.next_state_index" in _failed_checks(bad)


def test_negative_applied_action_not_delayed_command(package, tmp_path):
    bad = _copy(package, tmp_path)
    _mutate_csv(bad / u2.NOMINAL_DIR / "commands.csv",
                lambda h, rows: (h, [dict(r, applied_force_x_normalized="0.123") if r["step"] == "6" else r
                                     for r in rows]))
    _rewrite_hashes(bad)
    failed = _failed_checks(bad)
    assert "nominal.commands.applied_equals_delayed_command" in failed
    assert "nominal.commands.wrench_matches_limits" in failed


def test_negative_forbidden_truth_column_in_observations(package, tmp_path):
    bad = _copy(package, tmp_path)
    _, truth = u2.read_csv(bad / u2.NOMINAL_DIR / "truth_state.csv")
    by_step = {int(r["step"]): r for r in truth}
    _mutate_csv(bad / u2.NOMINAL_DIR / "observations.csv",
                lambda h, rows: (h + ["position_x_m"],
                                 [dict(r, position_x_m=by_step[int(r["step"])]["position_x_m"]) for r in rows]))
    _rewrite_hashes(bad)
    failed = _failed_checks(bad)
    assert {"nominal.observations.no_truth_columns", "nominal.observations.header"} <= failed


def test_negative_fault_window_filled_from_truth(package, tmp_path):
    """Filling dropped measurements with clean truth must be rejected, even when the values are consistent."""
    bad = _copy(package, tmp_path)
    cfg = json.loads((bad / u2.FAULT_DIR / "episode.json").read_text(encoding="utf-8"))["resolved_config"]["mission"]
    _, truth = u2.read_csv(bad / u2.FAULT_DIR / "truth_state.csv")
    by_step = {int(r["step"]): r for r in truth}

    def fill(h, rows):
        out = []
        for r in rows:
            if r["obs_valid"] == "0":
                t = by_step[int(r["step"])]
                r = dict(r)
                for name, column in zip(u2.OBS_FIELD_NAMES[:3], u2.TRUTH_KINEMATIC_COLUMNS[:3], strict=True):
                    r[name] = str(float(t[column]) / cfg["max_range_m"])
                r["receipt_time_s"] = r["acquisition_time_s"]
            out.append(r)
        return h, out

    _mutate_csv(bad / u2.FAULT_DIR / "observations.csv", fill)
    _rewrite_hashes(bad)
    failed = _failed_checks(bad)
    assert "fault_observation_dropout.observations.invalid_rows_blank" in failed


def test_negative_fault_events_disagree_with_fault_json(package, tmp_path):
    bad = _copy(package, tmp_path)
    fault_path = bad / u2.FAULT_DIR / "fault.json"
    fault = json.loads(fault_path.read_text(encoding="utf-8"))
    fault["onset_step"] -= 1
    fault["onset_time_s"] -= 0.1
    fault["duration_steps"] += 1
    fault["duration_s"] += 0.1
    fault_path.write_text(json.dumps(fault, indent=2), encoding="utf-8")
    _rewrite_hashes(bad)
    failed = _failed_checks(bad)
    assert {"fault_observation_dropout.fault.invalid_rows_equal_window",
            "fault_observation_dropout.fault.events_match"} <= failed


def test_negative_cross_file_identity_mismatch(package, tmp_path):
    bad = _copy(package, tmp_path)
    _mutate_csv(bad / u2.NOMINAL_DIR / "commands.csv",
                lambda h, rows: (h, [dict(r, episode_id="2") if r["step"] == "1" else r for r in rows]))
    _rewrite_hashes(bad)
    assert "nominal.cross_file.identity" in _failed_checks(bad)


def test_negative_tampered_fixture_fails_integrity(package, tmp_path):
    bad = _copy(package, tmp_path)
    path = bad / u2.NOMINAL_DIR / "events.csv"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert "package.fixture_hashes" in _failed_checks(bad)


def test_negative_acceptance_claimed_in_manifest(package, tmp_path):
    bad = _copy(package, tmp_path)
    manifest = json.loads((bad / "manifest.json").read_text(encoding="utf-8"))
    manifest["acceptance"]["acceptance_receipt"] = "accepted"
    (bad / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    assert "package.acceptance_not_claimed" in _failed_checks(bad)


@pytest.mark.parametrize("relative", ["../outside.csv", "/absolute.csv", "C:/outside.csv", "nominal/../outside.csv"])
def test_manifest_cannot_hash_files_outside_package(package, tmp_path, relative):
    bad = _copy(package, tmp_path)
    manifest = json.loads((bad / "manifest.json").read_text())
    manifest["file_sha256"][relative] = "0" * 64
    u2.write_json(bad / "manifest.json", manifest)
    failed = _failed_checks(bad)
    assert {"package.complete_fixture_hashes", "package.readable_structure"} <= failed


def test_manifest_requires_every_fixture_file(package, tmp_path):
    bad = _copy(package, tmp_path)
    manifest = json.loads((bad / "manifest.json").read_text())
    manifest["file_sha256"] = {"nominal/episode.json": manifest["file_sha256"]["nominal/episode.json"]}
    u2.write_json(bad / "manifest.json", manifest)
    assert "package.complete_fixture_hashes" in _failed_checks(bad)


def test_missing_phase_event_is_rejected_even_when_remaining_events_are_valid(package, tmp_path):
    bad = _copy(package, tmp_path)
    _mutate_csv(bad / u2.NOMINAL_DIR / "truth_state.csv",
                lambda h, rows: (h, [dict(row, phase="hold") if row["step"] == "3" else row for row in rows]))
    _rewrite_hashes(bad)
    assert "nominal.events.phase_changes_match_truth" in _failed_checks(bad)


@pytest.mark.parametrize("changes,check", [
    ({"obs_coverage_fraction": "7"}, "semantic_ranges"),
    ({"obs_abort_requested": "-8"}, "semantic_ranges"),
    ({"obs_source": "future_ground_truth"}, "source"),
    ({"controller_input_step": "-1"}, "controller_input_causal"),
])
def test_observation_semantics_are_checked(package, tmp_path, changes, check):
    bad = _copy(package, tmp_path)
    _mutate_csv(bad / u2.NOMINAL_DIR / "observations.csv",
                lambda h, rows: (h, [dict(row, **changes) if row["step"] == "3" else row for row in rows]))
    _rewrite_hashes(bad)
    assert f"nominal.observations.{check}" in _failed_checks(bad)


def test_negative_command_index_is_validation_failure_not_traceback(package, tmp_path):
    bad = _copy(package, tmp_path)
    _mutate_csv(bad / u2.NOMINAL_DIR / "commands.csv",
                lambda h, rows: (h, [dict(row, controller_input_step="-1") if row["step"] == "3" else row
                                     for row in rows]))
    _rewrite_hashes(bad)
    assert "nominal.commands.input_causal" in _failed_checks(bad)


@pytest.mark.parametrize("window", [0, -1, 1.5, True])
def test_consumer_rejects_invalid_window(package, window):
    with pytest.raises(ValueError, match="positive integer"):
        u2.consume(package / u2.FAULT_DIR, window=window)


def test_consumer_rejects_corrupt_receipt_before_constructing_windows(package, tmp_path):
    bad = _copy(package, tmp_path)
    _mutate_csv(bad / u2.NOMINAL_DIR / "observations.csv",
                lambda h, rows: (h, [dict(row, receipt_time_s="1000") if row["step"] == "3" else row
                                     for row in rows]))
    with pytest.raises(ValueError, match="invalid U2 fixture"):
        u2.consume(bad / u2.NOMINAL_DIR)


def test_missing_resolved_config_fails_instead_of_skipping_checks(package, tmp_path):
    bad = _copy(package, tmp_path)
    metadata = json.loads((bad / u2.NOMINAL_DIR / "episode.json").read_text())
    metadata.pop("resolved_config")
    u2.write_json(bad / u2.NOMINAL_DIR / "episode.json", metadata)
    _rewrite_hashes(bad)
    assert "nominal.episode.resolved_scaling" in _failed_checks(bad)


def test_legacy_v01_streams_remain_readable_without_claiming_v02(package, tmp_path):
    legacy = _copy(package, tmp_path)
    manifest = json.loads((legacy / "manifest.json").read_text())
    manifest["package_schema"] = validation.LEGACY_PACKAGE_SCHEMA
    manifest["package_version"] = "v0.1-provisional"
    manifest["contract"]["version"] = validation.LEGACY_CONTRACT_VERSION
    manifest.pop("validator_tool")
    contract = json.loads((legacy / u2.CONTRACT_RELATIVE).read_text())
    contract["contract_version"] = validation.LEGACY_CONTRACT_VERSION
    u2.write_json(legacy / u2.CONTRACT_RELATIVE, contract)
    manifest["contract"]["sha256"] = u2.sha256_file(legacy / u2.CONTRACT_RELATIVE)
    u2.write_json(legacy / "manifest.json", manifest)
    for folder in (u2.NOMINAL_DIR, u2.FAULT_DIR):
        metadata = json.loads((legacy / folder / "episode.json").read_text())
        metadata["contract_version"] = validation.LEGACY_CONTRACT_VERSION
        metadata["label_streams"]["events.csv"] = "permitted"
        u2.write_json(legacy / folder / "episode.json", metadata)
    _rewrite_hashes(legacy)
    report = u2.validate_package(legacy)
    assert not report.failed, report.text()


@pytest.mark.parametrize("changes", [{"fault_duration_steps": 0}, {"fault_onset_step": 0},
                                    {"max_steps": 0}, {"fault_duration_steps": 31}])
def test_invalid_generation_budget_rejected_before_writing(tmp_path, changes):
    with pytest.raises(ValueError):
        u2.generate(tmp_path / "invalid", **(SMALL | changes))
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("member", ["../escape", "/escape", "C:/escape", "child/grandchild", "."])
def test_collection_members_cannot_escape_or_nest(tmp_path, member):
    u2.write_json(tmp_path / "manifest.json", {"schema": "group3-u2-collection-v1", "members": [member],
                  "missing": [], "failed": [], "status": "completed", "finalized": True, "error": None})
    assert "package.readable_structure" in _failed_checks(tmp_path)


def test_incomplete_collection_is_not_success(tmp_path):
    u2.write_json(tmp_path / "manifest.json", {"schema": "group3-u2-collection-v1", "members": [],
                  "missing": ["episode_00001"], "failed": [], "status": "failed", "finalized": True, "error": "worker"})
    assert {"collection.nonempty", "collection.no_missing_workers", "collection.status"} <= _failed_checks(tmp_path)


def test_collection_refuses_nested_collection_cycle(tmp_path):
    child = tmp_path / "episode_00001"
    child.mkdir()
    manifest = {"schema": "group3-u2-collection-v1", "members": [child.name], "missing": [], "failed": [],
                "status": "completed", "finalized": True, "error": None}
    u2.write_json(tmp_path / "manifest.json", manifest)
    u2.write_json(child / "manifest.json", manifest)
    assert "collection.member_0.native_schema" in _failed_checks(tmp_path)


@pytest.mark.parametrize("text", ['{"package_schema": "a", "package_schema": "b"}', '{"value": NaN}', '[]'])
def test_invalid_json_shapes_and_duplicate_keys_are_reported(tmp_path, text):
    (tmp_path / "manifest.json").write_text(text, encoding="utf-8")
    assert "package.readable_structure" in _failed_checks(tmp_path)


def test_corrupt_csv_row_width_is_reported(package, tmp_path):
    bad = _copy(package, tmp_path)
    path = bad / u2.NOMINAL_DIR / "observations.csv"
    with path.open("a", encoding="utf-8") as stream:
        stream.write("1,2,3\n")
    _rewrite_hashes(bad)
    assert "nominal.readable_structure" in _failed_checks(bad)


def test_copied_cli_reports_bad_window_without_traceback(package, tmp_path):
    result = subprocess.run([sys.executable, "-S", "-B", str(package / u2.TOOL_RELATIVE), "consume",
                             str(package / u2.NOMINAL_DIR), "--window", "0"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2
    assert "positive integer" in result.stderr and "Traceback" not in result.stderr
