"""Independent analytical checks and preservation of standalone validation evidence."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autonomous.evaluation import coverage_validation as validation


@pytest.fixture(scope="module")
def evidence():
    return validation.validate()


@pytest.mark.parametrize("check", [
    "six_axis_exact_visibility", "8192_independent_angular_comparisons",
    "numpy_torch_visibility_parity", "sphere_cap_area_within_one_patch",
    "runtime_coverage_matches_oracle_at_every_step", "numpy_torch_progress_parity",
    "batch_streaming_all_shared_metrics_match", "known_path_length_7m",
    "known_standoff_mae", "known_coverage_target_time_0_3s",
])
def test_independent_acceptance(evidence, check):
    assert evidence["checks"][check], check


def test_oracle_catches_inverted_visibility(monkeypatch):
    original = validation.visible_patch_mask
    monkeypatch.setattr(validation, "visible_patch_mask", lambda *args: ~original(*args))
    result = validation.validate()
    assert not result["passed"]
    assert not result["checks"]["8192_independent_angular_comparisons"]
    assert not result["checks"]["six_axis_exact_visibility"]


def test_oracle_handles_parallel_perpendicular_and_opposite_vectors():
    views = np.array([[1.0, 0.0, 0.0]])
    normals = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    np.testing.assert_array_equal(validation.angular_oracle(views, normals, 90.0), [[True, True, False]])


def test_saved_evidence_is_strict_json_and_manifest_only_lists_own_files(tmp_path, monkeypatch, evidence):
    monkeypatch.setattr(validation, "validate", lambda: copy.deepcopy(evidence))
    output = tmp_path / "result"

    def optional_plots(directory, result):
        # An unrelated concurrent writer must never become part of our evidence manifest.
        (directory / "unrelated.txt").write_text("other process", encoding="utf-8")
        return []

    monkeypatch.setattr(validation, "_write_plots", optional_plots)
    directory, _ = validation.run_validation(output)
    result_text = (directory / "validation.json").read_text(encoding="utf-8")
    assert "NaN" not in result_text
    result = json.loads(result_text)
    assert result["passed"] and len(result["checks"]) == 10
    assert len(result["source_sha256"]) == 6
    assert result["script_sha256"] == hashlib.sha256(Path(validation.__file__).read_bytes()).hexdigest()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest) == {"validation.json", "coverage.csv"}
    for name, digest in manifest.items():
        assert digest == hashlib.sha256((directory / name).read_bytes()).hexdigest()
    assert len((directory / "coverage.csv").read_text().splitlines()) == 33
    assert not (directory / ".validation.lock").exists()


def test_existing_results_are_rejected_before_validation(tmp_path, monkeypatch):
    original = tmp_path / "validation.json"
    original.write_text("preserve prior evidence", encoding="utf-8")
    monkeypatch.setattr(validation, "validate", lambda: pytest.fail("Must reject before running checks"))
    with pytest.raises(FileExistsError, match="already contains files"):
        validation.run_validation(tmp_path, plots=False)
    assert original.read_text(encoding="utf-8") == "preserve prior evidence"


def test_default_output_honors_shared_root_and_keeps_each_run(tmp_path, monkeypatch, evidence):
    monkeypatch.setenv("JWST_OUTPUT_ROOT", str(tmp_path / "jwst_output"))
    monkeypatch.setattr(validation, "validate", lambda: copy.deepcopy(evidence))
    first, _ = validation.run_validation(plots=False)
    second, _ = validation.run_validation(plots=False)
    assert first.parent == second.parent == tmp_path / "jwst_output/scripted/validation"
    assert first != second
    assert (first / "validation.json").is_file() and (second / "validation.json").is_file()


def test_missing_optional_plotting_packages_keeps_numerical_evidence(tmp_path, monkeypatch, evidence):
    monkeypatch.setattr(validation, "validate", lambda: copy.deepcopy(evidence))

    def missing_plotter(*args):
        raise ImportError("Matplotlib unavailable")

    monkeypatch.setattr(validation, "_write_plots", missing_plotter)
    directory, result = validation.run_validation(tmp_path)
    assert result["passed"] and result["plots"]["status"] == "unavailable"
    assert (directory / "coverage.csv").is_file()
    assert (directory / "manifest.json").is_file()


def test_source_revision_uses_package_not_callers_directory(monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="test-revision\n")

    monkeypatch.setattr(validation.subprocess, "run", run)
    record = validation._source_evidence()
    assert record["source_revision"] == "test-revision"
    assert commands == [["git", "-C", str(Path(validation.__file__).resolve().parents[2]), "rev-parse", "HEAD"]]


def test_no_git_still_records_source_hashes(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("Git is optional")

    monkeypatch.setattr(validation.subprocess, "run", no_git)
    result = validation._source_evidence()
    assert result["source_revision"] is None
    assert result["source_sha256"]["autonomous/environment/task_rules.py"]


def test_cli_exit_status_distinguishes_failed_checks(tmp_path, monkeypatch, evidence):
    failed = copy.deepcopy(evidence)
    failed["passed"] = False
    failed["checks"]["known_path_length_7m"] = False
    monkeypatch.setattr(validation, "validate", lambda: failed)
    assert validation.main(["--out", str(tmp_path), "--no-plots"]) == 1
    result = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    assert not result["checks"]["known_path_length_7m"]
