"""Bundle verification fails on a missing or corrupt file and not on a file the run declared it keeps writing.

Packaging refused a bundle over `outputs/logs/run_*.log`, which the open kernel appends a narration line to every
thirty seconds while the bundle takes a hundred seconds to build. That path is already declared volatile.
"""
from __future__ import annotations

import fnmatch
import json
import pathlib
import re

NB = pathlib.Path(__file__).resolve().parents[1] / "phase1_weeks1_2.ipynb"


def package_script():
    for cell in json.loads(NB.read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "PACKAGE_SCRIPT" in source and "extract_verify" in source:
            return source
    raise AssertionError("the notebook no longer carries a packaging script with an extract-verify pass")


def verdict(path, exists, digest_matches, volatile):
    """The rule the packaging script applies, stated once so the test and the script cannot drift apart silently."""
    if not exists:
        return "absent"
    if digest_matches:
        return "verified"
    return "drifted" if any(fnmatch.fnmatch(path, glob) for glob in volatile) else "mismatched"


VOLATILE = ("**/*.tmp", "outputs/logs/run_*.log", "checkpoints/**")


def test_the_run_log_drifting_is_not_a_failure():
    assert verdict("outputs/logs/run_20260812T234513Z_full_scientific.log", True, False, VOLATILE) == "drifted"


def test_a_result_that_changed_is_still_a_failure():
    assert verdict("outputs/reports/results.json", True, False, VOLATILE) == "mismatched"


def test_a_missing_file_fails_however_it_is_declared():
    assert verdict("outputs/logs/run_x.log", False, False, VOLATILE) == "absent", (
        "a bundle that does not carry what the manifest lists is broken even for a volatile path")
    assert verdict("outputs/reports/results.json", False, False, VOLATILE) == "absent"


def test_an_intact_file_verifies():
    assert verdict("outputs/reports/results.json", True, True, VOLATILE) == "verified"


def test_the_script_separates_absence_from_declared_drift():
    source = package_script()
    assert "absent.append" in source and "drifted if declared else mismatched" in source, (
        "verification must tell a missing file from one the run declared it keeps writing")
    assert re.search(r"assert not absent", source), "a bundle missing a manifest path has to fail"
    assert re.search(r"assert not mismatched", source), "a corrupt file has to fail"


def test_the_drift_is_reported_rather_than_swallowed():
    assert "volatile_drift=len(drifted)" in package_script(), (
        "a tolerated difference still has to reach the packaging report, or an unexpected one becomes invisible")


def test_verification_reads_the_same_declaration_the_coverage_check_does():
    source = package_script()
    assert "DT_P1_REGISTRY_VOLATILE_GLOBS" in source
    assert 'fnmatch.fnmatch(r["path"], glob) for glob in volatile' in source, (
        "verification must consult the declaration the run already makes rather than a second list of its own")
