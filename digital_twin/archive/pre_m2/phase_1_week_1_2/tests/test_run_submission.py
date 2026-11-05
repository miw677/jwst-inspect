"""One command starts a run, and a variable it does not read stops it.

`sbatch run_full.sbatch` is the whole documented submission. It was twice given `--export=ALL,DT_P1_PROFILE=test`
in the belief that this selected the reduced-cost traversal; the script reads `DT_P1_RUN_MODE`, nothing reads
`DT_P1_PROFILE`, so the mode fell through to its default and both jobs were five-hour full runs nobody had asked
for. Neither the banner nor the run directory was consulted until the second one had already failed.

These tests run the guard the way the script runs it -- the real lines, extracted from the file, under the same
shell flags -- so what is checked is the submission path itself rather than a description of it.
"""
from __future__ import annotations

import re
import subprocess

import pytest

import nbsource

SBATCH = nbsource.P1_ROOT / "run_full.sbatch"
GUARD = re.compile(r'^case "\$DT_P1_RUN_MODE" in.*?^done$', re.S | re.M)
MODES = ["test", "full", "full_scientific", "extended_visuals"]


def guard_source():
    found = GUARD.search(SBATCH.read_text())
    assert found, "the submission guard is no longer in run_full.sbatch"
    return found.group(0)


def run_guard(environment):
    """Execute the guard alone, under the flags the script sets, in an otherwise empty environment."""
    script = "set -euo pipefail\n" + "".join(f"export {k}={v!r}\n" for k, v in environment.items()) + guard_source()
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    return done.returncode, done.stderr


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_the_notebook_offers_is_accepted(mode):
    code, stderr = run_guard({"DT_P1_RUN_MODE": mode})
    assert code == 0, f"{mode} is a run mode the notebook documents and the submission refused it: {stderr}"


def test_a_mode_that_does_not_exist_is_refused_before_the_allocation_is_spent():
    code, stderr = run_guard({"DT_P1_RUN_MODE": "testing"})
    assert code == 2 and "is not a run mode" in stderr, \
        "a misspelled mode would run as whatever the default is, which is the five-hour one"


def test_the_variable_that_cost_two_full_runs_is_refused_by_name():
    code, stderr = run_guard({"DT_P1_RUN_MODE": "full_scientific", "DT_P1_PROFILE": "test"})
    assert code == 2 and "DT_P1_PROFILE is set but this script reads no such variable" in stderr, \
        "the exact submission that produced two unwanted full runs is still accepted silently"
    assert "DT_P1_RUN_MODE" in stderr, "the refusal does not tell the caller which variable they meant"


def test_the_guard_lists_exactly_the_variables_the_script_reads():
    """A name honoured by the script but missing from the list would refuse a legitimate submission."""
    body = SBATCH.read_text()
    honoured = set(re.search(r"DT_P1_HONOURED=\"(.*?)\"", body, re.S).group(1).split())
    read = set(re.findall(r"\$\{(DT_P1_[A-Z0-9_]+)", body)) | set(re.findall(r"\$(DT_P1_[A-Z0-9_]+)\b", body))
    missing = read - honoured
    assert not missing, f"the script reads {sorted(missing)} but the guard would refuse a submission that sets them"


def test_every_honoured_name_is_actually_read():
    body = SBATCH.read_text()
    honoured = set(re.search(r"DT_P1_HONOURED=\"(.*?)\"", body, re.S).group(1).split()) - {"DT_P1_HONOURED"}
    for name in honoured:
        assert body.count(name) > 1, \
            f"{name} is listed as honoured but appears only in the list, so the guard permits a variable with no effect"


def test_the_submission_needs_no_arguments():
    """The release path is one command; anything a caller has to remember is a way for a run to be wrong."""
    header = SBATCH.read_text().split("set -euo pipefail")[0]
    for directive in ("#SBATCH -J ", "#SBATCH -p ", "#SBATCH --time"):
        assert directive in header, f"{directive.strip()} is not declared in the script, so it has to be passed at submission"
