"""The published baseline, the ratified floors and the notebook agree on which revision this run executes.

A plan revision only means anything if three things stay tied together: the file, the change-control record
that names its hash, and the knob the notebook selects it with. Untie any pair and the run still executes
happily against a baseline nobody ratified. The notebook checks the file against the record at runtime; these
tests check the rest of the knot from the checkout, so a revision published wrong fails here rather than an
hour into a batch job.

The floor tests are the other half. The notebook refuses a knob looser than its ratified floor, which is only
a control if every floor names a knob that exists and every knob's shipped default already satisfies it. A
floor pointing at a knob that was renamed fails the run at cell 30; a floor set below the value it is meant to
hold passes the run and protects nothing.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

PLANS = Path("/data/groups/digital_twin/plans")
RECORD = PLANS / "plan_revision.json"
POLICY = PLANS / "bar_policy.json"


@pytest.fixture(scope="module")
def record():
    if not RECORD.is_file():
        pytest.skip(f"no published change-control record at {RECORD}")
    return json.loads(RECORD.read_text())


@pytest.fixture(scope="module")
def policy():
    if not POLICY.is_file():
        pytest.skip(f"no ratified bar policy at {POLICY}")
    return json.loads(POLICY.read_text())


@pytest.fixture(scope="module")
def plan_text(record):
    path = Path(record["path"])
    if not path.is_file():
        pytest.skip(f"the record names {path}, which is not readable from this checkout")
    return path.read_text()


def _full_mode_default(nb, name):
    """A knob's default in the scientific profile, resolving moded(full, test) to its first argument."""
    default = nb.knob_default(name)
    if isinstance(default, str) and default.startswith("moded("):
        return ast.literal_eval(ast.parse(default, mode="eval").body.args[0])
    return default


def _test_mode_default(nb, name):
    default = nb.knob_default(name)
    if isinstance(default, str) and default.startswith("moded("):
        return ast.literal_eval(ast.parse(default, mode="eval").body.args[1])
    return default


def test_the_notebook_selects_the_revision_the_record_ratifies(nb, record):
    assert nb.knob_default("PLAN_REVISION") == record["revision"], (
        f"the notebook executes against plan revision {nb.knob_default('PLAN_REVISION')} and the published record "
        f"ratifies revision {record['revision']}")


def test_the_record_hashes_the_file_it_names(record, plan_text):
    measured = hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()
    assert measured == record["sha256"], (
        f"{Path(record['path']).name} measures {measured[:16]} and the record claims {record['sha256'][:16]}; "
        "the published revision has been edited since it was frozen, which is what the immutability rule forbids")


def test_the_record_names_the_revision_it_supersedes(record):
    assert record["supersedes"]["revision"] == record["revision"] - 1
    superseded = PLANS / f"digital_twin_plan_rev{record['supersedes']['revision']}.md"
    if superseded.is_file():
        assert hashlib.sha256(superseded.read_bytes()).hexdigest() == record["supersedes"]["sha256"], \
            "the superseded revision on disk is not the one this revision was built from"


def test_the_bar_policy_is_ratified_for_the_same_revision(policy, record):
    assert policy["plan_revision"] == record["revision"], (
        f"the ratified floors are for plan revision {policy['plan_revision']} and the baseline is revision "
        f"{record['revision']}; the two are copied into every run together and must describe one baseline")


def test_every_ratified_floor_names_a_knob_that_exists(nb, policy):
    for name in policy["floors"]:
        nb.knob_call(name)


def test_every_shipped_default_already_satisfies_its_floor(nb, policy):
    for name, rule in sorted(policy["floors"].items()):
        value, floor = float(_full_mode_default(nb, name)), float(rule["floor"])
        holds = value >= floor if rule["direction"] == "min" else value <= floor
        assert holds, (
            f"{name} ships at {value} against a ratified {rule['direction']} floor of {floor}; the notebook would "
            "refuse this configuration at the bar policy check, so the run cannot start")


def test_a_test_mode_default_below_its_floor_is_declared_exempt(nb, policy):
    """The smoke profile may run a cheaper arm, and where it does the exemption is written down per bar."""
    for name, rule in sorted(policy["floors"].items()):
        value, floor = float(_test_mode_default(nb, name)), float(rule["floor"])
        holds = value >= floor if rule["direction"] == "min" else value <= floor
        assert holds or "test" in rule.get("exempt_modes", []), (
            f"{name} runs at {value} in test mode against a {rule['direction']} floor of {floor} and claims no "
            "exemption, so a smoke run fails at the bar policy check before it does anything")


def test_the_remediation_floors_this_revision_ratified_are_present(policy):
    """Each of these was a bar the review found absent or set where it could not fail."""
    required = {
        "PHYSICS_OVERLAP_FRAC_MAX": "max",
        "PHYSICS_LOD_FIDELITY_TOL_FRAC": "max",
        "PHYSICS_LOD_MEASURED_MIN": "min",
        "SWEEP_QUALITY_HIGHLIGHT_TOL": "max",
        "SWEEP_QUALITY_SHADOW_TOL": "max",
        "SWEEP_QUALITY_REFERENCE_REPEATS": "min",
        "SWEEP_DENOISER_OFF_REPEATS": "min",
        "SWEEP_LOD_PILOT": "min",
        "SWEEP_LOD_PILOT_DETECT_RATIO": "min",
    }
    for name, direction in required.items():
        assert name in policy["floors"], f"{name} carries no ratified floor, so an environment variable can move it"
        assert policy["floors"][name]["direction"] == direction


def test_the_overlap_ceiling_is_no_longer_the_whole_range(policy):
    assert policy["floors"]["PHYSICS_OVERLAP_FRAC_MAX"]["floor"] < 1.0, \
        "a ceiling of 1.0 on a fraction admits every possible measurement and tests nothing"


def test_the_two_convergence_bands_are_separately_floored(policy):
    highlight = policy["floors"]["SWEEP_QUALITY_HIGHLIGHT_TOL"]["floor"]
    shadow = policy["floors"]["SWEEP_QUALITY_SHADOW_TOL"]["floor"]
    assert highlight < shadow, (
        "the highlight band is the one this phase reads appearance from and must be held tighter than the shadow "
        "band; equal tolerances are the single whole-image bar under two names")


def test_the_plan_gates_the_level_of_detail_sweep_on_a_measured_noise_floor(plan_text):
    assert "noise-floor pilot" in plan_text
    assert "the sweep and the curve do not start until the render instrument's resolution is known" in plan_text


def test_the_plan_gates_the_memory_column_on_job_scoped_measurement(plan_text):
    assert "may only be wired to a per-child, job-scoped measurement" in plan_text


def test_the_plan_makes_the_physics_device_a_decision_without_requiring_a_gpu(plan_text):
    assert "the runtime device is asserted against the request" in plan_text
    assert "Nothing here requires GPU dynamics" in plan_text


def test_the_plan_requires_off_plane_landmarks_before_a_per_axis_claim(plan_text):
    assert "off-plane, independently sourced landmarks" in plan_text


def test_the_plan_tiers_member_onboarding_as_evidence(plan_text):
    assert "tiers this row as evidence rather than as release acceptance" in plan_text


def test_the_notebook_tiers_the_two_member_rows_as_evidence(nb):
    _, cell = nb.cell_containing('{"id": "W1-A", "tier":')
    for row in ("W1-A", "W2-D"):
        assert f'{{"id": "{row}", "tier": "evidence_only"' in cell, (
            f"{row} is still a release row, so one member's account setup holds the release gate closed")


def test_the_evidence_tier_still_measures_and_reports_those_rows(nb):
    _, cell = nb.cell_containing('{"id": "W1-A", "tier":')
    assert "member_evidence_summary" in cell, "the tier moved and the measurement went with it; the row must still be scored"
