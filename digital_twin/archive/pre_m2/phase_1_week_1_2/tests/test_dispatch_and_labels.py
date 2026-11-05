"""Backend dispatch, component matching, remediation routing and the review gate.

These are the decision functions: which device an array path runs on, which class a mesh is called, who owns a
validator finding, and whether a review record counts. None of them involves a rendered frame or a device, and
each has a failure mode that a full run would report as a plausible number: a dispatcher that sends everything
to one backend still produces correct results slowly, a matcher that fires on a substring still produces labels,
and a review gate that accepts an incomplete record still prints a pass.
"""
from __future__ import annotations

import ast
import json
import re

import pytest

import nbsource


@pytest.fixture
def dispatch(host_env):
    """The array dispatcher over a measured break-even table and a note log the test can read."""
    notes = []
    env = dict(host_env)
    env.update({
        "DISPATCH_ARRAY_BREAKEVEN": {"single_pass": 8_000_000, "percentile_stats": 300_000, "windowed_filter": 60_000},
        "_dispatch_measured_paths": set(),
        "_dispatch_note": lambda **row: notes.append(row),
        "cndi": env["sndi"], "HOST_XP": env["np"],
    })
    fns = nbsource.load_functions(["dbackend"], env)
    return fns["dbackend"], notes, env


def test_the_dispatch_reads_the_operation_and_not_only_the_size(dispatch):
    """One size lands on different backends for different operations, which is the point of the table.

    A windowed filter and a single elementwise pass break even decades apart, so a dispatcher keyed on size
    alone is wrong for one of them at every size. 100,000 elements is above the filter's measured break-even and
    below the single-pass one, and the two calls must therefore disagree.
    """
    dbackend, _, env = dispatch
    filtered, _ = dbackend("ssim map", 100_000, op="windowed_filter")
    single, _ = dbackend("mask pass", 100_000, op="single_pass")
    assert filtered is env["cp"], "a windowed filter of this size is above its measured break-even"
    assert single is env["np"], "the same element count is below the single-pass break-even"


@pytest.mark.parametrize("op,size,expect_device", [
    ("single_pass", 7_999_999, False), ("single_pass", 8_000_000, True),
    ("percentile_stats", 299_999, False), ("percentile_stats", 300_000, True),
    ("windowed_filter", 59_999, False), ("windowed_filter", 60_000, True),
])
def test_each_break_even_is_the_boundary_it_says_it_is(dispatch, op, size, expect_device):
    """The measured number in the table has to be the number the code compares against."""
    dbackend, _, env = dispatch
    module, _ = dbackend(f"{op} at {size}", size, op=op)
    assert (module is env["cp"]) is expect_device


def test_a_device_resident_buffer_is_never_brought_home_to_satisfy_a_threshold(dispatch):
    """Moving a device array to the host to obey a size rule pays exactly the cost the rule exists to avoid."""
    dbackend, notes, env = dispatch
    module, _ = dbackend("already on device", 12, op="percentile_stats", resident=True)
    assert module is env["cp"]
    assert "no transfer is owed" in notes[-1]["reason"]


def test_every_path_is_logged_once_with_the_reason_it_got_its_backend(dispatch):
    """The dispatch table in the report is built from these notes, so a silent path is an unexplained choice."""
    dbackend, notes, _ = dispatch
    for _ in range(4):
        dbackend("repeated path", 10, op="single_pass")
    assert len(notes) == 1, "a path is a row in the report, not a row per call"
    assert notes[0]["rows"] == 10 and notes[0]["backend"] == "numpy"
    assert "against the measured 8000000-element break-even for single_pass" in notes[0]["reason"]
    dbackend("another path", 10, op="single_pass")
    assert len(notes) == 2


def test_no_cell_reads_a_dispatched_table_through_a_method_only_one_backend_carries():
    """Section 3.2's surface is the whole contract between a cell and whichever backend it got.

    `unique()` is outside it: cuDF returns a Series and pandas a numpy array, so chaining `.to_arrow()` onto it
    ran on device and raised AttributeError on host, nine minutes into a run, in a cell that had nothing to do
    with dispatch. The pattern is cheap to forbid and expensive to find any other way.
    """
    offenders = []
    for index, _kind, source in nbsource.cells():
        for number, line in enumerate(source.splitlines(), start=1):
            if re.search(r"\.unique\(\)\s*\.\s*(to_arrow|to_pylist|to_pandas|to_cupy)", line):
                offenders.append(f"cell {index} line {number}: {line.strip()[:120]}")
    assert not offenders, ("distinct values are read as set(frame[column].to_arrow().to_pylist()); these chain "
                           "onto a unique() whose return type differs between the backends:\n  " + "\n  ".join(offenders))


def test_a_computed_column_crosses_into_a_dispatched_frame_in_the_form_that_frame_holds():
    """dcolumn is where the array dispatch and the table dispatch meet, and it must move values both ways.

    The two are independent by construction, so a device-resident result landing in a host-resident table is
    normal rather than a mistake. pandas raises TypeError on a device array, which is how the radiometric
    calibration died after the render it depends on had already succeeded; cuDF accepts a host array silently,
    which hides a per-assignment upload. Both directions are asserted, and so is the pass-through that keeps a
    list or a scalar column from being dragged onto a device.
    """
    import numpy as np
    import pandas as pd

    class _Device(list):
        """Stands in for a device array: a distinct type the host frame must never be handed."""

    class _DeviceModule:
        ndarray = _Device

        @staticmethod
        def asnumpy(a):
            return np.asarray(list(a), dtype=float)

        @staticmethod
        def asarray(a):
            return _Device(np.asarray(a).tolist())

    class _DeviceFrame:
        """Any table that is not a pandas one is on the device as far as the assignment is concerned."""

    device = _DeviceModule()
    dcolumn = nbsource.load_function("dcolumn", {"pd": pd, "np": np, "cp": device})
    host_frame, device_frame = pd.DataFrame({"row": [0, 1]}), _DeviceFrame()
    host_values, device_values = np.array([1.0, 2.0]), _Device([1.0, 2.0])

    brought_home = dcolumn(host_frame, device_values)
    assert isinstance(brought_home, np.ndarray) and brought_home.tolist() == [1.0, 2.0], \
        "a host frame is handed host values, and the values survive the crossing"
    assert dcolumn(host_frame, host_values) is host_values, "a host value already on the host is not copied"
    uploaded = dcolumn(device_frame, host_values)
    assert isinstance(uploaded, _Device), "a device frame is handed device values, so the upload is at the call site"
    assert dcolumn(device_frame, device_values) is device_values, "a device value already there is not round-tripped"
    for frame in (host_frame, device_frame):
        assert dcolumn(frame, ["a", "b"]) == ["a", "b"], "a non-array column is not an array to be moved"
        assert dcolumn(frame, 3.5) == 3.5


def test_no_cell_assigns_a_device_array_straight_into_a_dispatched_frame():
    """The column assignment is the one place the two dispatches touch, and it has to go through dcolumn.

    A fit that runs on the device and a table that the row count put on the host is the ordinary case here, not
    an unusual one, so this is a rule about every such assignment rather than about the one that failed.
    """
    offenders = []
    for index, _kind, source in nbsource.cells():
        for number, line in enumerate(source.splitlines(), start=1):
            match = re.match(r"\s*(\w*(?:df|frame)\w*)\[[^\]]+\]\s*=\s*(.+)", line)
            if not match:
                continue
            value = match.group(2)
            if re.search(r"\bcp\.|\.to_cupy\(", value) and not re.search(r"\bdcolumn\(|\bcp\.asnumpy\(", value):
                offenders.append(f"cell {index} line {number}: {line.strip()[:120]}")
    assert not offenders, ("a computed column enters a dispatched frame as dcolumn(frame, values); these hand it a "
                           "device array directly, which pandas refuses:\n  " + "\n  ".join(offenders))


def test_the_break_even_search_takes_the_smallest_winning_size(host_env):
    """The reported break-even must be where the device starts winning, not where it wins most."""
    env = dict(host_env)
    env["DISPATCH_MIN_SPEEDUP"] = 1.2
    breakeven = nbsource.load_function("_dispatch_breakeven", env)
    ladder = [{"rows": 1_000, "speedup_end_to_end": 0.2}, {"rows": 10_000, "speedup_end_to_end": 0.9},
              {"rows": 100_000, "speedup_end_to_end": 1.5}, {"rows": 1_000_000, "speedup_end_to_end": 9.0}]
    assert breakeven(ladder, "rows") == 100_000
    assert breakeven([{"rows": n, "speedup_end_to_end": 0.4} for n in (1, 10, 100)], "rows") is None, \
        "an operation the device never wins has no break-even, and reporting one would license a bad dispatch"
    assert breakeven([{"rows": 5, "speedup_end_to_end": 1.2}], "rows") == 5, "the margin is inclusive"


@pytest.fixture
def matcher():
    return nbsource.load_function("component_name_match", {"re": re})


def test_the_matcher_fires_on_token_boundaries_and_not_on_substrings(matcher):
    """The regression this function exists for: 121 meshes were labelled instrument housing because of `piece`.

    `iec` is a substring of `armpiece` and `basepiece`, and a raw substring rule therefore claimed both were
    Integrated Science Instrument Module hardware. The boundary rule is the fix, and this is the case that must
    keep failing to match.
    """
    assert matcher("isim_iec_panel", ["iec"]) is True
    assert matcher("iec_bracket", ["iec"]) is True
    assert matcher("armpiece_04", ["iec"]) is False
    assert matcher("basepiece", ["iec"]) is False
    assert matcher("piece", ["iec"]) is False


def test_the_matcher_accepts_any_of_its_patterns_and_no_others(matcher):
    """A component rule is a set of authored patterns, and matching is a disjunction over them."""
    patterns = ["nirspec", "miri", "fgs"]
    assert matcher("jwst_miri_imager", patterns) is True
    assert matcher("fgs_guider_a", patterns) is True
    assert matcher("nircam_module_b", patterns) is False
    assert matcher("anything", []) is False, "no patterns can never match"


def test_a_token_starts_after_punctuation_and_not_after_a_digit(matcher):
    """The boundary is any non-alphanumeric character, so digits stay inside a token rather than opening one.

    Exporters write `mirror_segment`, `mirror-segment` and `mirror.segment` for the same thing, and all three
    have to match. `mirror01segment` does not, and should not: a digit run is part of the word it sits in, which
    is what keeps `iec` from matching inside a numbered `armpiece04`.
    """
    for name in ("mirror-segment", "mirror.segment", "mirror_segment", "mirror/segment", "segment", "segment_a1"):
        assert matcher(name, ["segment"]) is True, name
    for name in ("subsegment", "xsegment", "mirror01segment"):
        assert matcher(name, ["segment"]) is False, name


def test_label_scoring_is_the_standard_definition_including_its_edge_cases():
    """Macro F1 over classes is the headline label number, so its per-class terms must be exact."""
    score = nbsource.load_function("label_score", {})
    tp, precision, recall, f1 = score({"a", "b", "c", "d"}, {"a", "b", "x"})
    assert (tp, precision, recall) == (2, 2 / 3, 0.5)
    assert f1 == pytest.approx(2 * (2 / 3) * 0.5 / ((2 / 3) + 0.5))

    _, precision, recall, f1 = score({"a"}, {"a"})
    assert (precision, recall, f1) == (1.0, 1.0, 1.0)
    _, precision, recall, f1 = score({"a"}, {"b"})
    assert (precision, recall, f1) == (0.0, 0.0, 0.0), "a prediction that shares nothing with the reference scores zero, not undefined"
    _, precision, recall, f1 = score({"a"}, set())
    assert precision != precision, "an empty prediction has no precision to report, and nan says so rather than zero"
    assert (recall, f1) == (0.0, 0.0)


def test_remediation_routing_says_when_an_owner_was_assumed():
    """An unowned finding is one that gets lost, so the default has to be visible as a default."""
    env = {"REMEDIATION_OWNER_TABLE": {"no_unresolved_assets": "Swapnil"}, "REMEDIATION_DEFAULT_OWNER": "Arthur"}
    owner_of = nbsource.load_function("remediation_owner", env)
    assert owner_of("no_unresolved_assets") == ("Swapnil", True)
    assert owner_of("some_new_rule") == ("Arthur", False)


def test_a_disposition_names_the_stage_that_owns_the_repair():
    """Authored, inherited-and-composed, and merely inherited are three different pieces of work."""
    env = {"VALIDATOR_AUTHORED_ISSUE_MAX": 0, "VALIDATOR_RULE_BUDGET_TABLE": {"missing_reference": 12}}
    disposition_for = nbsource.load_function("disposition_for", env)
    assert "authored by this pipeline" in disposition_for("missing_reference", True, "authored")
    assert "ratcheted at 12" in disposition_for("missing_reference", True, "inherited")
    assert "inventoried without a budget" in disposition_for("unbudgeted_rule", True, "inherited")
    assert disposition_for("unbudgeted_rule", False, "inherited") == "inherited from the delivered conversion; repair in the rebuild"


@pytest.fixture
def reviews(tmp_path):
    """The review validator and gate over a snapshot directory the test writes records into."""
    env = {
        "json": json, "DIR_REVIEWS_SNAPSHOT": tmp_path,
        "REVIEW_FIELDS": ["reviewer", "date", "findings", "disposition_per_finding", "recommendation",
                          "attestation", "recorded_by", "artifact_stable_sha256"],
    }
    validate = nbsource.load_function("validate_review", env)
    return validate, tmp_path, env


def valid_record(**overrides):
    record = {"reviewer": "Michal", "date": "2026-08-05", "findings": ["one", "two"],
              "disposition_per_finding": ["fixed", "deferred"], "recommendation": "approve",
              "attestation": "admin_recorded_on_behalf", "recorded_by": "apmc5",
              "artifact_stable_sha256": "a" * 64}
    record.update(overrides)
    return record


def test_a_complete_review_record_validates(reviews):
    """The pass case: this is what a recorded review has to look like to count as evidence."""
    validate, snapshot, _ = reviews
    (snapshot / "contract.json").write_text(json.dumps(valid_record()))
    record, problems = validate("contract.json", expected_stable_sha="a" * 64)
    assert problems == []
    assert record["reviewer"] == "Michal"


def test_a_missing_record_is_a_problem_rather_than_an_exception(reviews):
    """Most review records do not exist yet, and the gate reports that state every run."""
    validate, _, _ = reviews
    record, problems = validate("absent.json")
    assert record is None and problems == ["record missing: absent.json"]


def test_content_that_drifted_after_review_reopens_the_gate(reviews):
    """A review approves a specific artifact, and the run may have rebuilt it since.

    The record carries the stable hash of what was reviewed, so a rerun that changed the reviewed content has an
    approval for something else. That has to reopen rather than carry forward, which is the whole reason the
    hash is in the record.
    """
    validate, snapshot, _ = reviews
    (snapshot / "contract.json").write_text(json.dumps(valid_record()))
    _, problems = validate("contract.json", expected_stable_sha="b" * 64)
    assert len(problems) == 1
    assert "content drifted after review, gate reopens" in problems[0]


@pytest.mark.parametrize("broken,expected", [
    ({"recommendation": "revise"}, "recommendation is revise"),
    ({"attestation": "self_attested"}, "attestation must be admin_recorded_on_behalf"),
    ({"recorded_by": "someone_else"}, "attestation must be admin_recorded_on_behalf"),
    ({"disposition_per_finding": ["only one"]}, "findings and dispositions differ in length"),
])
def test_every_way_a_record_can_fall_short_is_named(reviews, broken, expected):
    """A gate that reports one generic failure cannot be acted on; each problem names itself."""
    validate, snapshot, _ = reviews
    (snapshot / "contract.json").write_text(json.dumps(valid_record(**broken)))
    _, problems = validate("contract.json")
    assert any(expected in p for p in problems), problems


def test_a_record_missing_fields_reports_each_one(reviews):
    """A truncated record must not pass the later checks by accident, and it must say what is absent."""
    validate, snapshot, env = reviews
    (snapshot / "thin.json").write_text(json.dumps({"reviewer": "Michal"}))
    _, problems = validate("thin.json")
    assert len(problems) == len(env["REVIEW_FIELDS"]) - 1
    assert all(p.startswith("missing field ") for p in problems)


def test_the_review_gate_needs_the_required_count_of_clean_records():
    """Two reviewers means two valid records, and one valid record is still pending."""
    entries = {
        "W1-D": [{"record": valid_record(reviewer="Michal"), "problems": []},
                 {"record": valid_record(reviewer="Chenchen"), "problems": []}],
        "W2-H": [{"record": valid_record(), "problems": ["recommendation is revise"]}],
        "W2-E": [],
    }
    gate = nbsource.load_function("review_gate", {"review_results": entries})
    state, summary = gate("W1-D", 2)
    assert state == "pass" and "Michal" in summary and "Chenchen" in summary
    assert gate("W1-D", 3)[0] == "pending", "three required and two provided is pending"
    state, summary = gate("W2-H", 1)
    assert state == "pending" and "recommendation is revise" in summary
    state, summary = gate("W2-E", 1)
    assert state == "pending" and "no records" in summary


def test_every_csv_read_is_labelled_by_the_file_it_reads():
    """The label is the memo key for "already measured", so two reads may not share one.

    Both Horizons ephemerides were read as `dread_csv("matches[0]", matches[0], ...)` — the text of the
    argument, not the file. The first read raced the three parsers and the second matched an already-measured
    label, skipped the race and went to cuDF unconditionally. Two tables, one parse in the audit log, and a
    guaranteed backend split between frames the next line joins.
    """
    labels, shared = [], []
    for index, source in nbsource.code_cells():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "dread_csv" and len(node.args) >= 2):
                continue
            label, path = ast.unparse(node.args[0]), ast.unparse(node.args[1])
            labels.append(label)
            # A constant label names one file, so the path it is given has to be one file: a registered
            # upper-case constant. `dread_csv("csv_path", csv_path)` inside a per-body function is lexically
            # unique and still one label for two files, which is how the ephemeris reads came to share one
            # after the first round of this bar.
            if isinstance(node.args[0], ast.Constant) and not (isinstance(node.args[1], ast.Name) and path.isupper()):
                shared.append(f"cell {index}: label {label} against path {path}")
    assert labels, "no CSV read is going through the dispatcher any more"
    assert len(set(labels)) == len(labels), f"two CSV reads share a dispatcher label, so only the first is measured: {sorted(labels)}"
    assert not shared, ("a CSV read has a fixed label and a path that is not a registered constant, so one label covers "
                        "however many files that expression takes: " + "; ".join(shared))


def test_no_frame_is_joined_to_another_without_aligning_their_backends():
    """A join is the first operation with two frames in it, and the compatibility surface stops there.

    pandas is given the pieces of the cuDF surface this notebook uses, so single-frame methods work whichever
    backend produced the frame and a caller never learns which one did. `left.merge(right)` cannot work that
    way: one object's method will not accept the other's type, and the dispatcher chooses per path precisely so
    that two paths may choose differently. `dmerge` aligns first and logs the move.
    """
    offenders = []
    for index, source in nbsource.code_cells():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        # dmerge is where the aligned join is finally performed, so it is the one place allowed to call the
        # method; everything inside it is skipped by dropping the whole function body from the walk.
        exempt = {id(inner) for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "dmerge"
                  for inner in ast.walk(node)}
        for node in ast.walk(tree):
            if id(node) in exempt:
                continue
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "merge"):
                continue
            call = ast.unparse(node)
            # The dispatcher's calibration races the two backends against each other on purpose, with both
            # operands of each race built on the one backend it is timing.
            if any(token in call for token in ("_pdf", "_gdf", "_wg")):
                continue
            offenders.append(f"cell {index}: {call[:90]}")
    assert not offenders, ("a join calls .merge on a frame directly, so it fails whenever the dispatcher put its "
                           "two operands on different backends; use dmerge: " + "; ".join(offenders))
