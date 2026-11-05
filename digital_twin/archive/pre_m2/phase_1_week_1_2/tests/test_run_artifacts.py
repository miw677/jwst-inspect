"""Integration checks over a completed run tree: the manifest, the attestation chain, and the documents.

Everything else in this suite tests a function. These tests read what a real run actually produced on real
data, which is the only way to catch the class of failure where each function is correct and the assembled
record still disagrees with itself: a manifest listing a file that has since changed, a registry that covers
fewer paths than the bundle carries, a state in `results.json` that the acceptance CSV scores differently, or a
release gate that reads open while a release-tier row fails.

They run against the newest run tree in the checkout and skip when there is none. Where a check depends on a
field a later revision introduced, it skips with that field named rather than failing an older tree, so this
file can be run against an archived run without producing false findings.
"""
from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import os

import pytest

import nbsource

RELEASE_STATUSES = {"pass", "fail", "pending", "deferred", "to_review", "expected_gap"}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture(scope="module")
def reports(latest_run):
    if latest_run is None:
        pytest.skip("no completed run tree in this checkout")
    return latest_run / "outputs" / "reports"


def test_the_results_object_names_the_run_it_sits_in(results, latest_run):
    """A results file carrying another run's id is the simplest way for evidence to end up misattributed."""
    assert results["run_id"] == latest_run.name
    assert results["run_mode"] in ("test", "member_reproducible", "full_scientific")
    assert results["elapsed_s"] > 0
    for key in ("plan", "hashes", "states", "state_vector", "acceptance", "experiments", "deliverables", "release_gate"):
        assert key in results, f"results.json carries no {key} section"


def test_every_state_is_named_once_and_carries_its_evidence(results):
    """The state vector is the graph the gate and both reports render from, so duplicates would be ambiguous."""
    names = [row["state"] for row in results["state_vector"]]
    assert len(names) == len(set(names)), f"duplicate state row(s): {sorted({n for n in names if names.count(n) > 1})}"
    assert set(names) == set(results["states"]), "the state map and the state vector must describe the same graph"
    missing_evidence = [row["state"] for row in results["state_vector"] if not row.get("evidence")]
    assert not missing_evidence, f"state row(s) with no evidence: {missing_evidence}"
    for row in results["state_vector"]:
        assert results["states"][row["state"]] == row["value"], f"state {row['state']} has two values in one results file"


def test_the_acceptance_csv_and_the_results_object_agree_row_for_row(results, reports):
    """Two artifacts a reviewer reads independently, built from one list; a disagreement means one is stale."""
    rows = list(csv.DictReader(open(reports / "acceptance_week1_2.csv")))
    assert len(rows) == len(results["acceptance"])
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids)), f"duplicate acceptance id(s) in the CSV: {sorted({i for i in ids if ids.count(i) > 1})}"
    by_id = {row["id"]: row for row in rows}
    for record in results["acceptance"]:
        csv_row = by_id.get(record["id"])
        assert csv_row is not None, f"{record['id']} is in results.json and not in the CSV"
        assert csv_row["status"] == record["status"], f"{record['id']} is {record['status']} in results.json and {csv_row['status']} in the CSV"
        assert csv_row["tier"] == record["tier"] and csv_row["owner"] == record["owner"]
        assert record["status"] in RELEASE_STATUSES, f"{record['id']} carries the unknown status {record['status']}"
        assert record["measured"], f"{record['id']} has no measured value, so it scores nothing"


def test_a_failing_release_row_leaves_the_gate_closed(results):
    """The fail-open shape the review found: a gate that reads ready while a release-tier bar is failing."""
    gate = results["release_gate"]
    failing = [r["id"] for r in results["acceptance"] if r["tier"] == "release" and r["status"] != "pass"]
    if failing:
        assert not gate["release_ready"], f"the gate reads ready while release rows {failing} are not pass"
        blocking = {r["id"] for r in gate["release_rows"]["blocking"]}
        assert set(failing) == blocking, f"the gate's blocking list {sorted(blocking)} is not the failing rows {failing}"
    assert gate["release_rows"]["total"] == sum(1 for r in results["acceptance"] if r["tier"] == "release")
    counted = sum(gate["release_rows"]["by_status"].values())
    assert counted == gate["release_rows"]["total"], "the gate's status counts do not add up to its own row count"


def test_the_gate_never_declares_a_release_from_inside_the_notebook(results):
    """Packaging decides after the bundle verifies, so the notebook's copy of the gate is always closed."""
    gate = results["release_gate"]
    assert gate["written_by"] == "notebook"
    assert gate["release_ready"] is False and gate["release_ready_reason"]
    unevaluated = [r["state"] for r in gate["required_states"] if r["measured"] == "not_evaluated_in_notebook"]
    assert unevaluated, "at least the packaging-decided states must be unevaluated at notebook exit"
    for row in gate["required_states"]:
        assert row["holds"] == (row["measured"] == row["required"]), f"state {row['state']} reports holds={row['holds']} against measured {row['measured']} and required {row['required']}"


def test_the_final_manifest_still_describes_the_files_on_disk(packaged_run):
    """An attestation is a claim about bytes, and this is the claim, re-checked against the bytes."""
    manifest = packaged_run / "outputs" / "final_manifest.csv"
    if not manifest.exists():
        pytest.skip("this run was not packaged, so it has no final manifest")
    rows = list(csv.DictReader(open(manifest)))
    assert rows, "an empty manifest attests to nothing"
    # A path the run declares volatile is one it keeps writing: the run log takes a narration line every thirty
    # seconds for as long as the kernel is open, so its digest is a snapshot of when packaging hashed it and the
    # file on disk is legitimately later. The packaging script draws the same distinction for the same reason.
    volatile = tuple(g.strip() for g in os.environ.get(
        "DT_P1_REGISTRY_VOLATILE_GLOBS",
        "**/.ipynb_checkpoints/**,**/__pycache__/**,**/*.pyc,**/*.tmp,**/cufile.log,outputs/logs/run_*.log,"
        "outputs/reports/artifact_registry.*,checkpoints/**").split(",") if g.strip())
    mismatched, absent, drifted = [], [], []
    for row in rows:
        path = packaged_run / row["path"]
        if not path.exists():
            absent.append(row["path"])
        elif int(row["bytes"]) != path.stat().st_size or sha256_file(path) != row["sha256"]:
            declared = any(fnmatch.fnmatch(row["path"], glob) for glob in volatile)
            (drifted if declared else mismatched).append(row["path"])
    assert not absent, f"{len(absent)} manifest path(s) no longer exist: {absent[:5]}"
    assert not mismatched, f"{len(mismatched)} manifest path(s) changed after they were hashed: {mismatched[:5]}"


def test_the_checksum_file_and_the_manifest_are_the_same_attestation(packaged_run):
    """Two files, one list; a bundle verified against one and promoted on the other proves nothing."""
    manifest = packaged_run / "outputs" / "final_manifest.csv"
    sums = packaged_run / "SHA256SUMS"
    if not (manifest.exists() and sums.exists()):
        pytest.skip("this run was not packaged, so it has no checksum file")
    from_manifest = {row["path"]: row["sha256"] for row in csv.DictReader(open(manifest))}
    from_sums = {}
    for line in sums.read_text().splitlines():
        if line.strip():
            digest, path = line.split(None, 1)
            from_sums[path.strip()] = digest
    assert from_sums == from_manifest, (
        f"the two attestations differ: {len(set(from_sums) ^ set(from_manifest))} path(s) in one and not the other, "
        f"{sum(1 for p in set(from_sums) & set(from_manifest) if from_sums[p] != from_manifest[p])} with different digests")


def test_every_manifest_path_carries_a_provenance_record(packaged_run, results):
    """Registry coverage is a release bar because existence is not provenance: a file with no producer step,
    no sources and no parameter hash cannot be traced to the work that made it, which is the whole claim the
    bundle makes."""
    registry = packaged_run / "outputs" / "reports" / "artifact_registry.jsonl"
    manifest = packaged_run / "outputs" / "final_manifest.csv"
    if not (registry.exists() and manifest.exists()):
        pytest.skip("this run was not packaged, so coverage is not final")
    rows = [json.loads(line) for line in registry.read_text().splitlines() if line.strip()]
    latest = {}
    for row in rows:
        latest[row["path"]] = row
    # The exemptions are the run's own ratified list rather than a second one kept here, which is how a bytecode
    # cache exempted by the notebook still failed this test: the two lists had drifted apart.
    volatile = [pattern.strip() for pattern in nbsource.knob_default("REGISTRY_VOLATILE_GLOBS").split(",") if pattern.strip()]
    manifest_paths = [row["path"] for row in csv.DictReader(open(manifest))
                      if not any(fnmatch.fnmatch(row["path"], pattern) for pattern in volatile) and not row["path"].endswith(".tmp")]
    uncovered = [path for path in manifest_paths if path not in latest]
    orphans = [path for path in latest if not (packaged_run / path).exists()]
    assert not uncovered, f"{len(uncovered)} of {len(manifest_paths)} manifest path(s) carry no provenance row: {uncovered[:6]}"
    assert not orphans, f"the registry references {len(orphans)} file(s) that do not exist: {orphans[:5]}"
    for row in rows:
        assert row["producer"], f"{row['path']} has a registry row with no producer step"
        assert row["run_id"] == results["run_id"], f"{row['path']} was registered under run {row['run_id']}"


def test_the_registry_records_whether_each_artifact_was_measured_or_restored(packaged_run):
    """A resumed run mixes this attempt's work with an earlier attempt's, and the rows have to say which."""
    registry = packaged_run / "outputs" / "reports" / "artifact_registry.jsonl"
    if not registry.exists():
        pytest.skip("no registry in this run tree")
    rows = [json.loads(line) for line in registry.read_text().splitlines() if line.strip()]
    if not any("origin" in row for row in rows):
        pytest.skip("this run predates the measured-versus-restored provenance stamp")
    # The file is appended to across the attempts of a run, and a path written again in a later attempt has a
    # later row. Coverage, provenance and the bundle all read the newest row for a path, so that is the
    # registry this bar judges; the superseded rows are the run's history.
    current = {row["path"]: row for row in rows}.values()
    unstamped = [row["path"] for row in current if row.get("origin") != "measured"]
    assert not unstamped, ("a registry row is written when bytes are written, so its origin is always measured; "
                           f"{len(unstamped)} row(s) say otherwise: {sorted(unstamped)[:5]}")
    assert all(isinstance(row.get("attempt"), int) and row["attempt"] >= 1 for row in current), "every row must name the attempt that wrote it"


def test_the_slurm_snapshot_declares_itself_non_terminal(reports):
    """A batch run's own accounting is mid-flight by construction, and the file has to say so."""
    allocation = json.loads((reports / "gpu_allocation.json").read_text())
    if "sacct_is_terminal" not in allocation:
        pytest.skip("this run predates the terminal-accounting split")
    assert allocation["sacct_is_terminal"] is False
    terminal = allocation["terminal_accounting"]
    assert terminal["path"].endswith(".slurm_accounting.json")
    assert terminal["state"] in ("queued", "not_queued", "expected_none_no_scheduler_parent")
    assert terminal["reason"], "an unqueued accounting job is a gap, and the record must explain which case this is"


def test_every_experiment_decision_cites_its_states_and_its_evidence(results, latest_run):
    """A decision that names a file rather than a digest cannot be checked by anyone reading it later."""
    decisions = (latest_run / "decisions.md").read_text()
    for experiment in results["experiments"]:
        assert experiment["decision"] in ("advance", "iterate")
        entry = [line for line in decisions.splitlines() if f"{experiment['id']} {experiment['task']}" in line]
        assert len(entry) == 1, f"decisions.md carries {len(entry)} entries for {experiment['id']}, expected exactly one"
        assert f"decision {experiment['decision']}" in entry[0]
        if "evidence_rows" not in experiment:
            continue
        for row in experiment["evidence_rows"]:
            assert row["sha256"][:16] in entry[0], f"the {experiment['id']} entry does not carry the digest of {row['path']}"
            assert (latest_run / row["path"]).exists(), f"{experiment['id']} cites {row['path']}, which is not in the run tree"
            assert sha256_file(latest_run / row["path"]) == row["sha256"], f"{row['path']} changed after {experiment['id']} cited it"


def test_no_experiment_advances_on_a_state_the_graph_scores_as_failing(results):
    """The review found a render experiment reading advance while its own acceptance row read fail."""
    states = results["states"]
    for experiment in results["experiments"]:
        deciding = experiment.get("evidence_states") or {}
        if experiment["decision"] != "advance" or not deciding:
            continue
        for state, value in deciding.items():
            assert states.get(state) == value, f"{experiment['id']} advanced on {state}={value} while the graph holds {states.get(state)}"


def test_the_release_pass_reports_the_delivered_asset_gaps_the_rebuild_owns(results):
    """The contract rules exist to fail this asset, and the run has to report which rules and how many."""
    validator = results["validator"]
    assert validator["engine_version"], "the contract engine version is part of every rule result's meaning"
    failing = validator["contract_release_failing"]
    assert isinstance(failing, list)
    if not failing:
        pytest.skip("this run's release pass found no failing contract rule, so there is nothing to attribute")
    assert validator["asset_validator_state"], "the Kit-lane validator state must be recorded beside the in-kernel rules"
    gate_metadata = results["release_gate"]["metadata"]
    assert gate_metadata["expected_phase_gap"] is True, "a release pass with failing rules is the expected Phase 1 gap, and the gate must say so"
    assert any(rule in gate_metadata["expected_phase_gap_reason"] for rule in failing), \
        "the gate's reason must name the rules that are failing, not describe the situation in general"


def test_the_document_lint_ran_and_found_nothing(results):
    """The linter is only evidence if its result is recorded in the run rather than printed and forgotten."""
    if "document_lint" not in results:
        pytest.skip("this run predates the document linter")
    lint = results["document_lint"]
    assert lint["state"] == "documents_consistent", f"the run's own documents disagree: {lint['problems'][:4]}"
    assert len(lint["documents"]) >= 5, "the linter must cover the generated documents and the notebook source"


def test_the_reports_carry_the_state_matrix_they_claim_to(reports, results):
    """Both reports render from the state graph, so every state must appear in both at the graph's value."""
    for name in ("execution_report.md", "review_report.md"):
        text = (reports / name).read_text()
        assert results["run_id"] in text, f"{name} does not name the run it reports on"
        for state, value in results["states"].items():
            assert f"**{state}:** {value}" in text, f"{name} omits or disagrees on {state}={value}"
