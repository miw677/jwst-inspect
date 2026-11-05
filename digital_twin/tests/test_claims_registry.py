"""The G1-30 claims registry: its structure holds, and every claim resolves to the sealed record it cites."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_claims_registry", ROOT / "tools" / "check_claims_registry.py")
tool = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tool
spec.loader.exec_module(tool)

REGISTRY = tool.load(ROOT / "research/claims_registry_v1.yaml")
BASES = tool.roots()
RECORDS_READABLE = readable.is_dir(BASES["records"] / "runs")
needs_records = pytest.mark.skipif(not RECORDS_READABLE, reason=f"records root {BASES['records']} is not readable here")


def claim(registry: dict, cid: str) -> dict:
    return next(c for c in registry["claims"] if c["id"] == cid)


def test_the_registry_structure_holds():
    assert tool.structure_errors(REGISTRY, ROOT) == []


def test_every_hypothesis_asks_a_registered_question_and_every_threshold_cites_a_source():
    questions = {p.stem for p in (ROOT / "research/questions").glob("rq_*.md")}
    assert {h["question"] for h in REGISTRY["hypotheses"]} <= questions
    assert all(t["source"] for t in REGISTRY["thresholds"])


def test_a_quantitative_claim_without_a_sealed_record_is_refused():
    registry = copy.deepcopy(REGISTRY)
    target = claim(registry, "C-01")
    target["evidence"] = [e for e in target["evidence"] if e["type"] not in tool.RECORD_EVIDENCE]
    assert any("C-01 is quantitative and cites no sealed record" in e for e in tool.structure_errors(registry, ROOT))


def test_unregistered_references_and_unbacked_support_are_refused():
    registry = copy.deepcopy(REGISTRY)
    registry["planned_runs"][0]["threshold"] = "TH-NONE"
    registry["claims"] = [c for c in registry["claims"] if c["hypothesis"] != "H-01"]
    errors = tool.structure_errors(registry, ROOT)
    assert any("threshold 'TH-NONE' is not registered" in e for e in errors)
    assert any("H-01 is supported with no claim behind it" in e for e in errors)


@needs_records
def test_every_claim_resolves_against_the_sealed_records():
    findings = tool.resolve(REGISTRY, BASES)
    failed = [f for f in findings if f.state == "FAILED"]
    assert failed == []
    assert {f.claim for f in findings if f.state == "RESOLVED"} == {c["id"] for c in REGISTRY["claims"]}


@needs_records
def test_a_recorded_value_that_disagrees_fails():
    item = copy.deepcopy(claim(REGISTRY, "C-10")["evidence"][0])
    item["checks"] = [{"key": "rtx_lanes_rasterizing", "op": "length", "value": 1}]
    state, detail = tool.resolve_item(item, BASES)
    assert state == "FAILED" and "recorded" in detail


@needs_records
def test_a_criterion_the_run_did_not_record_fails():
    item = copy.deepcopy(claim(REGISTRY, "C-03")["evidence"][0])
    item["criteria"] = ["FR-01", "FR-99"]
    state, detail = tool.resolve_item(item, BASES)
    assert state == "FAILED" and "FR-99" in detail


@needs_records
def test_a_record_without_a_seal_fails():
    item = copy.deepcopy(claim(REGISTRY, "C-03")["evidence"][0])
    item["record"] = "runs/lighting_epochs"
    state, detail = tool.resolve_item(item, BASES)
    assert state == "FAILED" and "not a sealed record" in detail


def test_pending_evidence_is_reported_and_only_strict_fails_on_it():
    item = {"type": "document", "path": "docs/handoffs/no_such_bundle/README.md", "contains": "x", "arrives_with": "request 0"}
    assert tool.resolve_item(item, BASES)[0] == "PENDING"
    del item["arrives_with"]
    assert tool.resolve_item(item, BASES)[0] == "FAILED"
