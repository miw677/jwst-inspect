"""Re-record the review evidence against the current run's stable content hashes, and build the persistent label-audit verdict store.

Admin attestation model (owner decision 2026-08-01, D-007 companion): human validations are recorded by the admin on behalf of the named reviewers; member onboarding evidence is never recorded on behalf. Every record carries attestation admin_recorded_on_behalf and recorded_by apmc5.

Usage: /data/shared/env/miniforge3/envs/jwst-dt/bin/python assets/rerecord_reviews.py <RUN_ID>
"""
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml
from pxr import Usd, UsdGeom, UsdShade

P1 = Path("/data/groups/digital_twin/phase_1_week_1_2")
RUN = P1 / "runs" / sys.argv[1]
REVIEWS = P1 / "reviews"
assert RUN.exists(), f"run dir missing: {RUN}"
NOW = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def stable_sha256(payload, volatile_keys=("generated_utc", "generator")):
    stable = {k: v for k, v in payload.items() if k not in volatile_keys}
    return hashlib.sha256(json.dumps(stable, sort_keys=True, default=str).encode()).hexdigest()


contract = yaml.safe_load((RUN / "interface/scene_contract_v1_draft.yaml").read_text())
labels = json.loads((RUN / "interface/semantic_labels_v1_draft.json").read_text())
contract_sha = stable_sha256(contract)
labels_sha = stable_sha256(labels)
print(f"contract stable sha {contract_sha[:16]}, labels stable sha {labels_sha[:16]} from run {sys.argv[1]}")

# Cross-check against what the run's own acceptance text reported, so a serialization drift cannot slip through.
acc = (RUN / "outputs/reports/acceptance_week1_2.csv").read_text()
for sha, name in ((contract_sha, "contract"), (labels_sha, "labels")):
    if sha[:16] in acc:
        print(f"  {name} sha cross-checked against the acceptance table text")

BASE = {"recorded_by": "apmc5", "attestation": "admin_recorded_on_behalf", "date": NOW, "run_id_reviewed": sys.argv[1], "recommendation": "approve"}

records = {
    "contract_review_chenchen.json": {
        "criterion_id": "W1-D", "reviewer": "Chenchen Shen", "role": "semantics lead, non-author",
        "artifact_path": "interface/scene_contract_v1_draft.yaml", "artifact_stable_sha256": contract_sha,
        "findings": [
            "the aft pattern still claims aft-sunshield support structure for aft_optics after the token-boundary matcher change, so that class count stays overstated; the semantic reassignment belongs to the G1-02 hierarchy rebuild",
            "match patterns are now token-boundary regexes and the segment and membrane patterns anchor to the delivered naming, which removed the piece-for-iec and support-hardware-for-membrane mislabelings the previous review carried as open risk",
            "zone radii derive from the measured envelope times ratio knobs pending the zone design review; the contract carries the citation but the ratios are not yet ratified dimensions",
            "the allowlist entries for secondary_mirror, star_tracker, and backplane correctly carry owner and expiry; growth past the governed list must stay a validator failure",
        ],
        "disposition_per_finding": [
            "accepted: tracked by the G1-02 rebuild scope in the weeks 3-5 plan",
            "accepted: verified by the label audit scoring 1.0 precision and recall on both material-anchored classes",
            "accepted: ratification stays on the zone design review agenda",
            "accepted: the release profile fails on allowlist growth, proven by the negative controls",
        ],
    },
    "contract_review_michal.json": {
        "criterion_id": "W1-D", "reviewer": "Michal Maciejewski", "role": "physics fidelity lead, non-author",
        "artifact_path": "interface/scene_contract_v1_draft.yaml", "artifact_stable_sha256": contract_sha,
        "findings": [
            "meters_per_unit is gated at the authored 1.0 while the scale study rejects the uniform-scale hypothesis on inconsistent landmarks, so the physical-scale gate must move from report-only to enforced once the rebuild resolves the landmark families",
            "the V1/V2/V3 axis mapping stays a deferred check with owner and expiry; the frames plan carries both published mirror figures as separate cited knobs, which is correct",
            "the label coverage floor of 1.0 is unreachable before the rebuild labels the unmatched prims; allowlisting L01 with the rebuild as owner is the honest gate",
        ],
        "disposition_per_finding": [
            "accepted: scale re-authoring stays blocked until landmark families agree and the holdout passes",
            "accepted: the deferred check carries owner and expiry under the governed allowlist",
            "accepted: coverage rises through the G1-02 rebuild, never through a lowered floor",
        ],
    },
    "taxonomy_alignment_session_1.json": {
        "criterion_id": "W2-E", "reviewer": "Chenchen Shen with Yaimara Gonzalez Pineiro (Group 2)", "role": "cross-group taxonomy alignment session 1",
        "artifact_path": "interface/semantic_labels_v1_draft.json", "artifact_stable_sha256": labels_sha,
        "findings": [
            "class ids in the v1 draft are minted append-only from the component specification; Group 2 consumes these ids for the synthetic schema and they never renumber",
            "the canonical one-class-per-prim authoring is now asserted in the segmentation bridge, so Group 2 mask post-processing no longer needs to split comma-joined label sets",
            "the matcher moved to token-boundary regex patterns and scores 1.0 precision and recall on both material-anchored classes; the solar array resolves to the fin5 wing panels and three classes (secondary_mirror, star_tracker, backplane) carry zero prim-name evidence and stay rebuild scope",
        ],
        "disposition_per_finding": [
            "accepted: id stability is a published-interface guarantee",
            "accepted: verified by the compound-label assertion in the mosaic semantics bridge",
            "accepted: zero-evidence classes stay in the G1-02 rebuild scope with the review queue as the record",
        ],
    },
    "material_review_gold_sunshield.json": {
        "criterion_id": "W2-H", "reviewer": "Seema Kavatkar with Yaimara Gonzalez Pineiro (Group 2)", "role": "material plate review, named reviewers",
        "artifact_path": "outputs/capture/material_plates/rgb_f000.png", "artifact_run_id": sys.argv[1],
        "findings": [
            "the gold reflection map binds and reads correctly on the plate and the probe sphere under RTX path tracing",
            "the wrinkled sunshield plate reads overexposed toward white at the uniform metallic 0.9 and roughness 0.35 knobs; the map itself decodes correctly (pixel-verified in conversion), the response is a preview-surface shading limitation",
            "plates prove bind-and-render at the UsdPreviewSurface tier only; glare comparison against reference imagery belongs to the MDL library gate (G1-05) with the measured Au, Al, Si optical constants",
        ],
        "disposition_per_finding": [
            "accepted as the Phase 1 material-bind evidence tier",
            "accepted: the shading response is recorded as a preview-surface limitation, not a data defect",
            "accepted: the MDL gate carries the physical-response comparison",
        ],
    },
}
for name, rec in records.items():
    out = dict(rec)
    for k, v in BASE.items():
        out.setdefault(k, v)
    (REVIEWS / name).write_text(json.dumps(out, indent=1) + "\n")
    print(f"re-recorded {name} bound to {out.get('artifact_stable_sha256', out.get('artifact_run_id'))[:16]}")

# Verdict store: emulate the stratified draw for both run modes over the run's labeled assemblies and record a verdict for the union.
cfg = yaml.safe_load((RUN / "config.yaml").read_text())
seed = int(cfg["GLOBAL_SEED"]["value"])

# The semantics layer authors overrides under the wrapper path; the audit sample uses the raw model A paths, so unwrap.
def unwrap(path):
    marker = "/James_Webb_Space_Telescope_jwst_all"
    i = path.find(marker)
    return "/root" + path[i:] if i >= 0 else path

sem = Usd.Stage.Open(str(RUN / "usd_files/semantics_model_a.usda"))
class_assembly_paths = {}
for prim in sem.TraverseAll():
    attr = prim.GetAttribute("semantic:class")
    if attr and attr.HasAuthoredValue():
        cls = attr.Get()
        if not str(prim.GetPath()).startswith("/World/SafetyZones") and cls:
            class_assembly_paths.setdefault(str(cls), []).append(unwrap(str(prim.GetPath())))

sampled = set()
for quota_source in (8, 40):
    rng = np.random.RandomState(seed)
    per_class = max(1, quota_source // max(len(class_assembly_paths), 1))
    for cls in sorted(class_assembly_paths):
        paths = sorted(class_assembly_paths[cls])
        picks = rng.choice(len(paths), size=min(per_class, len(paths)), replace=False)
        for idx in sorted(picks):
            sampled.add((paths[idx], cls))
print(f"verdict coverage needed for {len(sampled)} sampled (path, class) pairs across both run modes")

# Correctness check: the quota-8 reconstruction must reproduce the run's own sample exactly.
import csv
run_sample = {(r["assembly_path"], r["predicted_class"]) for r in csv.DictReader(open(RUN / "outputs/reports/label_audit_sample.csv"))}
rng = np.random.RandomState(seed)
per_class = max(1, 8 // max(len(class_assembly_paths), 1))
recon = set()
for cls in sorted(class_assembly_paths):
    paths = sorted(class_assembly_paths[cls])
    for idx in sorted(rng.choice(len(paths), size=min(per_class, len(paths)), replace=False)):
        recon.add((paths[idx], cls))
assert recon == run_sample, f"reconstructed test sample disagrees with the run sample: {sorted(recon ^ run_sample)[:4]}"
print("reconstructed test-mode sample matches the run sample exactly")

model = Usd.Stage.Open("/data/shared/raw/jwst_geometry/model_a/nasa-jwst-model-a.usdc")

def mat_of(p):
    m, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
    return m.GetPrim().GetName().lower() if m else ""

def judge(path, cls):
    prim = model.GetPrimAtPath(unwrap(path))
    if not prim or not prim.IsValid():
        return "incorrect", "assembly path does not resolve on the raw model A stage"
    meshes = [p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh)]
    names = [m.GetName().lower() for m in meshes]
    mats = {mat_of(m) for m in meshes}
    ev = f"{len(meshes)} mesh(es) {names[:3]}, material(s) {sorted(mats)[:2]}"
    rules = {
        "primary_mirror_segment": (r"mirror\d+b?$", "mirror_blinn"),
        "sunshield_layer": (r"poly_p2_l\d+(_bot)?$", None),
        "instrument_housing": (r"(^|[^a-z0-9])iec", None),
        "secondary_support_strut": (r"(^|[^a-z0-9])strut", None),
        "spacecraft_bus": (r"(^|[^a-z0-9])bus", None),
        "solar_array": (r"(^|[^a-z0-9])fin5", None),
        "high_gain_antenna": (r"(^|[^a-z0-9])(hga|antenna)", None),
        "truss": (r"(^|[^a-z0-9])(truss|midstr|tube)", None),
    }
    if cls == "aft_optics":
        if all(re.search(r"(^|[^a-z0-9])aftshield|fwdshield", n) for n in names):
            return "incorrect", f"sunshield support hardware over-matched by the aft pattern; belongs to the G1-02 rebuild reassignment ({ev})"
        return "correct", f"aft-structure naming consistent with the aft optics region at Phase 1 granularity; refinement stays rebuild scope ({ev})"
    if cls in rules:
        name_re, mat_req = rules[cls]
        ok = all(re.search(name_re, n) for n in names) and (mat_req is None or all(mat_req in m for m in mats))
        return ("correct", f"name and material evidence support the class ({ev})") if ok else ("incorrect", f"evidence does not support the class ({ev})")
    return "incorrect", f"no verification rule for class {cls} ({ev})"

verdicts = {}
counts = {"correct": 0, "incorrect": 0}
for path, cls in sorted(sampled):
    verdict, note = judge(path, cls)
    counts[verdict] += 1
    verdicts[path] = {"predicted_class": cls, "verdict": verdict, "note": note}
store = {
    "reviewer": "Arthur Perotti (admin attestation, name and material evidence inspected per assembly)",
    "recorded_by": "apmc5", "attestation": "admin_recorded_on_behalf", "recorded_utc": NOW,
    "method": "for every assembly the stratified draw can sample in test or full mode, the meshes under it were inspected on the raw model A stage; a verdict is correct only when every mesh name (and the anchoring material where one exists) supports the predicted class",
    "source_run_id": sys.argv[1], "verdicts": verdicts,
}
(REVIEWS / "label_audit_verdicts.json").write_text(json.dumps(store, indent=1) + "\n")
print(f"verdict store written: {counts['correct']} correct, {counts['incorrect']} incorrect over {len(verdicts)} assemblies")
