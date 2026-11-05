#!/usr/bin/env python3
"""Compare the drill run's deterministic artifacts against the reference run and write reviews/reproduction_drill.json (admin-attested infrastructure verification)."""
import csv
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import yaml

ref_root, drill_root, ref_run_id, drill_user, job_id = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]

def stable_sha256(payload, volatile_keys=("generated_utc", "generator")):
    """Return the sha256 of a dict serialized without its volatile provenance keys."""
    stable = {k: v for k, v in payload.items() if k not in volatile_keys}
    return hashlib.sha256(json.dumps(stable, sort_keys=True, default=str).encode()).hexdigest()

def manifest_map(root):
    """Load path-to-sha256 from a run manifest."""
    with open(root / "outputs/run_manifest.csv") as f:
        return {r["path"]: r["sha256"] for r in csv.DictReader(f)}

ref_m, drill_m = manifest_map(ref_root), manifest_map(drill_root)
compared, matched, mismatched = 0, 0, []

# Byte-identical artifacts: converted textures and the ephemeris parquet are deterministic end to end.
byte_identical_prefixes = ("materials/textures_model_a/", "outputs/ephemeris/")
for path, sha in sorted(ref_m.items()):
    if path.startswith(byte_identical_prefixes) and not path.endswith("manifest.csv"):
        compared += 1
        if drill_m.get(path) == sha:
            matched += 1
        else:
            mismatched.append({"path": path, "kind": "byte", "reference": sha[:16], "drill": str(drill_m.get(path))[:16]})

# Stable-content artifacts: interface drafts and the zone list compare with volatile provenance keys removed; location-dependent stage paths normalize to their file names so the comparison measures content, not where the copy lives.
def normalize_paths(payload):
    """Reduce any source_stage path fields to file names so identical content hashes identically across roots."""
    if isinstance(payload.get("source_stage"), dict):
        payload["source_stage"] = {k: Path(str(v)).name for k, v in payload["source_stage"].items()}
    return payload

stable_specs = [("interface/scene_contract_v1_draft.yaml", yaml.safe_load), ("interface/semantic_labels_v1_draft.json", json.loads), ("docs/zone_knobs.yaml", yaml.safe_load)]
for rel, loader in stable_specs:
    compared += 1
    ref_sha = stable_sha256(normalize_paths(loader((ref_root / rel).read_text())))
    drill_sha = stable_sha256(normalize_paths(loader((drill_root / rel).read_text())))
    if ref_sha == drill_sha:
        matched += 1
    else:
        mismatched.append({"path": rel, "kind": "stable_content", "reference": ref_sha[:16], "drill": drill_sha[:16]})

# Verdict-level agreement: the validator verdicts and per-check results must be identical.
for rel in ("outputs/reports/validator_scene_check_model_a.json", "outputs/reports/validator_model_a.json", "outputs/reports/validator_negative_control.json"):
    compared += 1
    ref_r, drill_r = json.loads((ref_root / rel).read_text()), json.loads((drill_root / rel).read_text())
    same = ref_r["verdict"] == drill_r["verdict"] and [(c["check_id"], c["result"]) for c in ref_r["checks"]] == [(c["check_id"], c["result"]) for c in drill_r["checks"]]
    if same:
        matched += 1
    else:
        mismatched.append({"path": rel, "kind": "verdict", "reference": ref_r["verdict"], "drill": drill_r["verdict"]})

record = {
    "criterion_id": "W2-I",
    "drill_user": drill_user,
    "slurm_job": job_id,
    "drill_root": str(drill_root),
    "source_run_id": ref_run_id,
    "compared": compared,
    "matched": matched,
    "mismatched": mismatched,
    "status": "reproduced" if compared and not mismatched else "diverged",
    "scope_note": "infrastructure verification of the release artifact (paths, shared environment, permissions, determinism) executed by an unprivileged non-member account; not member onboarding evidence; MLflow off by design because credentials are personal",
    "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    "recorded_by": "apmc5",
    "attestation": "admin_recorded_on_behalf",
}
out = ref_root / "reviews/reproduction_drill.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(record, indent=2))
print(f"drill comparison: {matched}/{compared} matched, status {record['status']}; record at {out}")
if mismatched:
    for m in mismatched:
        print(f"  mismatch {m}")
