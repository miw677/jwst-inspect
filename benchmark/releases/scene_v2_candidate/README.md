# Scene v2 candidate: preparation and review

The Group 2 10K dataset candidate and supporting evidence are delivered in shared storage for review and a later scoped v2 handoff. Group 1 supplied the scene. This repository directory contains the package documentation and verified delivery identities; the shared paths below contain the data. A qualified v2 model package remains pending.

Start with [data_card.md](data_card.md), use the loading example below, and review [next_steps.md](next_steps.md). [inventory.json](inventory.json) records the observation time, source commits, report hashes, access checks and open integration PR revisions.

## Review guide

Read [delivery.md](delivery.md) for the shared-copy and inspection record,
[data_card.md](data_card.md) for scope, and [publication.md](publication.md)
for the v1-to-v2 format comparison and assembly requirements.
Review [next_steps.md](next_steps.md) for decisions and Group 3 inputs.
The shared candidate delivery is complete; model selection, a final release
contract and frozen scoring profile remain pending.

## Available now

| Item | Current state |
| --- | --- |
| Dataset | 10,000 independent views, paired RT/PT RGB, depth, semantic labels and metadata. Shared candidate is readable. |
| Generation report | PR #162 merged; checkpoints and schema passed. |
| Quality | 9,807 nominal passes and 193 failures; launch result remains FAIL. Later checks were skipped on affected frames. |
| Supporting records | All 417 files independently read and hash-checked; formal records intake remains unconfirmed. |
| Split | No accepted v2 release split is bound here; source run has null split identity. |
| Model | V2-trained UNet and DeepLabV3-R50 models are reported in [PR #187](http://jwst-ws:3970/jwst-inspect/jwst_inspect/pulls/187). Checkpoint selection and packaging remain pending; v1 weights are unsuitable for v2 use. |
| Integration | PRs #143 and #144 were open at the inventory snapshot; they are separate from this dataset preparation. |

Current source baseline is pinned in the inventory. Production ran from a different source commit, also pinned there. Copy identity does not establish regeneration repeatability.

## Review locations

The candidate and its evidence are delivered read-only to shared datasets (see [delivery.md](delivery.md)); set these on the workstation:

```bash
export V2_REVIEW_ROOT=/data/shared/datasets/benchmark_scene_v2_10k_candidate_20261014
export V2_EVIDENCE_ROOT=/data/shared/datasets/benchmark_scene_v2_10k_evidence_20261014
```

The working copies they were taken from stay at `/data/groups/benchmark/runs/group1_v2_10k_11173_candidate` and `/data/groups/benchmark/runs/group1_v2_10k_11173_evidence`.

The first directory contains `dataset/`, the four run-level reports, the data card, the consumer profile and the copy receipts and manifest. The second contains the supporting recovery and measurement records. The shared copies are a development delivery; accepted evidence links must still be replaced by verified retained `records/` references before a release. The preparation snapshot does not change historical receipts that still say access is pending.

## Minimal metadata loading example

Run from the repository root after setting the variables above. Python 3 standard library is sufficient. This reads one metadata file, checks its hash against the producer manifest, and prints camera metadata and the retained nominal result. It performs no image-quality assessment, inference or training.

```bash
python3 - <<'PY'
import hashlib
import json
import os
from pathlib import Path

root = Path(os.environ["V2_REVIEW_ROOT"])
snapshot = json.loads(Path("benchmark/releases/scene_v2_candidate/inventory.json").read_text())
manifest = (root / "copy_verification/SHA256SUMS").read_bytes()
expected = snapshot["pins"]["copy_verification/SHA256SUMS"]["sha256"]
assert hashlib.sha256(manifest).hexdigest() == expected, "Manifest changed"
hashes = {}
for line in manifest.decode().splitlines():
    digest, name = line.split(maxsplit=1)
    hashes[name.lstrip("*")] = digest
frame_id = os.environ.get("V2_FRAME_ID", "0000")
relative = f"dataset/frame_{frame_id}.json"
payload = (root / relative).read_bytes()
assert hashlib.sha256(payload).hexdigest() == hashes[relative], "Metadata changed"
metadata = json.loads(payload)
report_bytes = (root / "nominal_validation.json").read_bytes()
assert hashlib.sha256(report_bytes).hexdigest() == hashes["nominal_validation.json"]
report = json.loads(report_bytes)
result = next(row for row in report["frames"] if row["frame"] == frame_id)
print(json.dumps({"frame_id": frame_id, "cameras": metadata["cameras"],
                  "retained_nominal_result": result}, indent=2))
PY
```

Use the corresponding `rgb_rt_<id>.png` and `rgb_pt_<id>.png` for paired inspection. Frame numbers identify independent views; they are not a flight timeline. Full artifact names and counts are in the inventory.

## Model and interface boundary

The existing [observation adapter](../../src/perception/observation_adapter.py) supplies component segmentation and uncalibrated scores. It does not supply a qualified 6-DoF pose model. Its frozen weights remain attached to the [v1 package](../scene_v1_mvp/data_card.md), not this candidate.

The [cross-version evaluation](../../docs/d1_cross_version_eval.md) reports mean core-class IoU falling from 0.379 to 0.189 for three frozen v1 seeds on matched v2 views. It also documents a primary-mirror label difference. Reuse of the adapter code requires a separately qualified v2 model and matching contract/preprocessing; a dataset-path change alone is insufficient.

### V2 model handoff

[PR #187](http://jwst-ws:3970/jwst-inspect/jwst_inspect/pulls/187) contains v2 retraining and comparison work. It was
open and draft when checked for this update, at commit
`ab03acfc37ea18cbca18c77793bb16df92d42c99`. Model results in that PR
are development evidence, not newly validated by this preparation.

The model owner should recommend the initial checkpoint(s), model configuration,
preprocessing, dependency versions, class mapping, evaluation records and known
limitations. Reconcile its reused D-chuang-010 development split and actual
training/evaluation membership with the proposed v2 package selection, including
the 193 nominal failures. Do not assume that a copied v1 split is an untouched
final evaluation set.

Dataset review can proceed while this handoff is settled. A model-inclusive MVP
requires verified checkpoint/configuration hashes and a successful inference
example; it need not wait for every optional experiment listed in #187.

We preserve the existing G2-16/18 and G2-23 acceptance criteria. A pose feasibility pilot, if selected after Group 3 explains the unmet use case, stays separately owned and evaluated.

## Scope and traceability

This supports Group 2's standalone data/perception package and G2-04 handoff preparation, with groundwork for G2-28 reproduction packaging. It closes neither task. Keep the original RQ1-RQ7 work on reproducible data, schemas, auditability, renderer comparison, scene factors, robustness and diversity versus volume. This preparation introduces no pose-training commitment or new acceptance threshold.

Source evidence: [merged generation report](../../evidence/group1_v2_10k_20261006/README.md), [operating history](../../docs/group1_v2_10k_operations.md), and the hash-pinned reports in the inventory.
