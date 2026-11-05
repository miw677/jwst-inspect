# V1 development MVP consumer guide

We use “v1” here for our current scene-v1 development package. The dataset is the
**v0.1 production candidate**, not the later full-scale v1.0 release.
Crystal authorized the scoped development MVP in D-chuang-011. Its selected
nominal data, fixed split, schema, scoring profile and three baseline models are
delivered at `/data/shared/datasets/benchmark_scene_v1_mvp_20261003/` and
bound in the [release contract](../releases/scene_v1_mvp/release.json). See the [verified delivery receipt](../releases/scene_v1_mvp/delivery.md). Read the
[data card](../releases/scene_v1_mvp/data_card.md) for the scope and exclusions.
Later Group 1/Group 3 integration is not a prerequisite. Shared dataset delivery
and administrator-managed asset publication are separate.

## Contents

- [Start here](#start-here)
- [What consumers receive](#what-consumers-receive)
- [Access and a minimal example](#access-and-a-minimal-example)
- [Merged work and active work](#merged-work-and-active-work)
- [MVP delivery and later work](#mvp-delivery-and-later-work)

## Start here

The current published Benchmark source is **/data/groups/benchmark/source/**.
It contains the repository's `benchmark/` subtree directly:
`/data/groups/benchmark/source/src/`, `interface/`, `docs/` and `notebooks/`.
Do not append another `benchmark/`. The requested
`/data/groups/benchmark/jwst/benchmark/` path does not exist.

Read `/data/groups/benchmark/SOURCE_GENERATION.json` to identify the published
commit and resolve the source symlink when recording an experiment.
Develop and run from a personal checkout following the
[Git Temu workflow](governance/gittemu.md). The older shared
`jwst_inspect/` checkout is not the current source entrance.

This inventory was checked against canonical main `f6c4ef8d` on October 2, 2026
(Pacific). The publisher had materialized the same commit.

## What consumers receive

| Item | Consumer location and scope |
| --- | --- |
| Generator and walkthrough | [Canonical generation guide](../src/generation/README.md) and [Group 1 walkthrough](../notebooks/group1_generation_walkthrough.ipynb). Current main is the development implementation; see the production-source caveat below. |
| MVP images and labels | `/data/shared/datasets/benchmark_scene_v1_mvp_20261003/dataset/`. The new selected copy contains only frozen split members and finalized manifest artifacts. Check its parent `COPY_RECEIPT.json` before use. The original full B5 candidate remains under `/data/groups/benchmark/runs/b5_10k_8470_candidate/`. |
| Candidate identity and audit | [B5 evidence](../evidence/b5_10k_8470/README.md); full audit at `/data/groups/benchmark/records/b5_10k_8470_20260930/`. Read `release_identity.json`, `release_integrity.json`, `release_manifest.tsv` and `shared_dataset_hash_verify.txt`. |
| Run manifest | `/data/groups/benchmark/runs/b5_10k_8470_candidate/run_manifest.json`. Its original private execution paths are historical provenance; use the shared dataset location above. |
| Development split | `/data/groups/benchmark/records/b6_split_10k_1080p_8470/splits.json` and sibling `manifest.json`. Accepted under D-chuang-010 in [decisions.md](../decisions.md), for within-scene pose generalization only. |
| Baseline model and measured results | [B6 guide](b6_training_budget.md); `/data/groups/benchmark/records/b6_training_budget_9327/`. Each `seeds/seed_1/`, `seed_2/`, `seed_3/` contains `unet_best.pt` and `perception_metrics.json`. Use the corresponding model configuration and taxonomy; no single seed is newly endorsed here. |
| Baseline provenance correction | `/data/groups/benchmark/records/b6_training_budget_9327_erratum/` corrects the split decision reference without changing sealed historical files. |
| Data semantics | [Schema v2 guide](schema_v2.md), [schema](../interface/synthetic_schema_v2.json) and [class map](../interface/class_alias_map.json). “V1 package” does not mean schema v1. |
| Observation and temporal interface work | [G2-16 guide](g2-16_uncertainty_error_budget.md) and [G2-18 guide](g2_18_temporal_dataset.md). These describe interfaces and software; independent images are not timestamped flight episodes. |

The B5 retained audit reports complete paired captures at native production
resolution and checkpoint-backed integrity. The B6 guide reports the actual
three-seed model results and measured compute budget. Those results remain
development evidence; neither code merge nor complete artifacts grants release
acceptance or establishes learned inspection performance.

Use the sealed split unchanged: only listed frames belong to train, val or test.
It excludes the nominal-validator failures. Keep RT/PT counterparts in the same
partition. Tune and select checkpoints on validation, and use test only for the
declared reported evaluation. Do not reinterpret this frame split as a
family-held-out or confidential final evaluation set.

## Access and a minimal example

An ACL inspection found `jwst` traversal/read grants on the candidate and records
parents, the split, sampled dataset files and seed-1 checkpoint; a Group 3 account
checked during the audit belongs to `jwst`. Published source is readable and
traversable. This is permission evidence, not a Group 3 execution receipt or a
recursive audit of every artifact.

From a workstation login, the following reads metadata and verifies the sealed
split identity. It performs no training, scoring or image-quality assessment.

```bash
python3 - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path("/data/groups/benchmark")
dataset = Path("/data/shared/datasets/benchmark_scene_v1_mvp_20261003/dataset")
split_root = root / "records/b6_split_10k_1080p_8470"
manifest = json.loads((split_root / "manifest.json").read_text())
split_bytes = (split_root / "splits.json").read_bytes()
assert hashlib.sha256(split_bytes).hexdigest() == manifest["files"]["splits.json"]
splits = json.loads(split_bytes)
frame_id = next(k for k, role in sorted(splits.items()) if role == "train")
frame = json.loads((dataset / f"frame_{frame_id}.json").read_text())
for prefix, suffix in (("rgb_rt", "png"), ("rgb_pt", "png"),
                       ("semantic_segmentation", "png"),
                       ("segmentation_classes", "json"), ("depth", "npy")):
    path = dataset / f"{prefix}_{frame_id}.{suffix}"
    with path.open("rb") as stream:
        assert stream.read(1), path
    print(path)
print(f"Frame {frame_id}, split {splits[frame_id]}, metadata fields {sorted(frame)}")
PY
```

Select finalized `rgb_rt_####.png` or `rgb_pt_####.png` files, not the broad
`rgb_*.png` pattern, which also includes orphan renderer intermediates.
Semantic colors are display encodings; use the schema and class sidecars to
interpret IDs. The production manifest's `split_identity: null` remains visible;
the separate development split must not be silently substituted into that record.

## Merged work and active work

Canonical history confirms the following merged work:

| PRs | Contribution |
| --- | --- |
| #69, #74 | Persistent RGB capture and frame-range sharding/finalization |
| #84 | Sensor validation and rejection of failing V1 captures |
| #86 | Split and lineage registry implementation |
| #94, #114 | B6 development training evidence and exact development-split acceptance |
| #138 | B5 production-candidate evidence and shared audit/data locations |
| #85, #87, #91 | Handover/temporal loader, anomaly specification and historical notebook retention |

At this audit, the remaining Group 2 requests are WIP #142 (anomaly owner
reconciliation), #143 (mission handoff recorder) and #144 (native paired pilot).
They are subsequent integration work and do not make this nominal package a
temporal dataset, accepted anomaly benchmark or closed-loop inspection system.

## MVP delivery and later work

PR #149 carries the MVP scope decision, [frozen release contract](../releases/scene_v1_mvp/release.json),
[scoring profile](../releases/scene_v1_mvp/scoring.json),
[data card](../releases/scene_v1_mvp/data_card.md) and
[preparation/copy instructions](../releases/scene_v1_mvp/publication.md).

We use the existing accepted development split, preserving its exclusions and
original provenance. The full parent candidate's failed nominal report remains
unchanged. No new B3 family split or full B4 mission protocol is required for
this bounded development delivery. Those broader claims remain unfulfilled.

The shared dataset copy is versioned and hash-verified; its copy receipt reports
exact membership and integrity. Code publication follows normal PR merge.
Administrator-managed asset publication is separate and still needs portable
metadata and admissible reproduction inputs. Original frame/pair JSON contains
private execution locators; the copy preserves those bytes and supplies explicit
consumer mappings, rather than silently changing hash-bound historical records.

Group 1/Group 3 receiving sign-off, temporal episodes, anomaly coverage, native
paired inspection and operational integration are later work, not MVP blockers.
The historical production-source recovery remains a rerender reproducibility
issue, distinct from reassembling this verified dataset copy. The current guide
does not claim a simulator-replay bundle or completed asset publication.
