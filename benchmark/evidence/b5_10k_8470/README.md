# B5 — 10K v0.1 Production Candidate Evidence

## Scope

This record summarizes the completed B5 10K production campaign and the
evidence supporting review of the resulting dataset as the v0.1 production
candidate.

It covers production execution, finalized artifact completeness, checkpoint
integrity, recovery behavior, provenance, and downstream readability.

It does not claim completion of B6 learning/training, B7 promotion, or
unresolved B3/B4 acceptance decisions.

## Production identity

- Slurm production/resume job: `8470`
- Previous interrupted production job: `8436`
- Run ID: `run_1f99d76_prod10k_1080p_w4_20260929T161010Z`
- Experiment ID: `scene_check_3297183736a1`
- Source commit: `1f99d7606ab69bb71cd6b104fe5f661f5f04c003`
- Resolution: `1920 x 1080`

Implementation provenance note:

Job 8470 was executed from source commit
`1f99d7606ab69bb71cd6b104fe5f661f5f04c003`. That implementation is retained
on the separate `yliu/chunk-local-recovery` branch. This evidence-only PR is
based on `canonical/main` and does not include the recovery implementation
commits themselves.

- Requested frames: `10,000`
- Execution shape: 12 GPU slices / 4 workers
- Chunk size: 128 frames
- Seed: `50`

Production bundle:

`/data/scratch/yliu/benchmark/scene_check/local_recovery_prod_10k_1920x1080_20260929T160818Z`

Dataset:

`/data/scratch/yliu/benchmark/scene_check/local_recovery_prod_10k_1920x1080_20260929T160818Z/outputs/experiments/scene_check_3297183736a1/runs/run_1f99d76_prod10k_1080p_w4_20260929T161010Z/dataset`

## Finalized dataset completeness

All required finalized artifact classes contain 10,000 frame-indexed outputs:

| Artifact | Count |
| --- | ---: |
| `rgb_rt_####.png` | 10,000 |
| `rgb_pt_####.png` | 10,000 |
| `bbox_####.json` | 10,000 |
| `semantic_segmentation_####.png` | 10,000 |
| `segmentation_classes_####.json` | 10,000 |
| `depth_####.npy` | 10,000 |
| `frame_####.json` | 10,000 |
| `counterfactual_pair_####.json` | 10,000 |
| `checkpoint_####.json` | 10,000 |

RT/PT frame-index validation:

- RT valid IDs `0000-9999`: 10,000
- PT valid IDs `0000-9999`: 10,000
- Missing RT IDs: 0
- Missing PT IDs: 0
- Out-of-range finalized RT/PT IDs: 0

## Artifact integrity

The production `factory.checkpoints.complete_frame()` implementation was used
to revalidate all 10,000 frames.

For every frame it requires:

- checkpoint version and frame ID to match
- the exact eight required finalized artifacts
- non-empty artifacts
- recomputed SHA256 for every artifact to match its checkpoint record

Final result:

- Expected frames: 10,000
- Verified complete frames: 10,000
- Failed frames: 0
- Artifacts per frame: 8
- Verified finalized artifacts: 80,000

Deterministic finalized-content manifest SHA256:

`69e6de4e91338257483e8f82643140a50738b44bc8cfbf1c50d62dc42e450bad`

Candidate identity SHA256:

`64df5a07100896ce2c3686ac24fc9866f4b0192b92bbd93c287f69bfb8a5828e`

The full 80,000-row release manifest remains with the retained production
evidence rather than being committed to Git.

### Shared candidate dataset

A team-readable copy of the completed B5 candidate is available at:

`/data/groups/benchmark/runs/b5_10k_8470_candidate/dataset`

Its copied `run_manifest.json` is available at:

`/data/groups/benchmark/runs/b5_10k_8470_candidate/run_manifest.json`

The shared copy contains 100,010 files with the same 87 GiB apparent size as
the production dataset. All 80,000 finalized artifacts were revalidated
against the retained release manifest after the copy:

- artifacts verified: 80,000 / 80,000
- failed artifacts: 0

The copied `run_manifest.json` is preserved as production provenance and
therefore continues to record the original production scratch paths.

### Retained full audit

The complete audit used for independent review is available at:

`/data/groups/benchmark/records/b5_10k_8470_20260930/`

It includes the full `release_manifest.tsv`, its SHA256, the final
`release_integrity.json`, configuration-hash validation, dataset inventory,
Slurm accounting, recovery evidence, shared-dataset hash verification, and
preemption reconciliation.

## Configuration and scene provenance

The run manifest records canonical production config SHA256:

`44c3ce6e0f906a25c029c8d73678d998610d88bac4100e2091c8a3423ecf7933`

Independent recomputation using the production canonicalization:

`json.dumps(config, sort_keys=True, separators=(",", ":"))`

produced the same SHA256.

The raw YAML file SHA256 differs because raw-file hashing and canonical
parsed-configuration hashing are different hash domains; this is expected.

Recorded scene SHA256:

`8d078b2407efe209ff107ad5f6fb572e432dc12b1955936ad9d7cde72e20bc18`

## Production recovery evidence

The completed campaign recorded:

- Renderer WEDGE events: 31
- Transient infrastructure retry events: 1
- Final generic lane failures: 0
- Slurm accounting `PREEMPTED` attempts during job 8470: 11
- Explicit `DUE TO PREEMPTION` messages in the combined execution log: 10

The difference is one zero-duration Slurm accounting attempt at
`2026-09-29T16:24:36` (`Start == End`, `Elapsed=00:00:00`) for which no
corresponding explicit preemption message is present in the combined execution
log. Slurm accounting is used as the authoritative attempt count.

Checkpointed progress survived renderer restarts, the preceding storage
interruption, and repeated Slurm requeue/preemption.

The final integrity audit found no missing or invalid finalized frames.

## Intermediate renderer outputs

Nine additional files match `rgb_*_LdrColor.png`.

They are not part of the finalized frame naming scheme. Their timestamps align
with Slurm preemption boundaries and are consistent with orphaned intermediate
renderer captures left by interrupted renderer processes.

They are excluded from the finalized release manifest and integrity count.

Downstream consumers should select:

- `rgb_rt_####.png`
- `rgb_pt_####.png`

rather than the broad `rgb_*.png` glob.

Their final disposition before promotion remains a review decision.

## Downstream readability

Post-production permission audit found:

- Broad `rgb_*.png` count: 20,009
- RGB files lacking world-read permission: 0
- `run_manifest.json`: readable
- Dataset and parent paths: traversable

No rerender is required for downstream access.

## B3 split / lineage status

The production `run_manifest.json` records:

`"split_identity": null`

Therefore this evidence establishes the exact production, configuration,
scene, and finalized-content identity of the 10K candidate, but does not claim
that this run is bound to an accepted B3 production split registry/catalogue.

The original production manifest should not be retroactively edited to hide
this provenance fact. Any B3 binding or acceptance decision should instead be
recorded explicitly against this exact candidate.

## Scope boundary

### Established by this B5 evidence

- 10K production execution
- 10K finalized RT/PT completeness
- complete required annotation outputs
- 80,000-artifact checkpoint/SHA integrity
- production configuration identity
- scene identity
- production-scale renderer/local recovery
- resume/requeue survival
- downstream readability

### Still requiring follow-up or acceptance

- B3 production catalogue / split binding
- applicable B3 split/leakage-policy acceptance
- applicable B4 scoring/taxonomy acceptance
- B5 owner acceptance of this exact candidate
- B7 promotion/publication
- disposition of the nine orphan `_LdrColor.png` files

### Explicitly out of scope

B6 remains downstream work and is not claimed by this PR:

- learning/training execution
- model checkpoint results
- training-cycle compute/cost measurements
- learning acceptance

B6 should consume appropriately qualified, split-safe data.
