# Scene-v1 development MVP data card

This package is the nominal scene-v1 MVP authorized by Crystal in D-chuang-011.
It is a development delivery, not the later full-scale v1.0 dataset or an
operational inspection system. The exact candidate, contracts, model hashes,
selection and scoring profile are frozen in `release.json` and `scoring.json`.

## Data and intended use

The parent is B5 job 8470: paired RT/PT independent camera views at 1920x1080
from scene `jwst_inspect_scene_v1_1`. Each selected frame has RGB for both
renderers, depth, semantic mask and class map, boxes, frame metadata and pairing
metadata. The schema is synthetic schema v2; semantic labels are contract v1.
Source-scene and rendered-overlay hashes are different identities and must not
be substituted for one another.

We select exactly the sealed D-chuang-010 development split: 7,038 training,
1,455 validation and 1,480 test frames, totaling 9,973. The 27 failed nominal
frames are excluded, along with orphan renderer intermediates. The parent run,
its null split identity, failed whole-dataset reports and original hashes remain
unchanged. Selection is a new, explicit package membership record.

Every selected frame passes the per-frame checks in both retained nominal
reports. Both full reports remain failures: they also record the excluded frames
and extra renderer files. This is a scoped development disposition, not a new
visual-quality assessment or a waiver of full release-quality acceptance.

## Read and evaluate

The shared copy is `/data/shared/datasets/benchmark_scene_v1_mvp_20261003/`.
Read `COPY_RECEIPT.json` to confirm that the copy completed, `release.json`
for frozen input identities, `artifacts.tsv` for frame/artifact hashes, and
`frozen/split/splits.json` for membership. Finalized files are under `dataset/`.
The copy has no new training split or threshold search.

Use the split unchanged. Paired renderers stay together; only validation is used
for tuning and checkpoint selection. Test remains the declared reported
evaluation, not a development optimization source. This test set is not a
confidential family-held-out set. Never read RGB with a broad wildcard.

The three retained UNet checkpoints are under
`frozen/seed_<seed>_checkpoint/unet_best.pt`, for seeds 1, 2 and 3.
No best test seed is selected. Follow the frozen B6 implementation with
`TAXONOMY=group2`, RT images, native 1920x1080 input, and the explicit frozen
semantic-contract/class-map paths. Training used bf16 and channels-last;
evaluation uses the scorer's fp32 path. The core classes remain sunshield,
mirror and bus, including the poorly performing mirror class. Full metric
definitions and bootstrap settings are in the scoring profile.

Existing reported model results and checkpoint re-score evidence remain in
`/data/groups/benchmark/records/b6_training_budget_9327/`, with the sibling
erratum correcting the historical split-decision label. The package pins the
original records by SHA256; it does not claim a new inference or training run.

## Provenance and limits

Original frame/pair records contain historical private execution locators.
Do not follow them as current consumer inputs. `path_mappings.json` identifies
the actual copied files and contract locations while retaining the original
hash-bound metadata bytes. Historical run identity stays in the retained B5
record. This dataset copy is not a simulator-replay bundle.

Do not infer temporal ordering, flight dynamics, anomaly detection, calibrated
confidence, Roman transfer, family-independent evaluation or closed-loop
inspection capability from these images or models. Group 1/Group 3 temporal,
anomaly and native integration are later work, not prerequisites for this MVP.

The copy is created as a new directory and made read-only after full destination
hash verification. `/data/shared/datasets/` storage is distinct from the
administrator-managed `/data/shared/assets/` publication workflow.
