# V2 candidate review delivery

The complete candidate is available at
`/data/shared/datasets/benchmark_scene_v2_10k_candidate_20261014/`,
with supporting evidence at
`/data/shared/datasets/benchmark_scene_v2_10k_evidence_20261014/`.
Read [data_card.md](data_card.md) for scope and [README.md](README.md)
for the metadata-loading example. Dataset files are under `dataset/`.

This is the completed copy of the full development candidate. A selected
model-inclusive MVP remains pending. Original working sources stay intact.

## Receipt and integrity

[inventory.json](inventory.json) pins the candidate copy receipt, SHA256
manifest, four run reports and supporting-evidence manifest. It records
the check time and distinguishes producer verification from our inspection.

- Producer copy verification: 120,004 files including four run reports;
  94,754,658,788 bytes matched their original sources.
- Independent preparation check: 124 sampled dataset/report files read
  and hash-checked.
- Supporting evidence: all 417 files read and hash-checked under
  `/data/groups/benchmark/runs/group1_v2_10k_11173_evidence/`.
- The documented metadata-loading example executed successfully.

These earlier preparation checks establish the recorded copy/read integrity.
The later shared delivery performed full destination verification, as recorded
below; no new image-quality evaluation, inference or regeneration is claimed.

## Shared delivery (October 14)

The complete candidate is delivered read-only at
`/data/shared/datasets/benchmark_scene_v2_10k_candidate_20261014/` and its
supporting evidence at
`/data/shared/datasets/benchmark_scene_v2_10k_evidence_20261014/`. Use these
paths in place of the `runs/` review roots; the README's loading example runs
against the shared copy with `V2_REVIEW_ROOT` set to it.

- **Copy job:** Slurm job 15480 on the `cpu` partition, run by the
  administrator under `sudo` because the parent is root-owned, from packaging
  source `6c0125a9`; exit 0 in 2 min 33 s.
- **Integrity:** all 120,004 dataset and report files and all 419 evidence
  files (the 417 listed, the manifest and its checksum sidecar) were
  SHA256-verified after copying; the 10 entries of `metadata_hashes.json`
  verify; no symlinks, no write mode bits and no unreadable file in either
  tree; both trees are readable by every account (`other::r-x`).
- **Copy method:** every file went through `copy_file_range`, which on the
  ZFS pool shares the source's blocks: the pool's cloned-block count rose from
  10.72 GB to 50.29 GB while its free space fell 0.57 GB, against a 94.75 GB
  payload on a volume at 93 percent.
- **Other groups:** both destinations were absent before the copy and the tool
  refuses an existing one; `benchmark_scene_v1_mvp_20261003` and the other
  folders under `/data/shared/datasets` are unchanged.
- **Receipts:** candidate `COPY_RECEIPT.json` sha256 `ff462352`,
  `metadata_hashes.json` `626a7c35`, evidence `COPY_RECEIPT.json` `d752f3cf`.

This is a development candidate delivery, as in v1: no split, model or
quality acceptance is bundled, and it is not an administrator-issued asset
publication.

## Remaining scope

The candidate retains all 10,000 frames, including 193 nominal failures.
There is no selected v2 release split, frozen scoring profile or qualified
v2 checkpoint bound into this package. V2-trained candidates are reported in [PR #187](http://jwst-ws:3970/jwst-inspect/jwst_inspect/pulls/187); model selection and handoff are pending. Existing v1 checkpoints remain
attached to their original package and must not be relabelled as v2 models.

Formal evidence intake and release assembly remain open. The preparation
branch is a review draft; it does not create an accepted dataset release
or an administrator-issued asset publication. See
[publication.md](publication.md) and [next_steps.md](next_steps.md).

## Receipt identities and follow-up check

[shared_delivery.json](shared_delivery.json) records full SHA256 identities for
the delivered receipts, metadata index, consumer profile, delivery spec and
evidence manifest. A follow-up under chuang verified all 10 metadata-index
entries, the four run reports and frame_0000.json against the original artifact
manifest. This follow-up did not repeat the full payload rehash. Historical
receipts and the original preparation inventory remain unchanged.
