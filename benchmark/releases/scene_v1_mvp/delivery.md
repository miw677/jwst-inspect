# Shared MVP delivery

The scoped scene-v1 development MVP is available at
`/data/shared/datasets/benchmark_scene_v1_mvp_20261003/`.
Start with `data_card.md`; finalized data is under `dataset/`.
The delivery is a read-only shared dataset copy, not an administrator-issued
asset publication.

Slurm job 9826 completed with exit 0:0 using packaging source
`23af535eee0739e31723ab9058366ce6fb795897`. It copied and SHA256-verified all
79,784 selected artifacts for 9,973 frames (7,038 train, 1,455 validation,
1,480 test). The copied artifact payload is 92,591,849,326 bytes.
The 27 nominal failures and orphan renderer intermediates are excluded; the
original B5 candidate and historical reports remain unchanged.

## Receipt and integrity

| Record in the delivery root | SHA256 |
| --- | --- |
| `COPY_RECEIPT.json` | `5ad7f1a75dd1f6aa5514ad115efd151e6d831322a66140ebb6265d92c1c997f9` |
| `artifacts.tsv` | `178b890c1eaa823fbef15a591538e61c7b048f8a9543a9592a42310da6dadabf` |
| `release.json` | `3ea029aaf16e693df88712cf9df689a165a870af49c57c29336f3f3f9e50e8f9` |
| `metadata_hashes.json` | `e968cfb60a255f36724c8e5470540351d68eca61c34fd4d9f87b66b9ff5225de` |

The metadata hash index verifies the copied contracts, split, three checkpoint
files and consumer documents. Original artifact hashes come from
`/data/groups/benchmark/records/b5_10k_8470_20260930/release_manifest.tsv`.
Original split/model evidence and their exact hashes are named in
`release.json`. The frozen records are not rewritten.

Post-copy checks verified all metadata hashes and recursively confirmed readable
files, traversable directories, no symlinks and no write mode bits. The documented
consumer example read a selected training frame from the new shared location.
The tooling refused a changed split hash, an existing inventory output and an
existing dataset destination. This was not a new model or image-quality run.

The inventory receipt distinguishes its size-only source check from the full
destination hash verification in `COPY_RECEIPT.json`. Job logs remain at
`/data/groups/benchmark/runs/scene_v1_mvp_inventory_20261003_r1/copy.log`;
the delivery includes its own copy receipt and checksummed metadata.

## Remaining scope

Normal PR merge publishes the source/documentation changes. Later Group 1/
Group 3 integration is outside this delivery. The broader B3/B4 scientific
claims and administrator-managed asset publication remain separate, unclaimed
outcomes; see [publication.md](publication.md).
