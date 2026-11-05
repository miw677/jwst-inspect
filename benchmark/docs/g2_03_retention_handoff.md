# G2-03 Retained Evidence

We retained the complete review evidence for [G2-03](http://jwst-ws:3970/gittemu/task/G2-03) under explicit owner authorization recorded in D-csiu-016. The copied packages were verified against their original manifests and made read-only with Benchmark group access. Evidence retention is complete; dataset acceptance and forge log-receipt intake remain separate.

## Contents

- [Retained Packages](#retained-packages)
- [Provenance](#provenance)
- [Verification](#verification)
- [Remaining Actions](#remaining-actions)

## Retained Packages

The new record is `/data/groups/benchmark/records/g2_03_review_001/`. The [retention receipt](g2_03_retention_receipt.json) records the destination paths, original package manifest hashes and verification result. Its `receipt_sha256` binds the outer `retention_receipt.json` stored in the record.

- **Audit package:** `csiu_g2_03_portable_001/` contains the original fixtures, historical and revised audits, source snapshots and original execution evidence.
- **Proof supplement:** `csiu_g2_03_chrome_export_001/` contains the completed inline-output validation and suitability proof triplets, Chrome receipts, page previews and accounting. Current snapshots are `g2_03_portable_002/` and `image_suitability_agreement_004/` beneath that package.
- **Pilot inputs:** Existing sealed inputs remain at `/data/groups/benchmark/records/b1_pilots/`.

## Provenance

Every package retains its original `retention_manifest.json` and payload bytes. Nested proof manifests and READMEs retain their historical pending labels because completed snapshots are not rewritten. The outer retention receipt supersedes those labels for retention status and maps each unchanged package to its retained location. It does not claim administrator approval, dataset acceptance or a forge log receipt.

The owner explicitly authorized this new records folder after the prepared handoff. Existing records were not modified. The original team run copies remain unchanged.

## Verification

All payload file sizes and SHA-256 hashes matched before and after copying. The copied validation proof was read by the personal clone's `benchmark/src/validation/g2_03_release_gate.py` with every G2-03 environment variable removed. Fixture and corruption verdicts passed; both pilot verdicts remained failed, and release remained refused. The receipt preserves the command outcome.

Recheck the package manifests in the retained location and the outer receipt digest before consuming the record. Run validation code from a personal clone, reading the retained proof as input; do not execute source from the record itself.

## Remaining Actions

- **Receipt:** Repair the installed log-receipt helper and ingest the closed indexed work log against the final request head.
- **Review:** Confirm the remaining reviewer and receiver acceptance requirements before removing WIP.
