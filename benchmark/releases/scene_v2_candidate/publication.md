# V2 preparation, delivery and publication

We follow the v1 package's separation between a documented development
delivery and administrator-managed asset publication. This draft records
what is available and what must be decided before assembling v2.

## Comparison with the v1 package

| V1 file or deliverable | V2 counterpart | Review status |
| --- | --- | --- |
| `data_card.md` | [data_card.md](data_card.md) | Draft candidate scope and limitations |
| `delivery.md` | [delivery.md](delivery.md) | Existing shared candidate and verified inspection |
| `publication.md` | This document | Assembly/publication steps, not a completed release |
| `release.json` | [inventory.json](inventory.json) for inspection only | Final release contract pending accepted selection, split and model pins |
| `scoring.json` | No frozen v2 scoring profile yet | Pending model/protocol decision |
| Consumer guide | [README.md](README.md) | Tested metadata example; inference example pending compatible weights |
| Frozen split/contracts/checkpoints and copy manifest | Existing candidate manifests plus [next_steps.md](next_steps.md) | Selected, self-contained MVP assembly pending |

The inventory has its own preparation schema. It is not a replacement
input for the existing release assembler.

## Prepare and assemble

1. Agree on the intended development scope and disposition of nominal
   failures, then bind an accepted selection and split.
2. Qualify the v2 labels, model, preprocessing and scoring configuration.
   Preserve paired membership and previously inspected-data limitations.
3. Create the actual `release.json` and `scoring.json`, with verified
   retained evidence, contract hashes and model/split pins.
4. Review the existing
   [preparation](../../src/release/prepare_mvp_release.py) and
   [copy](../../src/release/copy_mvp_dataset.py) tools against the v2
   contract before reuse. They have not been qualified against this
   preparation inventory. Do not run them with `inventory.json`
   as a release specification.
5. Assemble into a new approved destination, verify the full payload and
   metadata, and execute the consumer walkthrough. Record the resulting
   copy receipt and actual destination in the delivery document.

The accepted MVP assembly remains pending those decisions. The separately
authorized full-candidate storage copy is described below; historical evidence
and validation results stay intact.

## Asset publication remains separate

A future asset request requires the established publication process,
canonical source/reproduction identity and admissible inputs. The
historical run metadata contains original private execution locators;
shared-path mappings alone do not resolve the asset publisher's
no-private-path requirement.

Complete the required retained-record and receipt work, inspect the
actual proposed publication tree, and obtain the normal administrator
approval. Until then, no asset version or publication receipt is claimed.

## What reviewers can decide now

Review the candidate identity, data card, observed integrity, documented
model incompatibility and proposed remaining work. Accepting this
preparation approach does not choose a split or approve a training run.
Reviewers can discuss these items without waiting for PRs #143/#144 or
committing to pose-model development.

## Authorized full-candidate shared delivery (October 14)

Crystal requested shared dataset storage following the v1 delivery pattern.
This authorizes relocation by verified copy of the complete candidate; it does
not select a split, exclude failures or accept full dataset v0.2.

Completed candidate destination:
`/data/shared/datasets/benchmark_scene_v2_10k_candidate_20261014/`.
The administrator completed the candidate and evidence copy in Slurm job
15480. See [delivery.md](delivery.md) and
[shared_delivery.json](shared_delivery.json) for the delivered paths and
receipt identities. Both destinations now exist; do not rerun the copy
against them. The instructions below document the completed procedure.
Agents must not use sudo or alter shared access policy.

Preflight from the personal checkout:

```bash
python3 benchmark/src/release/copy_v2_candidate.py \
  --spec benchmark/releases/scene_v2_candidate/shared_copy.json
```

The preflight checked the pinned original manifest and reports, source file
existence, count and sizes: 120,004 manifest-listed files, 94,754,658,788 bytes.
It did not rehash the full source payload. The copy mode adds `--copy`, requires
write access to the shared parent and must be scheduled as a pure file-copy/hash
job. It copies to a hidden staging directory with `copy_file_range`, which on
the workstation's ZFS pool shares the source's blocks instead of writing a
second 94.75 GB onto a volume above 90 percent full, falling back to a byte
copy where the filesystem refuses; it verifies every copied artifact against
the original SHA256 manifest either way and records how many files took each
path. It includes the original reports/receipt, data card, consumer profile
and relocation mapping, creates a new copy receipt, removes write mode bits
and exposes the destination only after verification. Existing
destinations are refused. Failed staging is retained for investigation.

The source candidate and original reports remain unchanged. The resulting
folder is a development candidate delivery, without accepted split or bundled
model; it is separate from administrator-managed asset publication. The
existing release/model assembly checklist still applies to a later accepted MVP.

### Supporting evidence in the same copy command

The command above now delivers both the candidate and its supporting evidence.
The evidence source is
`/data/groups/benchmark/runs/group1_v2_10k_11173_evidence/`; its new destination
is `/data/shared/datasets/benchmark_scene_v2_10k_evidence_20261014/`.
The pinned original COPY_MANIFEST.json covers 417 supporting files totaling
136,859,191 bytes. The original manifest and checksum sidecar are also copied
unchanged. Preflight checks their identity, exact file membership and sizes.
Copy mode SHA256-verifies every copied supporting file and both manifest files.

Both destinations must be absent. Both trees are staged and verified before
either is exposed, with read-only modes and new copy receipts. Atomic
no-replace renames prevent overwriting even if a destination appears during
the copy. Exposure of two separate directories cannot be atomic together:
evidence is exposed first; if dataset exposure fails, the script reports the
completed evidence destination and retained dataset staging path. Do not
delete an existing destination or blindly rerun to bypass a refusal.

The candidate receipt links both source-to-destination mappings. Historical
reports/manifests remain unchanged, including their original execution paths
and historical status fields. New shared-copy receipts do not establish
formal records intake, quality acceptance or independent consumer acceptance.
No access to the author's home folder is needed: run from your own checkout of PR 201.
