# MVP delivery and publication

The PR contains the frozen scope decision, release contract, data card, scorer
profile, verification/assembly code and consumer navigation. The MVP is the
selected nominal development dataset and existing B6 models. Later Group 1/
Group 3 integration is not a prerequisite.

## Prepare and copy

From a personal checkout of the PR, prepare a fresh attempt directory:

```bash
python3 benchmark/src/release/prepare_mvp_release.py \
  --spec benchmark/releases/scene_v1_mvp/release.json \
  --output /data/groups/benchmark/runs/scene_v1_mvp_inventory_20261003_r1
python3 benchmark/src/release/copy_mvp_dataset.py \
  --inventory /data/groups/benchmark/runs/scene_v1_mvp_inventory_20261003_r1 \
  --destination /data/shared/datasets/benchmark_scene_v1_mvp_20261003
```

Python 3.12 standard library is sufficient. The first command checks all pinned
records, frozen contracts, selected-frame nominal verdicts, split membership,
model settings, manifest completeness and source file sizes. Its optional
`--verify-data` also rehashes the source data. The second command copies only the
selected manifest rows, rehashes every destination artifact against the original
manifest, copies the frozen split/contracts/checkpoints, writes an inventory
receipt and atomically exposes the final directory. Neither command overwrites
an existing output. An interrupted hidden staging directory is not a release.
Both reject changed identities; a new input requires a reviewed new version.

The payload directory is created under Crystal's explicit instruction to copy
the B5 MVP into shared dataset storage. Existing datasets and B5 source records
are not changed. This copy does not itself create an asset-publication receipt.

## Asset publication remains separate

To publish an asset version later, the administrator-controlled workflow needs
a canonical merged reproduction commit and admissible shared input identities.
The original dataset JSON records contain private execution paths. They remain
unchanged in this copy with explicit relocation mappings; mappings alone do not
make those files pass the asset publisher's no-private-path rule.

The production source named by B5 is not currently available from the advertised
fork branch. Reassembling a hash-verified copy of retained artifacts is distinct
from rerendering that historical run. Do not claim the latter until the source
and pinned inputs are recovered.

Before requesting an asset version, resolve those publication-specific issues
and run `jwst-asset-publish scan` on the actual proposed asset tree. An accepted
request and administrator approval establish its version path and publication
manifest. Do not create a receipt or claim B7 asset publication in advance.
The dataset copy is usable for the explicitly accepted development scope while
that separate publication work is tracked.
