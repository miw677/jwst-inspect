# Retained Damage Pairing

## Contents

- [Scope](#scope)
- [Metadata Audit](#metadata-audit)
- [Execution](#execution)
- [Retained Findings](#retained-findings)

## Scope

This broader [G2-19](http://jwst-ws:3970/gittemu/task/G2-19) preparation follows the scoped G2-18 temporal handoff. It preserves the complete delivered damaged-view census and identifies recorded-metadata-compatible healthy counterparts. It does not measure pixel differences, contrast, surface visibility or physical observable times.

## Metadata Audit

`src/experiments/damage_pairing.py` resolves episodes and image identities through the sealed delivery inventory. Counterpart conditions derive from recorded factor assignments: disable damage while preserving every other factor, then require the same role and decision. Compare recorded source, scene, renderer settings, camera transforms, optics and acquisition/arrival epochs exactly. Keep absent, ambiguous or differing counterparts in the output.

The existing seal does not contain every restricted healthy capture sidecar. The explicit `retain_metadata` preparation option copies missing declared JSON sidecars into a new working inventory with source paths, checksums and byte counts. These newly retained bytes do not enlarge the historical seal or establish historical integrity on their own. Runtime audit opens only the sealed resolver and copied supplement; it never falls back to private producer paths.

Outputs include frozen `preparation/inputs.json`, its manifest, copied supplemental metadata, `audit/pairs.json`, `audit/pairs.csv` and `audit/receipt.json`. Every damaged view remains represented. Compatibility remains limited to recorded metadata; effective live-image calibration, per-acquisition target mounting, complete effective renderer settings and depth/instance surface correspondence remain separate checks.

The `retained_inputs_unchanged` check covers accessed input members and copied sidecars; this focused audit does not rehash every unrelated member of the existing seals.

## Execution

Build `notebooks/g2_damage_pairing.py` with `jwst-nb` and execute its notebook under a CPU allocation from the personal checkout, using the adjacent pinned requirements. This stage reads metadata, streamed hashes and PNG dimension headers without decoding images or performing array work.

Supply `G2_DAMAGE_PAIR_REPO`, `G2_DAMAGE_PAIR_REQUEST`, `G2_DAMAGE_PAIR_MANIFEST_SHA256`, `G2_DAMAGE_PAIR_ORIGINAL`, `G2_DAMAGE_PAIR_SUPPLEMENT` and a new `G2_DAMAGE_PAIR_OUTPUT`. `G2_DAMAGE_PAIR_RETAIN_METADATA` defaults to `0`; setting it to `1` explicitly enables the supplemental JSON copy. Keep `RUN_MODE=full`. Preserve the executed notebook and HTML together with the audit. Numerical visibility work requires a separate protocol and freshly measured GPU sizing.

## Retained Findings

The [executed notebook](/data/groups/benchmark/runs/g2_damage_pairing_l957_eaz/evidence.ipynb), [HTML](/data/groups/benchmark/runs/g2_damage_pairing_l957_eaz/evidence.html), [pairing receipt](/data/groups/benchmark/runs/g2_damage_pairing_l957_eaz/result/audit/receipt.json) and [complete pair census](/data/groups/benchmark/runs/g2_damage_pairing_l957_eaz/result/audit/pairs.csv) retain the first complete metadata audit. Read counts from the receipt. Matching recorded camera geometry alone does not qualify every candidate: the combined condition's healthy-control role uses a different declared simulation clock origin from its radiation-only counterpart. Preserve that mismatch until a source-bound relative-time comparison establishes whether it is compatible.

The remaining unmatched damaged views lack delivered counterparts in the selected pilot collection. Supplemental JSON sidecars are newly snapshotted inputs, with their own hashes and original paths; they neither enlarge the existing seals nor supply missing per-acquisition calibration. Resolve clock semantics and effective capture settings before numerical image admission. Preserve all original unknown visibility labels.
