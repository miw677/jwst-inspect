# Historical renderer and lighting comparisons

E06 supporting record. These are previously recorded September 17 results,
extracted from the retired G2-04.2 checklist; no new run or audit is claimed.
This summary preserves evidence needed by the recovery ledger without restoring
the out-of-scope work plan. Arturo must reconcile the original run artifacts
before these results are used for current milestone acceptance.

| Runs | Recorded result | Boundary |
|---|---|---|
| 5111 / 5112 | Two 20-frame baseline-scene runs at 1024×1024; depth/masks byte-identical. Metadata agreed after stated normalization. RGB differed; minimum PSNR 33.96 dB RT, 33.54 dB PT. Tiered gate 132/160. | Used `3D_world_baseline/satellite_and_telescope.usdz`, not Group 1's scene. Not exact-byte full-output acceptance. |
| 5128 / 5129 | Two 20-frame Group 1 runs at 1080×1080, seed 50; ingestion and nominal validation passed. Tiered gate 120/160. Decoded semantic classes matched every pixel in all frames; palette/sidecar bytes differed. | RGB differed by bytes despite passing its tolerance tier. |
| 5134 / 5135 | First two-frame palette check scored 12/16; final configurations lacked `canonical_colors`. | Failed configuration attempt, retained as diagnostic history. |
| 5136 / 5137 | Corrected two-frame pair passed nominal validation and 16/16 tiered comparisons; masks/sidecars exact in both frames. Minimum RGB PSNR 51.64 dB RT, 61.85 dB PT. | Small smoke only; RGB was not byte-identical. |
| 5143 / 5144 | Two-frame lighting probes scaled Sun intensity to 25% / 6.25%; nominal checks passed and depth/masks matched the baseline. Highlights decreased but shadow detail worsened. | Diagnostic scene overlays, not accepted physical variation ranges. |
| 5151 / 5157 | Repeated two-frame runs with 25% Sun and diagnostic fill at 5% of source Sun passed nominal validation and 16/16 tiered checks. Exact depth/masks/sidecars; RGB passed tolerance. | Improved the inspected shadow-side view; no physical inspector-fixture or release-quality claim. |

Raw run records remain in shared workstation storage. This carried-forward
summary is not a substitute for their manifests and validation receipts. It does
not establish the two independent 1,000-frame exact-byte gate, full schema/sensor
acceptance, or a dataset release. No link to a deleted branch or interim commit
is required to read this record.
