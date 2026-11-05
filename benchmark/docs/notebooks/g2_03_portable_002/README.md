# Portable Sensor Validation Proof

We retain a complete executed notebook, HTML and PDF proof snapshot for [G2-03](http://jwst-ws:3970/gittemu/task/G2-03). Historical snapshots remain unchanged.

## Contents

- [Evidence](#evidence)
- [Export](#export)
- [Readiness](#readiness)

## Evidence

- **Notebook:** [g2_03_sensor_validation.ipynb](g2_03_sensor_validation.ipynb).
- **HTML:** [g2_03_sensor_validation.html](g2_03_sensor_validation.html), exported directly from the executed notebook.
- **PDF:** [g2_03_sensor_validation.pdf](g2_03_sensor_validation.pdf).
- **Provenance:** [manifest.json](manifest.json), [scheduler accounting](scheduler_accounting.csv) and [export verification](export_verification.json).

The [summary](summary.json) carries relative report paths. The copied proof was verified in a clean environment. The [review checks](review_checks.json), [frame disposition](frame_disposition.csv) and [ladder](ladder.json) retain the prior full-audit evidence; their original scheduler accounting is preserved separately.

## Export

We executed the unchanged source with the inline Matplotlib backend, reusing identity-matched full-pilot audits and suitability measurements. The notebook outputs retain every figure. The [export receipt](g2_03_sensor_validation.export.json) separates notebook execution, original pilot audits and PDF export job identities.

Chrome printed the executed notebook HTML using standard landscape settings under the owner-approved exception recorded in D-csiu-015. The standard nbconvert template is unchanged. The unused external MathJax loader is disabled because these notebooks contain no LaTeX. Export settings, input hashes, image counts and PDF hashes are retained.

## Readiness

The proof triplet is complete. Failed V1 captures remain rejected. Custodian sealing and log-receipt intake remain separate readiness requirements; the [handoff](../../g2_03_retention_handoff.md) identifies the prepared packages.
