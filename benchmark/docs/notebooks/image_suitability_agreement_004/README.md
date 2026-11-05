# Image Suitability Agreement Proof

We retain a complete executed notebook, HTML and PDF proof snapshot for [G2-03](http://jwst-ws:3970/gittemu/task/G2-03). Historical snapshots remain unchanged.

## Contents

- [Evidence](#evidence)
- [Export](#export)
- [Readiness](#readiness)

## Evidence

- **Notebook:** [image_suitability_agreement.ipynb](image_suitability_agreement.ipynb).
- **HTML:** [image_suitability_agreement.html](image_suitability_agreement.html), exported directly from the executed notebook.
- **PDF:** [image_suitability_agreement.pdf](image_suitability_agreement.pdf).
- **Provenance:** [manifest.json](manifest.json), [scheduler accounting](scheduler_accounting.csv) and [export verification](export_verification.json).

## Export

We executed the unchanged source with the inline Matplotlib backend, reusing identity-matched full-pilot audits and suitability measurements. The notebook outputs retain every figure. The [export receipt](image_suitability_agreement.export.json) separates notebook execution, original pilot audits and PDF export job identities.

Chrome printed the executed notebook HTML using standard landscape settings under the owner-approved exception recorded in D-csiu-015. The standard nbconvert template is unchanged. The unused external MathJax loader is disabled because these notebooks contain no LaTeX. Export settings, input hashes, image counts and PDF hashes are retained.

## Readiness

The proof triplet is complete. Failed V1 captures remain rejected. Custodian sealing and log-receipt intake remain separate readiness requirements; the [handoff](../../g2_03_retention_handoff.md) identifies the prepared packages.
