# Portable Sensor Validation Proof

We retain the executed notebook and its derived exports for [G2-03](http://jwst-ws:3970/gittemu/task/G2-03). The manifest binds the measured source revision, scheduled execution, full output files and byte hashes. Historical proof snapshots remain unchanged.

## Contents

- [Evidence](#evidence)
- [Readiness](#readiness)

## Evidence

- **Notebook:** [g2_03_sensor_validation.ipynb](g2_03_sensor_validation.ipynb).
- **HTML:** [g2_03_sensor_validation.html](g2_03_sensor_validation.html), exported directly from the executed notebook.
- **Provenance:** [manifest.json](manifest.json) and [scheduler accounting](scheduler_accounting.csv).

The [summary](summary.json) references complete report evidence through relative paths within this directory. The verifier can read the copied proof with no G2-03 environment variables. The [review checks](review_checks.json) record relocation and altered-policy refusals; [frame disposition](frame_disposition.csv) and its [sidecar](frame_disposition.sidecar.json) preserve the complete rejection census.

## Readiness

PDF export is pending. The shared exporter discarded imported execution outputs in the checked round trip; the executed notebook and its direct HTML export are preserved. This snapshot is not yet a complete notebook/HTML/PDF proof set.

We retain failed V1 captures as rejected evidence. Successful execution does not grant dataset release. Custodian sealing and log-receipt intake remain separate readiness requirements; the [handoff](../../g2_03_retention_handoff.md) identifies the prepared package.
