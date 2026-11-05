# Render Regression Suite Handoff

The G1-18 render regression suite, handed to Swapnil Daingade and Seema Kavatkar on September 25, 2026. It checks a new set of renders of the JWST v1.1 release against the published golden set, under thresholds measured before any perturbation was read, and fails a change nobody annotated.

## Contents

- [1. What To Run](#1-what-to-run)
- [2. What It Decides](#2-what-it-decides)
- [3. Inputs](#3-inputs)
- [4. Evidence](#4-evidence)
- [5. Limits](#5-limits)

## 1. What To Run

- **Where:** from the `digital_twin` package root of a personal clone, inside a GPU allocation (`srun -p interactive --gres=shard:4 --pty bash`, student_README.md section 6.1).
- **Command:** `PYTHONPATH=src python -m programs.regression_check --golden /data/shared/assets/digital_twin/render_regression_golden_v2/golden --floor /data/shared/assets/digital_twin/render_regression_golden_v2/repeat --candidate <your render directory> --out <output directory>`.
- **An intentional change:** add `--annotation <arm>` naming an entry of `config/regression/expected_changes_v1.yaml`; add an entry there, by class or prim path, for a new intentional change.
- **Candidate renders:** the twelve `mirror_specular` views of the golden set with the same cameras, resolution and sample count; `capture_suite` writes them in the layout the suite reads.

## 2. What It Decides

- **Per view:** pass, accepted change, regression, semantic drift or missing buffer (`dtlib.regression.view_verdict`).
- **Exit code:** 0 when no view fails and the embedding was checked, 1 when any view fails, and 2 when every view passes but the embedding ceiling was not checked (`--no-embed`), so a pipeline can gate on 0 alone.
- **Reports:** `check_report.json` and `view_verdicts.csv` with every metric, breach, tie count, label verdict and change-region enrichment; the report records the code commit, the knobs and the embedding's weights digest and precision.

## 3. Inputs

- **Thresholds:** `config/regression/golden_thresholds_v2.json`, frozen from the repeat floor of the design run of record; the same file ships in `/data/shared/assets/digital_twin/render_regression_golden_v2/`.
- **Golden set:** `/data/shared/assets/digital_twin/render_regression_golden_v2/`, the golden and repeat renders of the design run of record with the thresholds, annotations and provenance.
- **Network weights:** `/data/shared/assets/digital_twin/resnet50_imagenet1k_v1_weights/resnet50-0676ba61.pth`, the default of `REGRESSION_EMBED_WEIGHTS`; the check refuses weights whose digest differs from `REGRESSION_EMBED_WEIGHTS_SHA256`.
- **Rules:** the knobs in `config/experiments/golden_set_design.yaml` (detection ratio, tie depth, region sigma, relabel floor, embedding model and weights digest).
- **Method:** `docs/methods/render_regression_design_v1.md`.

## 4. Evidence

- **Design run of record:** `docs/notebooks/golden_set_design_full_3e2b03`.
- **Suite validation:** `/data/shared/assets/digital_twin/render_regression_suite_validation_v2/`, the committed program against the published golden set with the embedding checked in every case. It passed the golden set as its own candidate and the repeat, accepted the annotated segment tilt and the annotated roughness change, and failed the unannotated tilt, the sun change, the relabel fixture and the missing-buffer fixture; `summary.json` lists each case's verdicts. Sealing it under the group's records is the custodian's step.

## 5. Limits

- **One preset:** the golden set is the `mirror_specular` preset of JWST v1.1; another preset or release needs its own golden set under the same knobs.
- **Coincident membranes:** the published sunshield swaps instance ownership between coincident layers from launch to launch; the tie rule keeps those swaps out of every verdict.
- **Fixture sizes:** the fixtures show the suite can see a change of each kind, not the smallest one it can see; the one-segment tilt breaches on half the views at a few times its ceiling, so a much smaller tilt would pass.
- **Anchor:** the golden sample count is not converged; the thresholds measure launch-to-launch noise, not distance to a converged frame.
- **Single floor:** every ceiling, the embedding's included, comes from one repeat launch, so it bounds one launch pair rather than the tail over many.
- **Embedding:** a photograph-trained network ranks change without a physical unit.
- **Tile alignment and mirror framing:** see the design note's Limits.
