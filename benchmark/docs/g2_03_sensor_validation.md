# G2-03 Sensor Validation

We are revising [G2-03](http://jwst-ws:3970/gittemu/task/G2-03) after review. The suite checks rendered analytic fixtures, corrupted real buffers, full-pilot nominal schema and artifact integrity, and frozen stratified radiometry. Image acceptance remains open. The retained V1 criteria reject failing captures; inspector-lighting correction is deferred to V2. Successful execution of the suite does not accept a failed dataset.

## Contents

- [Status](#status)
- [Quality Policy](#quality-policy)
- [Evidence Contract](#evidence-contract)
- [Cache Identity](#cache-identity)
- [Method](#method)
- [Reproduction](#reproduction)
- [Publication Requirements](#publication-requirements)
- [Legacy Compatibility](#legacy-compatibility)

## Status

We keep the request WIP while the review findings and publication requirements are resolved. Crystal confirmed that her evidence-completeness and cache-identity concerns are resolved; Chloe accepted the core rewrite and requested retention and portability follow-ups. These comments do not authorize dataset release. Earlier manual-review estimates do not describe the full measured failure population. Changing a threshold changes classification, not the source images.

The [portable rerun](notebooks/g2_03_portable_002/README.md) and [renamed suitability rerun](notebooks/image_suitability_agreement_004/README.md) retain complete executed notebook, direct HTML and Chrome PDF proof sets, relative evidence and manifests. The export receipts distinguish the new inline-figure notebook execution from the reused full-pilot audits. The [retention record](g2_03_retention_handoff.md) names the verified sealed packages and their outer receipt.

We retain the earlier [executed validation proof set](notebooks/g2_03_retained_v1_001/README.md) and [V1 example decisions](notebooks/image_suitability_agreement_002/README.md). The proof manifest binds the source revision, scheduler accounting, unchanged limits, numerical rejection census and real-report regression outcomes. Both pilots are rejected; fixture/corruption suite checks pass. Evidence retention is complete under D-csiu-016; reviewer/receiver acceptance remains open.

We preserve the original audit and every subsequent policy report. Required nominal schema, nonblack and artifact-integrity checks cover every sample; median brightness and clipping cover only the recorded distance-stratified selection. This distinction applies to every acceptance claim.

## Quality Policy

We retain the existing pre-v6 acceptance criteria for the current V1 review and reject any image that fails an applicable required test. Missing, unrun or inconsistent required evidence cannot establish acceptance. We reject the illustrated V1 captures now, retain difficult cases only as rejected evidence, and defer inspector-lighting changes and corrected captures to the V2 handoff. Correct V1 rejection can support completion of the validation suite without accepting the failed dataset or waiting for V2 generation.

The example notebook is an owner decision record, not a full acceptance-gate run. Existing v6 reports remain historical provisional results; they cannot substitute for a complete report under the retained criteria. The batch gate now selects the retained criteria explicitly. Full rerun evidence, reviewer confirmation and custodian retention are required before G2-03 closure.

The standalone `check_image_quality.py` retains its existing defaults and CLI overrides. It does not read G2-03 environment settings. RGB capture trials therefore keep their existing behavior.

The CUDA batch gate requires explicit `G2_03_QUALITY_POLICY=g2-03-retained-v1`. Absent, unknown and legacy v6 policy selections fail. Existing `G2_03_CONTENT_FLOOR`, `G2_03_SUBJECT_NONBLACK`, `G2_03_SUBJECT_MEDIAN` and `G2_03_SUBJECT_WHITE` settings must equal the unchanged standalone criteria; overrides that change these criteria are refused rather than silently relabelled. Near-white encoded luma is an image-space proxy, not calibrated saturation.

Under D-csiu-012 we reject failing V1 captures now, retain them only as evidence and defer correction to the V2 handoff. The receipt separates fixture/corruption suite checks from dataset validation and release acceptance. A scientifically rejected V1 pilot is a valid negative finding; the release command still refuses the dataset. Reviewer confirmation and evidence retention are not inferred from execution success.

## Evidence Contract

The receipt assigns a unique role to every required fixture, corruption, pilot batch, schema, metrics, radiometric selection, fixture manifest, preset and telemetry artifact. The release gate requires the complete role set, verifies nonempty files, byte counts and hashes, then reads the reports.

The notebook copies required external reports byte-for-byte into its proof directory and records every evidence path relative to that directory. Copy the complete proof directory to relocate it; historical absolute paths inside report provenance describe the original run and are not dereferenced by the release verifier.

The gate derives technical verdicts from fixture measurements, noise checks, the complete corruption census, each pilot's frame failures and schema failures. It checks frame identities, radiometric selection and policy provenance, then rejects any disagreement with the report or summary labels. Image failures are also recomputed from recorded measurements and retained thresholds, preventing a failed frame from being relabelled as passing. `validation_passed` and `release_accepted` are separate fields. A successful notebook execution is evidence that the workflow completed, not a release authorization.

The release CLI is an intentional permanent hold: it always exits with refusal until a separately reviewed acceptance-record contract is implemented. Its current interface has no acceptance record and no override that grants release. `evaluate()` still reports technical validation and suite outcomes independently. Failed V1 images remain rejected even after custodian retention.

Receipt verification reads the recorded policy and compares its identifier and limits against the approved retained policy. It does not read `G2_03_QUALITY_POLICY` or threshold overrides from the shell. Producing or reusing an audit still requires explicit batch policy selection and full identity matching.

## Cache Identity

The batch report records the selected policy and limits, effective scientific settings, validator source hashes, schema hash, source commit, dependency versions and input manifest/configuration identities. The notebook resolves the intended identity from `G2_03_PILOT_ROOT`, current source and settings before reusing each report.

Missing provenance or any mismatch refuses reuse and requires the affected full audit in a new output root. Historical reports remain historical; this workflow does not silently attach current provenance to them. Matching reports may be reused without recomputing their images.

## Method

We compare rendered radial and axial depth with independent analytic geometry; measure checkerboard corners from image contrast; test camera transforms, masks, boxes, exposure and clipping; and check the configured synthetic noise distribution with simultaneous confidence bounds. The range-noise model is an engineering proxy, not instrument calibration.

Corruption tests mutate copies of real renderer outputs and reseal numerical mutations so numerical rejection is distinguished from hash rejection. Copying supports separate filesystems and incomplete reruns. Expected fixture-input rejection is recorded separately from unexpected implementation exceptions, which propagate.

Pilot bounds checks use raw renderer boxes only for presence and image bounds. They do not establish cross-process box reproducibility. Expanded sensor channels, downstream perception accuracy, shared fixture agreement and receiver acceptance remain separate work.

## Reproduction

Develop and execute from the personal clone and its isolated worktree. The Benchmark workstream is `/data/groups/benchmark`; shared applications and retained records are read-only inputs. Follow `student_README.md` section 6.1 for a Slurm allocation, and use `jwst-ws-code` for allocated IDE kernels. Never execute from the published tree.

Build [the notebook source](../notebooks/g2_03_sensor_validation.py) using `jwst-nb check` and `jwst-nb build`. Use its [pinned requirements](../notebooks/g2_03_sensor_validation_requirements.txt). Set `G2_03_CLONE`, `G2_03_FIXTURES`, `G2_03_PILOT_ROOT`, `G2_03_AUDIT`, `G2_03_OUTPUT` and the explicit policy selection. Set `MPLBACKEND=module://matplotlib_inline.backend_inline` before notebook execution so figures remain embedded in the notebook and its exports. `G2_03_RUN_MODE=full` is the default; test mode cannot certify full validation.

The review driver `src/experiments/g2_03_review_run.py` uses `G2_03_REVISION_ROOT` for a unique attempt and `G2_03_PRIOR_ACCOUNTING` to cite the prior runtime measurement, measures preparation concurrency, audits the complete pilots and executes the built notebook. The report-only regression driver `src/experiments/g2_03_review_checks.py` additionally reads `G2_03_ORIGINAL_AUDIT` and `G2_03_BASELINE_SOURCE` (the reviewed standalone checker source file, whose hash is recorded), verifies the original failure census and exercises corrupt copies of real reports. It verifies a relocated proof in a fresh subprocess with every G2-03 environment variable removed, rejects altered receipt policies, and uses explicit checks that remain active under Python optimization. It requires no named git remote. Its CPU work reads JSON and hashes only; it performs no image or tensor processing.

Run `g2_03_batch_gate.py <sealed-pilot> --out <new-private-output>` inside the measured GPU allocation when the cache identity changes. `g2_03_batch_probe.py` measures preparation concurrency against unchanged full-resolution inputs. Set `G2_03_PREP_WORKERS` and `G2_03_QUEUE_DEPTH` from its retained ladder. This validates existing images without regenerating a dataset.

Scientific settings retain their inline defaults. Fixture settings include `G2_03_DEPTH_ABS_M`, `G2_03_DEPTH_REL`, `G2_03_REPROJECTION_PX`, `G2_03_EDGE_MARGIN_PX`, `G2_03_CORNER_WINDOW_PX` and `G2_03_METADATA_TOL`. Noise settings include `G2_03_NOISE_SIGMA_M`, `G2_03_NOISE_BIAS_M`, `G2_03_DROPOUT_PROBABILITY`, `G2_03_MIN_RANGE_M`, `G2_03_MAX_RANGE_M`, `G2_03_NOISE_CONFIDENCE` and `G2_03_SEED`. Pilot settings include `G2_03_EXPECTED_FRAMES`, `G2_03_WIDTH`, `G2_03_HEIGHT`, `G2_03_AUDIT_STRATA`, `G2_03_AUDIT_PER_STRATUM`, `G2_03_BACKGROUND_NONBLACK`, `G2_03_NEAR_WHITE_CODE` and `G2_03_HEARTBEAT_FRAMES`. Device and telemetry settings are `G2_03_EXPECTED_GPUS` and `G2_03_TELEMETRY_S`.

## Publication Requirements

The sealed pilot inputs are `/data/groups/benchmark/records/b1_pilots/pilot_1/` and `pilot_2/`. The fixture bundle, original and revised audits, and complete proof sets are retained under `/data/groups/benchmark/records/g2_03_review_001/`. The [outer retention receipt](g2_03_retention_receipt.json) binds their unchanged manifests to the retained destinations.

Keep the executed notebook, HTML and PDF together with a manifest in `benchmark/docs/notebooks/` after the proof-set requirements are met. The notebook, HTML and PDF exported from the executed notebook are now available in the documentation proof set. Evidence retention is complete; agent-log receipt intake and final review remain prerequisites for readiness. A successful technical rerun does not resolve the image-acceptance review. Historical notebook retention is separate from this request.

## Legacy Compatibility

`validate_sensor_fixtures.py` retains its historical CLI, exported functions and report shape for existing consumers. The authoritative analytic checks use `g2_03_fixture_gate.py`; the evidence contract uses `g2_03_release_gate.py`. A legacy pass is not G2-03 acceptance.
