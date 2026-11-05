# A3a contract guide and smoke evidence

CPA A3a is the completion guide. **G2-01 — Synthetic Schema v1** and **G2-16 — Mission Measurements and Observation Privilege Specification** supply the alignment descriptions: explicit field definitions, observation/label/provenance separation and temporal representations with consistency checks.

**Incomplete G2-16 interface revision:** Chi Chun approves the v1 packet structure for review. `measurement_register_v1.yaml`, `observation_contract_v1.json` and `temporal_contract_v1.schema.json` define the proposed handoff. The producer is fixture-only, Group 3 receiver acceptance is pending and operational status is not ready. A1 stays accepted; B1 repeatability, A3b downstream receipt, G2-03 expanded physical validation and G2-18 actual synchronized histories remain separate.

## File map

| File under benchmark/ | Purpose |
|---|---|
| interface/field_definition_inventory_v2_draft.json | 109 typed nominal-schema entries with units, frames, provenance, use and explicit pending decisions; not every writer extension |
| interface/field_privilege_register_v2.json | Field-family roles, interface-approved G2-16 v1 decisions, pending receiver boundary and Group 1 source reference |
| interface/inspector_sensor_reference_v1.json | Source-hashed excerpt of the published Group 1 inspector specification |
| interface/observation_candidate_v0_draft.schema.json | Closed RGB candidate packet, separate routing metadata, no implicit ground-truth access |
| interface/temporal_proposal_v0_draft.schema.json | One timing schema with independent_views and authored temporal_sequence_fixture profiles |
| interface/fixtures/a3_draft.json | Three named examples shared by tests and notebook: observation, independent_views, temporal_sequence |
| src/validation/validate_a3_draft.py | Observation, causality, latency, missingness and sequence consistency checks |
| notebooks/diagnostics/a3_contract_smoke.py | Executable 30-frame demonstration and CPU review mode |
| interface/measurement_register_v1.yaml | Approved field roles, units, frames, provenance, availability and privilege boundaries |
| interface/observation_contract_v1.json | Versioned camera-observation, pose-estimate and optional-damage packet schema |
| interface/temporal_contract_v1.schema.json | Measurement-owner-approved timing, availability and fault-reference envelope; receiver acceptance pending |
| interface/fixtures/g2_16_example_mission_packet.json | Observation-only mission-packet example with no simulator truth |
| src/validation/validate_g2_16_contract.py | Interface packet, causality, sequence, uncertainty and leakage validator; operational integration pending |
| docs/g2-16_uncertainty_error_budget.md | Measurement semantics and explicit limits on accuracy and uncertainty claims |

The previous null-only timing schema duplicated the independent_views profile and has been removed. Its meaningful rejection checks now exercise that profile. Invalid examples are mutations in the tests and notebook, not duplicate JSON files. The observation policy lives in the existing privilege register; there is no second policy register to keep synchronized. The field inventory and camera source excerpt remain separate because they describe different things: nominal output definitions versus a published external instrument reference.

## Placeholder and ownership rules

Unknown independent-view times remain null, with channel availability, reason and owner. Zero is a valid timestamp only in an explicitly defined timed example; it is never a replacement for unknown. Episode/step identity answers “which sample?”; acquisition, arrival and decision times answer “when photographed, delivered and used?” No timestamps are invented for the generated independent images.

The field inventory retains raw light intensity with machine-readable unknown physical units and the display label “Native USD/renderer intensity value; physical unit pending verification.” **Scene lights and FrameRecord.lights refer to the same modeled lights; the latter records their per-frame settings.** They are not separate environmental and onboard-light categories.

| Remaining item | Owner / handoff |
|---|---|
| Physical light intensity and material/color meaning; missing authored scene/frame provenance | Group 1 clarifies its source; Group 2 verifies producer interpretation |
| Legacy units/axes, sampling geometry, bbox convention, depth sentinel and writer-extension coverage | Crystal + Chi Chun producer review |
| Selected renderer/channels and calibration/priors permitted as model input | G2-16 v1 approves RGB plus fixed calibration metadata; RT/PT selection remains scenario metadata and true runtime pose remains forbidden |
| Clock/reset, operating cadence, latency/staleness, availability and fault references | G2-16 v1 defines the representation and consistency rules; operating values remain scenario-configured and the Group 3 loader receipt remains pending |
| Physical measurement/error model and expanded rejection suite | Chi Chun, B2/G2-03 |
| Flight-body mounts, trajectories and actual synchronized episodes | Flight/producer integration and G2-18; not established by camera optics |

The historical draft does not grant critic or teacher privileges. Perfect depth, semantic labels, true pose, seeds and unknown channels remain forbidden as sensor-conditioned inputs. The G2-16 v1 measurement register and contracts define an interface-approved incomplete revision; operational export remains blocked until Group 3 accepts the receiver contract and invokes the validator.

## What changed

Group 1's published `inspector_microsat_v2/inspector_spec.yaml` replaces the missing camera-definition dependency. The versioned `interface/inspector_sensor_reference_v1.json` records the exact source hash and relevant published fields, preserving the engineering-reference qualification and unmodeled effects.

An opt-in `--inspector-spec` preparation argument maps that reference into the Factory camera overlay. The existing default profile is unchanged. The mapping pins the original YAML and a derived mapping receipt in the source-hashed run bundle.

| Definition | Published value | Implementation |
|---|---|---|
| Resolution | 2464 × 2056 | Native output; conflicting resolution override rejected |
| Pixel pitch | 3.45 micrometres | Determines horizontal/vertical film aperture |
| Focal length | 16 mm | Converted to USD tenths of a scene unit |
| Pinhole intrinsics | fx = fy ≈ 4637.6812 px; cx = 1232, cy = 1028 | Checked against pitch, focal length and resolution; no silent cropping/resizing |
| Exposure / aperture / ISO | 0.005 s / f/8 / 100 | Authored camera attributes and recorded runtime exposure settings |
| Focus / clipping | 20 m / 0.01–1,000,000 m | Converted to scene distance units |
| Body frame and mounts | Published two-camera reference transforms | Retained as reference; not represented as implemented flight-body poses |
| Maximum camera rate | 34 Hz | Reference upper bound; not automatically chosen as operating cadence |

USD focal length and film aperture use tenths of a scene unit. For a metre-scale stage, 16 mm becomes **0.16 USD focal-length units**, not 16. The helper derives values using the actual target stage's `metersPerUnit`; it does not relabel the target stage based on the inspector body's scale. The camera remains a target-view camera with its existing USD optical axes. The body's +Y optical-front convention is recorded separately.

**This integrates reference camera optics and exposure, not the full spacecraft sensor simulation.** It does not mount two rendered cameras on a flown inspector, integrate dynamics/estimation, model shot noise or distortion, or make lidar/multispectral geometry into a sensor. Group 3 owns the flight/consumer interface decisions; Chi Chun owns measurement verification. Reference fields marked observable are not automatic permission to expose simulator truth.

## Values instead of empty slots

The notebook now displays a 30-step **authored timing proposal** with populated episode/step IDs, acquisition, arrival and decision times. It validates the whole sequence:

- Proposed cadence: 10 Hz (100 ms per step), below the published 34 Hz maximum.
- Proposed delivery delay: 20 ms; decision 30 ms after acquisition.
- Proposed maximum age: 50 ms.
- First acquisition: 1.000 s; last acquisition: 3.900 s.

Those choices are reviewable examples, **not approved settings or measured timings**. They are deliberately saved in `proposed_timing_sequence.json`, separate from generated independent images. A non-null demo must never be mistaken for a timed sensor episode. The 5 ms camera exposure is the shutter interval, not delivery latency. Actual capture/delivery events need instrumentation and a clock agreed with Group 3; actual temporal imagery also needs evolving scene/trajectory state.


## Run or review the notebook

From the personal checkout, submit a new output attempt under an allowed run root: private scratch as below, or `/data/groups/benchmark/runs/` so teammates can read it (`BENCHMARK_RUN_ROOTS`, see `src/generation/README.md`):

~~~bash
export JWST_REPO="$PWD"
export A3_INSPECTOR_SPEC=/data/shared/assets/digital_twin/inspector_microsat_v2/inspector_spec.yaml
sbatch --output=/data/scratch/$USER/benchmark/a3_draft/a3-%j.log \
  benchmark/sbatch/a3_contract_notebook.sbatch \
  /data/scratch/$USER/benchmark/a3_draft/a3-UNIQUE
~~~

The parent directory must exist. The runner refuses an existing output attempt, builds the notebook, executes a fresh kernel and preserves executed notebook/HTML and source hashes even on failure. The CPU job submits the GPU child through the existing Factory launcher. Its job ID is recorded in fresh30/job.json; interrupting the notebook does not automatically cancel the child.

For CPU review of an existing completed batch, also set A3_REVIEW_ATTEMPT to that batch's attempt root and choose a new output attempt. The notebook reads and verifies the pinned inspector YAML/mapping rather than trusting a changed external file. It records generated_this_execution=false and submits no new render for the completed batch.

Checks cover all 30 IDs, both RGB sets and dimensions/encoding, 240 checkpoint payload hashes, 60 candidate packets, all-frame optics and both renderer exposure receipts, 16 demonstration cases and the A3 regression suite. The separate 30-step timing proposal is validated as authored data. **Image-quality assessment does not run, even diagnostically.** Required-output/schema integrity remains in scope.

## Branch review

All changed source, contracts, tests, notebook and documentation were reviewed. The earlier review fixed stale register status, unclear light-unit display, incompatible quality-cache reuse, unverified request reattachment, mutable-spec evidence review, acquisition-order regression across missing samples and invalid camera dimensions/clipping. Valid rendering settings and the camera application path were unchanged.

Before consolidation, CPU job 6253 passed all 54 benchmark tests; notebook 6254 completed seven code cells, 27 A3 regression tests and 16 demonstrations against the selected GPU 6245 batch. Consolidation preserves those checks while removing duplicate schemas, examples and status documents. Cleanup validation: CPU job **6262 passed all 54 benchmark tests**. CPU notebook **6263 completed 0:0**, seven code cells, **27 A3 tests and 16 demonstration cases**, rechecking the selected 30 frames, 60 candidate packets and 240 payload hashes. No new render or image-quality assessment ran. The combined policy/examples and expanded temporal schema were compared with their pre-cleanup contents and are identical. Evidence: /data/scratch/chuang/benchmark/a3_draft/cleanup-review-20260921-1/; full suite log: /data/scratch/chuang/benchmark/a3_draft/cleanup-tests-6262.log.

## Selected primary execution evidence

Use this single passing attempt for the current handoff and PR review:

- **Attempt:** `inspector-confirm-20260921-1`.
- **Source commit:** `01594059c471c384f214ecb241194adcaf59869c`, clean at launch. Generator source hashes and camera mapping match the preceding passing run.
- **GPU job 6245:** COMPLETED, exit 0:0, 8m31s including launcher validation. Generated 30 new frames at 2464x2056 with the published inspector optics/exposure and seed 50.
- **CPU notebook job 6244:** COMPLETED, exit 0:0. All seven code cells executed from a fresh kernel; `generated_this_execution=true`.
- **Validation:** nominal/schema checks pass; 60 candidate packets, 240 checkpoint payload hashes, per-frame camera optics and both renderer exposure receipts pass. All 16 draft examples and 21 A3 regression tests pass; the populated 30-step authored timing sequence validates.
- **Image-quality assessment:** not run. No quality report produced.
- **Primary evidence root:** `/data/scratch/chuang/benchmark/a3_draft/inspector-confirm-20260921-1/`.
- **Notebook:** `a3_contract_smoke.executed.ipynb`; readable export: `a3_contract_smoke.executed.html`.
- **Supporting files:** `execution_manifest.json`, `input_hashes.json`, `smoke_summary.json`, `proposed_timing_sequence.json`, and the `fresh30/` source bundle, generated data and validation reports.

This is the selected passing evidence, not a sealed release receipt. Earlier attempts remain preserved in their original locations and the agent work logs. An earlier capture stall did not recur in the subsequent runs; its root cause remains undetermined. This confirmation does not establish that stalls are impossible or substitute for B1 repeatability.

## Earlier evidence history

Earlier contract-only CPU 6225 and 1080x1080 GPU 6229 / review 6231 runs remain historical, not the selected inspector-camera evidence. CPU 6228 initially stopped at an incorrectly added A3 quality gate; that scope was corrected. Its historical quality report (22/30 passing) is B2 evidence only. A later initial inspector capture stalled at frame 8; retries 6240 and 6245 passed without changing settings. The stall's cause is undetermined. Original logs/artifacts remain preserved; consolidating this guide does not erase or relabel failed attempts.

## Research

[A3 contract research](a3_contract_research.md) contains primary sources and the reasoning behind units, observation privileges, time representations and explicit unavailable values. Research does not supply project-specific approval or physical calibration.

## G2-16 Interface Decision

The sensor-conditioned path accepts RGB and returns camera pose relative to `jwst_body`, validity and explicitly qualified uncertainty. Image identity, capture time and calibration accompany the estimate. Damage output is optional; a two-dimensional result does not require a fabricated three-dimensional location. State-based behavior cloning and PPO retain simulated state only as a separately labelled privileged baseline.

Use simulation time with a named epoch and reset. Define acquisition at the exposure midpoint, then require acquisition at or before arrival, arrival at or before estimate, and estimate at or before the policy decision. Derive latency from events and read the allowed observation age from scenario configuration. Existing independent frames remain untimed.

The v1 validator rejects future or stale observations, incorrect latency, invalid availability, inconsistent sequence identity, non-unit quaternions, inconsistent uncertainty, fabricated three-dimensional damage locations and forbidden truth fields. The Group 3 receiver must invoke this validator and retain its own acceptance receipt before the path is an operational inference integration.
