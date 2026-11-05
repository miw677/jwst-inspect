# G2-18 Handover Reconciliation

## Contents

- [Reviewed Sources](#reviewed-sources)
- [Group 3 Runtime](#group-3-runtime)
- [Damage Labels](#damage-labels)
- [Retained Evidence](#retained-evidence)

## Reviewed Sources

Compare the delivered Group 3 subtree from merged [PR166](http://jwst-ws:3970/jwst-inspect/jwst_inspect/pulls/166), canonical commit `d2010a20e254ce122f20fc8189077f9c66d701a6`, with `configs/g2_group3_interface_source.json`. Review Yaimara's [PR142](http://jwst-ws:3970/jwst-inspect/jwst_inspect/pulls/142) at `59db72ed4da965fe731ba65454b8a220cfd5591e`, especially `receiver_compatibility.md`, `scenario_label_spec.md` and `build_receiver_graph.py`. PR142 is a draft proposal, not an accepted label contract. This assessment serves G2-16's permitted observation boundary and G2-18's source-bound temporal data.

## Group 3 Runtime

The published capture implementation changes automatic capture storage paths and adds manual-capture routing, runtime-asset validation and camera/pair metadata. The adapter and reader retain the pinned bytes, but that alone does not establish capture compatibility. The simulation lifecycle, PhysX bridge, camera display, mission configuration, controller, planning and task rules also change. New physical-actuator and inertia settings affect braking, camera up-axis handling and settling criteria.

- **Source:** create a separate published-runtime pin and dependency inventory for new attempts, while keeping the existing pin available for reproduction. Validate the actual published asset dependencies rather than substituting old Factory or camera settings.
- **G2-16:** verify the new captured-state, intrinsics/extrinsics and frame conventions against the restricted readback path. Additional source truth and calibration metadata remain outside model features unless the observation contract permits them.
- **G2-18:** adapt capture lifecycle, retained storage locations and callback timing against the delivered implementation. Re-run a bounded native capture and action sequence with source hashes, acquisition/arrival checks, live mount reads and the forbidden-field gate before sizing new full trajectories.
- **Dynamics:** record the selected physical-actuator/inertia configuration and validate its actual timestep, damping, camera axes and abort/settling behavior. A source sync or a short upstream smoke is not full mission acceptance.

Do not change the active historical pin merely to make a hash gate pass. The new runtime requires new evidence; it cannot inherit measurements from the retained runtime.

## Damage Labels

The newer PR142 draft strengthens pair-local provenance: source pair identifiers and membership must agree, and each healthy/damaged role identifier must resolve to that pair's actual member. Its added negative check substitutes a different real healthy capture and expects refusal. These checks are useful requirements for a future versioned damage receiver; this review inspected the code and did not rerun its evidence. Do not merge the draft wholesale into PR143 or reinterpret the richer graph as the existing single-cause schema. The metadata changes do not repair NVML timestamps, supply missing temporal histories or alter the healthy calibration family.

PR142 preserves October anomaly-source truth separately from view-dependent visibility. The current `interface/g2_19_label_v1.schema.json` and `src/anomaly/labels.py` assume one cause/symptom per record, unique image identities and identical scene references within a pair. The proposed `g2_19_observation_graph_v2_proposal` is deliberately a different representation and remains rejected by the current validator.

- **Versioned representation:** distinguish physical cases, unique captures, shared scene context, rendered variants, pair edges and individual footprint observations. Preserve actual scene hashes and shared healthy captures rather than inventing identical stages or new independent images.
- **Observation states:** represent unresolved and out-of-frame views explicitly. Neither is a healthy negative or an automatically observable event. Preserve multiple causes and masks without choosing one as the image's sole cause.
- **Lineage:** establish physical-realization groups and prospective splits before using the release for calibration or evaluation. Source attempt/view identifiers and static image pairs do not establish independent temporal trajectories.
- **Registry:** reconcile the October physical families, quantities and units with a new source-bound registry; do not transfer September severity bands by name. Verify the input-root layout, source truth and paired-artifact references.
- **G2-16 boundary:** keep hidden damage truth, severity, masks and scene-condition labels in evaluator metadata. Receiving a richer graph is not permission to expose it to inference.

The receiver work can proceed from the published October assets and the documented proposal. It does not require a separate receiving-group approval as a coding prerequisite. Scientific acceptance, frozen label definitions and measured detectability remain explicit evidence requirements.

## Retained Evidence

PR143 includes canonical `main` at `1bd4d8d9f1ff292d22b4176b512efc047302ccd2`, including the Group 1 mission-scene and contract updates. No newer canonical commit was found in this review. Existing current-publication checks and explicit runtime compatibility remain required; merged availability does not change historical source pins or retroactively qualify old captures. See the [current acceptance status](g2_flight_acceptance.md#current-g2-16--g2-18-acceptance) for completed protocol/separation work and reviewer-readable recovery evidence.

The independently enrolled healthy family contains no damage intervention and remains governed by its original source identity. PR142 does not invalidate that healthy sequence. The standoff reconciliation changes the numerical audit's error propagation only; it does not upgrade the original runtime, replace the original safety receipt, repair GPU telemetry, accept physical dynamics or freeze detector thresholds.
