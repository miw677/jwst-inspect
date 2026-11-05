# G2-16 Measurement Register

## Contents

- [Specification](#specification)
- [Regeneration](#regeneration)
- [Mission Information](#mission-information)
- [Observation Boundary](#observation-boundary)
- [Run-Specific Channels](#run-specific-channels)
- [Recorded Verification](#recorded-verification)
- [Retained Review Evidence](#retained-review-evidence)

## Specification

Use `interface/measurement_register_v2.json` for the source-bound inventory of the observation packet, legacy truth declarations and default sensor profile. Each field retains its provenance, units, frame, availability and access classification, with explicit acquisition, arrival, cadence, range and error-budget facets. The inventory follows schema references and enumerates structured estimate records while keeping vectors and timestamps atomic.

Keep representation limits separate from physical operating ranges. Hardware camera rate is a reference ceiling; actual cadence and physical error remain unresolved until supported by run-specific evidence. Unavailable default inspector, environment and target channels retain explicit unavailable facets. Run-specific synthetic proxies require their own channel registries and evidence. The target switch remains disabled by default, and enabling it grants no access to hidden target state.

Preserve the existing runtime contracts and their privilege rules. The new register does not change packet validation, inference permissions, calibration or operational acceptance. Numeric fields added beyond the legacy register require explicit unit/frame annotations in `interface/measurement_field_annotations_v2.json`; missing annotations refuse regeneration.

## Regeneration

Run from the personal checkout. The builder derives the register from source contracts and records their hashes. The checker independently rebuilds the expected inventory and refuses omissions, duplicates, changed permissions, invented calibration and stale source hashes.

```bash
python3 -B benchmark/src/validation/measurement_register.py --build benchmark/interface/measurement_register_v2.json
python3 -B benchmark/src/validation/measurement_register.py --check benchmark/interface/measurement_register_v2.json --verify-published
```

Use `--report` to retain the completeness receipt. Published-input verification checks the immutable version paths and hashes already recorded in the sensor configuration; it does not silently refresh them. Source changes require deliberate reconciliation and regeneration.

## Mission Information

Use `interface/mission_information_policy_v1.json` to identify available fixed calibration, camera identity, coordinate conventions and clock/exposure conventions. Resolve the declarations with `src/validation/mission_information.py`. Each value carries its source hash and JSON pointer. The consumer context returns metadata separately from `model_priors`; the current profile grants no mission-prior model features. RGB observation inputs remain governed by the existing observation contract.

```bash
python3 -B benchmark/src/validation/mission_information.py --output /tmp/g2_mission_information.json
python3 -B benchmark/src/validation/mission_information.py --check /tmp/g2_mission_information.json
```

Call `consumer_context(declaration, target_enabled=False, model_priors={})` when resolving this default profile. It refuses missing or changed priors, source drift, extra fields, metadata promoted to model features and non-boolean switches. Enabling target telemetry is refused while this profile has no target measurement. Supporting it requires an explicitly versioned channel contract and causal evidence; the switch alone cannot expose published target truth. Run-specific synthetic proxies retain their separate registries and do not inherit permission from this default-profile declaration. This checker validates metadata access, not an end-to-end inference run.

## Observation Boundary

Use `src/temporal/validate_live_delivery.py` to audit the complete native callback, decision, inference and model-ledger census. Its `check_request` requires the exact top-level RGB envelope and exact nested image-reference fields. It binds observation identity, acquisition/delivery times, image path, hash and byte count to the selected capture. Acquisition and delivery must precede the actual selection epoch; booleans and floating-point timestamps are refused. The selected camera receipt, model response and controller belief must retain the observation identity.

Only rendered RGB content is the declared model feature. The envelope's observation ID and timestamps support routing and causality; image path, hash and byte count resolve and verify the asset. Extra fields are refused even when their names are absent from the forbidden-field register. This audit inspects recorded requests; it does not install a new runtime model guard or prove that the scripted controller's separate native state is observation-only.

The audit also binds callback latency to the original clock journal. Acquisition, delivery, selection, actual model completion and decision retain their native epoch sequence numbers. `callback_timing.csv` and its JSON companion report each adjacent interval and acquisition-to-decision duration in both monotonic wall time and simulation time, linked to the audited inference request digest. Only newly executed calls enter this census; reuse and unavailable observations do not become new timing measurements. Refuse changed phase times, reversed epochs and clock resets. A paused simulation clock can have positive host processing duration. These host intervals include dispatch and persistence overhead, so they are not isolated model/kernel timings or physical transport calibration.

Build `notebooks/g2_16_inference_boundary.py` with `jwst-nb check` and `jwst-nb build`, then execute the built notebook with `src/temporal/execute_quality_notebook.py` in a CPU allocation. Set `G2_BOUNDARY_REPO` to the personal clone, `G2_BOUNDARY_INPUT` to the complete retained native root and `G2_BOUNDARY_OUTPUT` to a separate fresh result directory. `RUN_MODE` defaults to `full`; the proof audits the entire supplied attempt and requires successful original scheduler accounting. Dependencies are pinned in `notebooks/g2_16_inference_boundary_requirements.txt`.

The CPU exception applies because this notebook parses metadata and streams hashes without decoding images or executing tensor operations. Retain the per-decision request digests, complete input-hash census, refusal log, executed notebook and HTML. A recorded-call audit does not require rerendering or rerunning completed inference. The [boundary receipt](/data/groups/benchmark/runs/g2_observation_boundary_52dybnuq/result/receipt.json) and [executed notebook](/data/groups/benchmark/runs/g2_observation_boundary_52dybnuq/evidence.ipynb) retain the current proof; standard PDF export and sealed custody remain separate.

The [callback timing CSV](/data/groups/benchmark/runs/g2_callback_timing_j3v5nfow/result/audit/callback_timing.csv), [receipt](/data/groups/benchmark/runs/g2_callback_timing_j3v5nfow/result/receipt.json) and [executed notebook](/data/groups/benchmark/runs/g2_callback_timing_j3v5nfow/evidence.ipynb) extend this proof with both clocks for each retained model call. Original simulation, source files and model executions remain unchanged; standard PDF export and sealed custody are still pending.

## Run-Specific Channels

Use `src/temporal/run_measurement_register.py` to reconcile a retained temporal export with its native producer registries and strict RGB-boundary audit. Supply `--run-root`, `--native-audit` and an `--output` outside the retained run. Use `--check` to validate an existing register against the same sources. The builder refuses changed source hashes, missing roles and exported declarations or permissions that disagree with the native channel definitions.

Retain each channel's source kind, units, frame, width, declared cadence, freshness/alignment limits and imperfection declarations. Sample counts describe recorded availability. Derive observed acquisition cadence from consecutive intervals over the first-to-last acquisition span, retaining the exact rational rate and interval bounds. Use the complete camera queue census and channel sample identities, including acquisitions never selected for inference. Refuse repeated identities or malformed timestamps; empty, singleton or coincident-epoch records have no inferred cadence.

Measure delivery delay only where an actual arrival callback exists. Preserve unavailable arrivals as null, and keep dropped, pending and unsampled camera statuses separate. The camera delay uses delivered queue callbacks, not requested arrival times or source-image preparation. Retain individual events in `timing.csv` and source hashes in the register so every summary can be checked. Rates describe the retained simulation interval, including invalid acquisitions; they are neither valid-output throughput nor physical sensor rates. Simulation delay is not wall-clock inference latency. Physical operating range, calibrated error and hardware timing remain unresolved.

Keep `model_input_permitted` separate from `model_consumption`. A temporal channel can be permitted while absent from the audited RGB model requests. This does not rule out another consumer; it records which consumer the evidence covers. Target telemetry remains explicitly disabled for the current native exporter, and the register includes the camera, inspector, environment and target scopes for every role.

The observation-boundary notebook also builds this register, writes `channels.csv` and checks rejection of altered permissions, invented calibration/consumption, missing channels and source drift. The [run-register receipt](/data/groups/benchmark/runs/g2_run_register_4bss3yo7/result/receipt.json) accompanies the source-bound declaration, channel CSV and executed notebook/HTML in that attempt. This run-specific inventory supplements the default-profile register without changing its permissions or calibration status.

The [observed-timing register](/data/groups/benchmark/runs/g2_observed_timing_6petv_bx/result/run_measurement_register.json) adds measured simulation cadence, interval bounds and arrival delays. Its [per-sample timing CSV](/data/groups/benchmark/runs/g2_observed_timing_6petv_bx/result/timing.csv), [receipt](/data/groups/benchmark/runs/g2_observed_timing_6petv_bx/result/receipt.json) and [executed notebook](/data/groups/benchmark/runs/g2_observed_timing_6petv_bx/evidence.ipynb) retain the complete census and refusal checks. This remains working evidence pending standard PDF export and sealed custody.

## Recorded Verification

Build `notebooks/g2_16_measurement_completeness.py` with `jwst-nb check` and `jwst-nb build`, then execute the built notebook using `src/temporal/execute_quality_notebook.py` inside a CPU Slurm allocation. Set `G2_MEASUREMENT_REPO` to the personal checkout and `G2_MEASUREMENT_OUTPUT` to a fresh attempt directory. The notebook defaults to full mode through `RUN_MODE`; test mode never substitutes for the proof run. Its dependencies are pinned in `notebooks/g2_16_measurement_completeness_requirements.txt`.

This stage parses source metadata and hashes files only; it opens no image buffers, textures, meshes, tensors or dataframes. This is the CPU-partition exception. Retain the executed notebook, HTML, scheduler accounting, CSV inventory, receipt and artifact manifest together. Request the standard PDF export separately. The receipt separates specification coverage from unresolved calibration and operational acceptance.

The retained [completeness receipt](/data/groups/benchmark/runs/g2_measurement_wb8n6018/receipt.json) accompanies the [executed notebook](/data/groups/benchmark/runs/g2_measurement_wb8n6018/evidence.ipynb) and its HTML in the same team run directory. This is working review evidence; standard PDF export and sealed delivery remain separate.

The [mission-information receipt](/data/groups/benchmark/runs/g2_mission_priors_3lzovxc7/receipt.json) adds the source-derived prior declaration, consumer context and target/feature refusal evidence. Its executed notebook and HTML are retained alongside the declaration and CSV inventory. The earlier failed notebook attempt remains linked from `submission.json` rather than being overwritten.

## Retained Review Evidence

Use the [sealed handoff and PDF supplement](g2_16_handoff.md#sealed-delivery) for the consolidated current review package. Its [retained run register](/data/groups/benchmark/records/g2_16_review_001/handoff/result/package/retained_proof/result/run_measurement_register.json), [per-sample timing](/data/groups/benchmark/records/g2_16_review_001/handoff/result/package/retained_proof/result/timing.csv) and [callback timing](/data/groups/benchmark/records/g2_16_review_001/handoff/result/package/retained_proof/result/audit/callback_timing.csv) retain the audited source and clock evidence. The [accepted observation PDF](/data/groups/benchmark/records/g2_16_review_001_pdf_001/export/g2_16_native_observation/evidence.pdf) accompanies the unchanged executed notebook and HTML.

Treat earlier working-attempt links and pending labels above as historical provenance. The outer supplement resolves delivery only for its explicitly listed proof sets; it does not claim a separate PDF export for every predecessor attempt. Preserve unresolved physical uncertainty, native frame validation and consumer scope. Neither the default-profile inventory nor retained simulation timing supplies physical calibration or permission to expose hidden state.
