# G2-16 Receiving & Handoff

## Contents

- [Receiving Scope](#receiving-scope)
- [Evidence Package](#evidence-package)
- [Reproduction](#reproduction)
- [Export & Custody Preparation](#export--custody-preparation)
- [Sealed Delivery](#sealed-delivery)
- [Live Inference Guard](#live-inference-guard)
- [Native Guard Verification](#native-guard-verification)
- [Native Target Binding](#native-target-binding)
- [Acquisition Target Readback](#acquisition-target-readback)
- [Remaining Acceptance](#remaining-acceptance)

## Receiving Scope

Use `interface/g2_16_receiving_mapping_v1.json` with `src/validation/g2_receiving_compatibility.py` to verify the published Inspector, camera and frame declarations. Match current publication pointers and version manifests before comparing the receiving definitions. Keep the original Group 1 handover unchanged.

The mapping enumerates each difference from the exact historical register recovered by hash from git. It explains pose direction, camera identity, optical-centre position, producer output, receiver responsibilities and target-frame binding. Reject changed field sets, changed input permissions, unlisted differences, missing rules and source drift. A historical digest mismatch stays visible even when the copied sensor sections match the current publication.

Compare camera mount translations, rotations and optical-axis declarations with the published frame graph. Its matrix matches the declared USD-camera convention while its prose calls the matrix optical-to-body. Preserve the source numbers and the documented USD-to-optical conversion; report the wording conflict. This establishes receiving metadata compatibility within that stated convention. It does not establish a measured target/world transform, native geometry correctness or sensor calibration.

## Evidence Package

Use `src/validation/g2_16_handoff.py` to assemble a fresh review directory after compatibility verification. Recheck the retained proof manifest, actual successful scheduler accounting, notebook execution, HTML hash, original native input hashes and current implementation hashes. Reject stale or changed evidence. Copy the complete original proof alongside the current contracts; preserve its original execution identity. When native guard evidence is supplied, verify the recovered report manifest, current source snapshots, native input census, actual model capture bytes and compute sidecar against original telemetry. Preserve native scheduler state, native process exit and successful reporting job as separate outcomes.

The package includes:

- **Compatibility:** current publication/member hashes, historical reconciliation, receiving rules, camera bindings and explicit frame gaps.
- **Specification:** measurement coverage, source contracts, authored example packet, mission-prior declaration and disabled default target switch.
- **Inference:** original notebook and HTML proving the retained RGB request boundary, recorded channel inventory and both simulation/host timing. The authored example packet is not a measured pose result.
- **Acceptance:** a CSV checklist and machine-readable handoff receipt distinguishing verified specification, verified retained-run evidence and pending validation/delivery.
- **Integrity:** a relative-path manifest covering the assembled package. The receiving proof notebook additionally records source hashes, phase times, host resource counters and refusal results.

Use the sealed copy below for review. Original provenance can name the private runtime that generated the data; the retained package is not a self-contained runnable asset release. A newly assembled package remains working evidence until it receives its own export and custody receipts.

Open the [acceptance checklist](/data/groups/benchmark/records/g2_16_review_001/handoff/result/package/acceptance.csv), [receiving report](/data/groups/benchmark/records/g2_16_review_001/handoff/result/package/compatibility.json) and [handoff receipt](/data/groups/benchmark/records/g2_16_review_001/handoff/result/package/handoff.json) from the verified review attempt. The [executed receiving notebook](/data/groups/benchmark/records/g2_16_review_001/handoff/evidence.ipynb) and its HTML accompany the [proof receipt](/data/groups/benchmark/records/g2_16_review_001/handoff/result/receipt.json). Original inference notebook evidence is retained under the package's `retained_proof/` directory with its own unchanged manifest. The recovered native report is retained under `native_guard_proof/`; `native_guard_lineage.json` preserves scheduler outcomes, bounded guard acceptance and unavailable telemetry samples.

## Reproduction

Develop from the personal checkout and retain outputs in an authorized private or Benchmark team run directory. The notebook only parses metadata and streams hashes; it decodes no image, mesh or tensor buffers, so use a CPU Slurm allocation. Dependencies are pinned through `notebooks/g2_16_handoff_requirements.txt`.

Set `G2_HANDOFF_REPO` to the personal repository, `G2_HANDOFF_RETAINED` to the complete original observation-boundary proof directory and `G2_HANDOFF_OUTPUT` to a fresh result directory. Supply `G2_HANDOFF_NATIVE_REPORT` and `G2_HANDOFF_NATIVE_ATTEMPT` together to include the successful native guard report and its original attempt. `RUN_MODE` defaults to `full`. Compile the Python source, run `jwst-nb check notebooks/g2_16_handoff.py`, build its notebook with `jwst-nb build`, then execute the built notebook with `src/temporal/execute_quality_notebook.py` inside the scheduled allocation. Keep the resulting executed notebook, HTML, source snapshots and terminal accounting together.

## Export & Custody Preparation

Run `notebooks/g2_16_delivery_prepare.py` in a CPU allocation with `G2_DELIVERY_REPO`, `G2_DELIVERY_HANDOFF`, `G2_DELIVERY_NATIVE`, `G2_DELIVERY_OUTPUT` and `G2_DELIVERY_DESTINATION`. The native input is the original observation attempt directory, not its nested native result. For a handoff carrying native guard evidence, also set `G2_DELIVERY_GUARD_ATTEMPT` to that guard's original attempt. Refuse a missing, unrelated or changed guard attempt. Use a fresh output and a proposed new Benchmark records directory. Dependencies follow `notebooks/g2_16_delivery_prepare_requirements.txt`; full inventory mode is required. `G2_CUSTODY_REVIEW_BYTES` defaults to the project large-artifact review boundary and never grants retention authority.

Open the [prepared request](/data/groups/benchmark/records/g2_16_review_001/preparation_proof/result/delivery_request.json), [complete source inventory](/data/groups/benchmark/records/g2_16_review_001/preparation_proof/result/custody_inventory.csv) and [executed preparation notebook](/data/groups/benchmark/records/g2_16_review_001/preparation_proof/evidence.ipynb). The request proposes `/data/groups/benchmark/records/g2_16_review_001` and identifies the successful handoff, original observation and recovered native-guard notebook/HTML sets for standard PDF export. The failed native notebook remains failure provenance in the inventory and is excluded from the successful export list. No PDF or records directory is created by preparation.

Apply the [G2-03 retention method](g2_03_retention_handoff.md): retain original bytes and nested manifests, verify hashes before and after copying, then issue an outer receipt naming the sealed location and custody checks. Do not rewrite historical pending labels. For future deliveries, request the administrator export and supported retention operation, including the recorded large-artifact size review. The one-time exception documented below applies only to this completed delivery and does not authorize future exports or writes. Original external provenance stays explicit; this is retained evidence, not a self-contained asset release.

## Sealed Delivery

Open the [original retention receipt](/data/groups/benchmark/records/g2_16_review_001/retention_receipt.json) and the [PDF supplement receipt](/data/groups/benchmark/records/g2_16_review_001_pdf_001/retention_receipt.json) together. The supplement binds the original record by digest and records completed PDF export, direct visual review of every page and verified read-only retention. The member explicitly approved standard Jupyter nbconvert and an additive supplement; the administrator shared converter was not used. Custody is member-owned read-only, not administrator-owned.

Use the proof sets in the supplement, each containing unchanged executed notebook and HTML bytes beside its accepted PDF:

- **Receiving handoff:** [PDF](/data/groups/benchmark/records/g2_16_review_001_pdf_001/export/g2_16_receiving_handoff/evidence.pdf).
- **Native observation:** [PDF](/data/groups/benchmark/records/g2_16_review_001_pdf_001/export/g2_16_native_observation/evidence.pdf).
- **Native guard:** [PDF](/data/groups/benchmark/records/g2_16_review_001_pdf_001/export/g2_16_native_guard/evidence.pdf).
- **Page review:** [review receipt](/data/groups/benchmark/records/g2_16_review_001_pdf_001/export/visual_review.json), including the unavailable-counter labels and image alternative-text limitation.
- **Integrity:** [manifest](/data/groups/benchmark/records/g2_16_review_001_pdf_001/retention_manifest.csv), [source verification](/data/groups/benchmark/records/g2_16_review_001_pdf_001/export/source_verification.json) and [terminal accounting](/data/groups/benchmark/records/g2_16_review_001_pdf_001/export/accounting.txt).

Read the outer supplement receipt as the current delivery status. The original acceptance CSV and nested receipts preserve their historical pending export/custody labels; do not edit them. Failed and visually rejected exports remain provenance, while the supplement explicitly selects the accepted PDFs. Export does not rerun inference or upgrade the proof to a newer implementation revision. Resolve the retained source identity and compare relevant implementation hashes before reusing the scientific findings after source changes.

## Live Inference Guard

New `prepare_live_delivery.py` exports enable `live_inference_guard.py` by default. The exported native pilot passes its actual `Group3TimelineClock` into `LiveActionSession`. Existing exports remain immutable. The explicit Python `guarded=False` option is for reproducing the historical unguarded harness only and cannot produce guard acceptance evidence.

Both caller-supplied request batches and requests built from image identities enter the same guard before prediction cache lookup. Enforce exact top-level and image fields, distinct observation identities, positive integer byte counts, original image hashes/paths, delivered acquisition and arrival timestamps, and callback ordering against the verified native clock epoch. Validate the whole batch before any member can reach the model. Retain accepted and refused requests with epoch references in a separate source-bound journal. Cached predictions require the same checks; no default clock or permissive fallback is supplied.

Use `notebooks/g2_16_live_guard.py` with `G2_GUARD_REPO`, `G2_GUARD_ATTEMPT`, `G2_GUARD_NATIVE` and `G2_GUARD_HARNESS`. Put the sourced `sizing.json` and built `evidence.ipynb` in the attempt. Execute inside the pinned container declared by `configs/g2_native_projection_environment.json`, in a measured Slurm GPU allocation. `RUN_MODE` requires `full`; `SEED` defaults to the project seed and `G2_NATIVE_PROJECTION_SAMPLE_S` controls the existing sampler cadence. Notebook dependencies are pinned by `notebooks/g2_16_live_guard_requirements.txt`; model dependencies come from the pinned native container/environment.

The proof uses the real checkpoint and complete original selected images. It reopens copied native camera journals and uses retained native decision epochs; it does not create a new flight or manufacture clock readings. A single persistent model executes each ordered refusal/inference/cache transition, preserving the original per-decision batch and full image shape. Every actual model request and response is ledgered. The receipt binds allocation, guard journals, progress, telemetry, predictions and model ledgers by hash, with source and harness identity retained in the sizing record.

Open the [executed guard notebook](/data/groups/benchmark/runs/g2_live_guard_e5t9qpau/evidence.ipynb), [verification receipt](/data/groups/benchmark/runs/g2_live_guard_e5t9qpau/result/receipt.json), [sizing record](/data/groups/benchmark/runs/g2_live_guard_e5t9qpau/sizing.json) and [terminal accounting](/data/groups/benchmark/runs/g2_live_guard_e5t9qpau/accounting.txt). The refusal journal includes actual earlier native epochs as well as mutated request envelopes. Telemetry reports device-wide activity and memory alongside the separate process census; co-tenant load cannot be attributed to this model. This short functional probe does not establish a steady-state throughput operating point or admit a long GPU job.

## Native Guard Verification

Use `notebooks/g2_16_native_guard.py` to test the guarded export with newly rendered images and live native clock callbacks. Create a fresh operating export with `prepare_live_delivery.prepare(..., operating=True)`. Preserve the pinned renderer, published current scene, original image resolution, samples, seed and declared mission horizon. Size the bounded diagnostic prefix from retained native measurements and submit through the measured GPU plan gate. The prefix is an inference-boundary test and never substitutes for full-flight acceptance.

The notebook consumes the existing `G2_OPERATING_*` paths and sourced `probe_steps` and `torch_budget_mib` entries from its sizing file. It uses `sbatch/operating_profile.sbatch`, the pinned native container and `notebooks/g2_16_native_guard_requirements.txt`. Bind the current temporal source hashes and guarded harness receipt before launch. The configuration and submission artifacts preserve the exact command, resource request and inputs. Read `student_README.md` section 6.1 for allocation and attach instructions; develop in the personal clone and keep attempts in the Benchmark run tree.

`validate_native_guard.py` first audits the complete delivery and model census, then verifies each guard's camera, launcher and implementation identity. Require the guard epoch to lie between native selection and model completion; match its complete request and digest to the recorded prediction and unfiltered model ledger. Refuse absent guards, extra or missing records, altered identities and guard epochs outside the real callback interval. Record bounded native execution separately from complete mission acceptance, physical calibration and whole-controller privilege.

The [native attempt](/data/groups/benchmark/runs/g2_native_guard_avbfeubq/run/native) completed simulation, capture, inference and guard auditing before a notebook resource-plot error. The [recovered executed notebook](/data/groups/benchmark/runs/g2_native_guard_report_e8d8bg1f/evidence.ipynb), [guard receipt](/data/groups/benchmark/runs/g2_native_guard_report_e8d8bg1f/run/guard-audit/receipt.json) and [verification record](/data/groups/benchmark/runs/g2_native_guard_report_e8d8bg1f/verification.json) preserve the original native scheduler failure separately from its successful process exit and the successful reporting job. Recovery reuses identical native inputs and verifies their hashes without rendering or running the model again. This metadata-only recovery uses a CPU allocation; a fresh native execution requires the measured GPU grant.

Missing CPU, disk and network counters in the pinned native sampler remain unavailable. A process RAM reading absent after native exit also remains unavailable. The [compute sidecar](/data/groups/benchmark/runs/g2_native_guard_report_e8d8bg1f/run/compute.sidecar.json) counts missing samples instead of inventing zero measurements; device GPU/memory and available process RAM samples remain visible.

## Native Target Binding

Use `src/temporal/prepare_target_binding.py` to prepare a fresh attempt from `--record`, the verified private Group 3 `--runtime`, the shared `--assets` index and a new `--output`. It resolves the current scene and published mission-frame calibration. The complete scene loaded by the probe passes its publication inventory; the observatory calibration and frame-graph publications supply individually manifest-verified metadata only. Unlisted files are recorded and no observatory source is imported or executed. A metadata check does not admit that whole publication.

Build `notebooks/g2_16_target_binding.py` as the attempt's evidence notebook and execute it inside the pinned native container in a measured Slurm GPU allocation. Set `G2_TARGET_REPO`, `G2_TARGET_ATTEMPT`, `KIT_PORTABLE_ROOT` and `RUN_MODE=full`; dependencies follow `notebooks/g2_16_target_binding_requirements.txt` and `configs/g2_native_projection_environment.json`. Keep the full capture census and published scene. One native scene owner supplies all transforms; the complete camera batch is converted on CUDA. The retained native plan supplies a conservative short-probe memory bound, not an identical-workload throughput claim. Retain the new measurement before sizing any longer run.

`native_target_binding.py` compares the actual mounted asset matrix with the sealed native mount receipt. The published calibration defines `x_B = R_BA (x_A - com_A)`, so the world body orientation is `R_WA transpose(R_BA)` and its origin is `R_WA com_A + t_WA`. Compare this matrix path with the published quaternion and native Gf composition, then validate the existing camera conversion and quaternion round trip for every retained capture. Do not identify `JWST_ASSET`, `JWST_BODY`, the visual centre or the mission navigation origin with one another.

`G2_TARGET_POSITION_ATOL_M` defaults to `1e-6` for numerical position residuals and `G2_TARGET_ROTATION_ATOL` defaults to `1e-6` for rotation/matrix residuals; preparation pins them in the configuration, and they are numerical comparison tolerances, not physical error budgets. The proof retains reversed-rotation, malformed-source and non-rigid-camera refusals, source hashes, complete per-capture CSV/JSON, telemetry and figures with sidecars. The completed native stage can be reused only when its configuration, implementation and artifact hashes still match. Preserve partial attempts for diagnosis.

The entry point supervises the native process using the pinned runtime's default shutdown, with cleanup enabled. It writes completion only after successful process exit, successful telemetry and a measured process-memory peak within the grant. Missing memory readings remain explicit. A result written before a crash, a sampler failure or a budget breach does not become an accepted cache entry. The supervisor retains lifecycle failures beside partial outputs.

Here world means the native USD stage frame. The published frame graph also describes heliocentric ephemeris frames; this diagnostic does not construct that time-varying heliocentric pose or equate it with the native stage.

Treat the output as restricted evaluation truth. This is a native static scene remount and retained-camera conversion; it does not supply a target readback at every original acquisition, learned metric pose, physical sensor calibration or a completed flight. Keep the existing default sensor profile unresolved until a receiving path explicitly consumes a qualified run-specific binding. The presence of published mass-frame calibration does not calibrate camera measurements.

The target-binding findings in [PR143](http://jwst-ws:3970/jwst-inspect/jwst_inspect/pulls/143) identify the executed diagnostic and its working verification receipt, native residuals, scheduler accounting and review manifest. The manifest binds the figures, notebook, HTML, source snapshots and lifecycle evidence. Keep account-specific working paths in the review record until a new custody set exists. This diagnostic does not alter or extend the earlier sealed handoff.

## Acquisition Target Readback

Prepare the source-bound target configuration with `prepare_target_binding.py`, then export a fresh native harness with `prepare_live_delivery.py --operating --target-readback`. Set `G2_TARGET_BINDING_CONFIG` to the prepared configuration. Build `notebooks/g2_16_target_readback.py` and use the measured `operating_profile.sbatch` path with the same `G2_OPERATING_*` inputs as the native guard proof. Its requirements inherit the pinned native guard environment. Preserve the complete diagnostic prefix, renderer quality and mission declaration.

`NativeTargetCaptureHook` wraps the audited capture hook without changing its clock implementation or camera recorder. Read the native target before and after each paired acquisition, require one frozen native epoch and an unchanged target transform, and validate the body-frame conversion against native Gf arithmetic. Each restricted sidecar binds the actual capture receipt, frame digest, calibration, native epochs and numerical comparison. It is retained under the role's `target-readback` directory; the model request and default sensor configuration receive no new fields.

`validate_target_readback.py` checks the complete camera/readback census, source hashes, native callback intervals and restricted privilege. It independently recomputes all retained conversions in one CUDA batch and exercises changed-capture, moved-target, future-epoch and truth-as-observation refusals. The notebook also reruns the native guard audit over the actual model ledger. Keep the combined receipt, executed notebook, HTML, resource counters and residual figure with its sidecar.

The acquisition path qualifies static published targets in the native stage frame. It does not establish physical pose accuracy, a moving heliocentric target model, a learned pose estimate, full-mission acceptance or whole-controller observation-only behavior. Keep new working proof separate from the earlier sealed handoff and record any unavailable telemetry explicitly.

The [executed acquisition notebook](/data/groups/benchmark/runs/g2_target_readback_ak_q6gpp/evidence.ipynb), [combined verification](/data/groups/benchmark/runs/g2_target_readback_ak_q6gpp/run/verification.json), [target audit](/data/groups/benchmark/runs/g2_target_readback_ak_q6gpp/run/target-audit/receipt.json), [guard audit](/data/groups/benchmark/runs/g2_target_readback_ak_q6gpp/run/guard-audit/receipt.json) and [terminal accounting](/data/groups/benchmark/runs/g2_target_readback_ak_q6gpp/accounting.txt) retain successful new native execution. The [proof manifest](/data/groups/benchmark/runs/g2_target_readback_ak_q6gpp/proof_manifest.json) binds the source snapshots, rendered captures, notebook, HTML and visually reviewed figures. These are working team-run records, not a new sealed delivery.

## Remaining Acceptance

- **Native frames:** static remount validation and per-acquisition target readback pass their respective native diagnostics. Run-specific target poses remain restricted truth; a receiving consumer must explicitly retain those qualifications. Keep the default sensor profile unresolved and do not label these poses learned estimates.
- **Physical uncertainty:** preserve unavailable pose accuracy, confidence calibration and physical sensor error budgets. Synthetic timing and proxy channels do not fill these gaps.
- **Runtime scope:** the strict inference entry point passes both retained-image CUDA verification and a newly rendered native prefix. Complete mission and whole-controller observation-only acceptance remain separate evidence.
- **Delivery scope:** use the [sealed delivery receipts](#sealed-delivery) for the earlier handoff. The later static-binding and acquisition-readback diagnostics need their own export and custody sets; the earlier completed export does not grant scientific acceptance or seal later evidence.
- **Other tasks:** full factorial mission, observability and dynamics/safety acceptance remain separate G2-18 work and do not block the G2-16 specification's metadata checks.

For the next G2-16 extension, choose a measurement claim rather than repeating delivery work. Source a scenario-specific uncertainty or operating-range bound, retain its instrument/proxy provenance and units, and validate it against stored measurements before replacing an unavailable value. If testing the receiver transform, record the actual native target/world binding and compare it with the declared convention. Whole-controller observation-only validation requires an explicitly scoped consumer and an audit of every input it actually uses; the verified RGB model boundary alone cannot establish that claim. These are separate validation efforts, not a requirement to wait for another group's review.
