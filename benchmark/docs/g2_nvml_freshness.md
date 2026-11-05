# NVML Coverage & Freshness

This operational check supports [G2-18](http://jwst-ws:3970/gittemu/task/G2-18) capture sizing. GPU monitoring timestamps are separate from the sensor acquisition, arrival and simulation clocks that determine causal dataset acceptance.

## Contents

- [Collection Coverage](#collection-coverage)
- [Driver Freshness](#driver-freshness)
- [Independent Limits](#independent-limits)
- [Admission & Verification](#admission--verification)
- [Policy Sensitivity](#policy-sensitivity)
- [Prospective Verification](#prospective-verification)
- [Independent Collection](#independent-collection)

## Collection Coverage

Report `collector_coverage` for the selected query cadence, leading and trailing coverage, minimum query count, unresolved boundary retries and retry deadlines. A successful collection verdict establishes that the required query coverage exists. The returned process measurement can still be unavailable or stale. Preserve process-monitor liveness and cleanup as separate checks.

## Driver Freshness

Report `driver_freshness` from the original selected driver response, before applying a collector deadline override. Keep unsuccessful API responses, absent process samples, clock discontinuities, stale timestamps and future timestamps explicit. Preserve each actual response and its bounded retry ancestry; repeated returned records remain queries of the driver buffer rather than evidence of independent measurements.

The [NVIDIA device-query documentation](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) describes process utilization from the preceding sampling period and uses the caller's timestamp to select retained samples. A zero cursor includes buffered samples. It does not request an immediate measurement. The [process sample structure](https://docs.nvidia.com/deploy/nvml-api/latest/api/structnvmlProcessUtilizationSample__t.html) identifies a CPU timestamp in microseconds. These descriptions provide no maximum process-record age or refresh deadline and do not specify the timestamp as the beginning or end of the utilization interval.

Treat the configured age requirement as a project monitoring policy. A successful API call, observed kernel execution or changing utilization value does not establish a fresh process measurement. The [device-wide utilization sampling period](https://docs.nvidia.com/deploy/nvml-api/latest/api/structnvmlUtilization__t.html) does not define a freshness guarantee for process records. The versioned process API likewise provides no documented replacement freshness guarantee.

## Independent Limits

Configure each prospective NVML policy independently before preparing the probe. Each limit defaults to the existing cadence multiplied by `G2_ACTIVITY_MAX_GAP_CADENCES`, whose inline default remains `2`. This legacy fallback preserves existing configurations; setting one explicit limit does not change the other two.

- **Coverage:** `G2_NVML_COLLECTOR_MAX_GAP_S` bounds leading, trailing and inter-query gaps. Minimum query counts and unresolved boundary retries remain required.
- **Freshness:** `G2_NVML_DRIVER_MAX_AGE_S` bounds the age of the driver response. Future timestamps, unsuccessful calls, missing process records and inconsistent clocks remain explicit refusals.
- **Retry completion:** `G2_NVML_RETRY_BUDGET_S` bounds retry completion relative to the previous fresh selected query, or the first query when no fresh query exists. It does not reset on each retry and does not change the collection coverage limit.

`G2_NVML_RETRY_INTERVAL_S` retains its measured inline default of `0.198615` seconds. It must fit within both the sampling cadence and retry budget; the independent limits must be finite and positive. Driver age need not equal the sampling gap or retry budget. The process-monitor stream keeps its separate legacy coverage diagnostic and `G2_NATIVE_PMON_STALL_S` liveness rule.

Probe preparation records concrete policy values in the submission environment, sizing and source identity. The sampler compares its resolved policy with prospective sizing before opening the driver reader and writes the frozen policy into its identity and receipt. Validation consumes that recorded policy; an explicit conflicting environment override is refused. New collections use `g2_nvml_bounded_attempts_v2` and bind the policy implementation hash. Older receipts require their original frozen verifier.

## Admission & Verification

Keep the default policy and retry selection unchanged while separating the controls. Production qualification still requires both independent verdicts and verifies their conjunction against aggregate and per-phase decisions. Increasing driver age alone cannot waive missing query coverage, a retry deadline or an unresolved phase-boundary retry. The receipt binds the classifier and policy implementations. Source checks continue to reject a changed verifier applied as though it produced an older native receipt.

Use `notebooks/g2_nvml_verdict_replay.py` for retained metadata verification. It runs each original verifier from its frozen source, compares the retained result, and applies the new classifier in a separate audit. Preserve every historical admission result and input byte. Replay verifies classification; a fresh unprofiled native run verifies integration. A prospective policy revision requires its own documented rationale and qualification before it can authorize a full trajectory.

Use `notebooks/g2_nvml_policy_replay.py` to verify default parity and separate diagnostic effects on original query histories. Set `G2_POLICY_REPO`, `G2_POLICY_INPUT`, `G2_POLICY_OUTPUT` and `G2_POLICY_MANIFEST_SHA256`; `G2_POLICY_RUN_MODE` defaults to `full`. The scheduled CPU metadata pass invokes the original frozen verifiers, compares retained statuses and retry cycles, and changes one limit at a time using evidence-derived diagnostic values. These comparisons never reconstruct alternate collection or requalify old runs. Native confirmation and new normal/fault proofs remain necessary before full-run source compatibility can accept a changed monitoring implementation.

## Policy Sensitivity

Use `notebooks/g2_nvml_policy_sensitivity.py` to compare candidate driver ages across every case in a hash-bound manifest. Set `G2_SENSITIVITY_REPO`, `G2_SENSITIVITY_INPUT`, `G2_SENSITIVITY_OUTPUT` and `G2_SENSITIVITY_MANIFEST_SHA256`; `G2_SENSITIVITY_RUN_MODE` defaults to `full`. The CPU metadata exception covers original-verifier subprocesses, hashes and scalar JSON/CSV records only. Keep all selected failed and profiled cases and identify their original source cohorts.

Use the pinned environment in `notebooks/g2_nvml_policy_sensitivity_requirements.txt`; retain the detected package versions in the executed notebook. Develop and execute from a personal checkout with a new personal run directory. Shared publications and the original native attempts remain read-only.

`G2_NVML_SENSITIVITY_AGES_S` accepts comma-separated diagnostic ages and defaults to `5`, reflecting the proposed comparison rather than a runtime policy. Include every original age limit and each observed maximum valid nonfuture steady selected age above its original limit as an exact run-level freshness transition. These data-derived transition points do not establish safe monitoring limits or form a continuous sample-age curve. `G2_NVML_SENSITIVITY_QUANTILE` defaults to `0.95` for reported counter summaries. The collector gap, retry budget, retry interval, raw responses and actual selection history remain fixed.

Inspect `sensitivity.csv`, `stale-episodes.csv`, `timestamp-plateaus.csv` and `rankings.csv` beside the receipt and executed notebook. Query-weighted counter summaries describe the stored responses; repeated driver timestamps are correlated, and a timestamp plateau can contain changing counter values. Observed spans and neighboring-query brackets are not physical GPU-stall durations. Preserve driver errors, future timestamps, absent processes, clock discontinuities and collector failures independently of age.

Compare observed throughput only within matching retained runtime, source, scientific, allocation and capture identities. A conditional age-only screen never qualifies an old measurement or bypasses full-run checks. Report `GPU_PREFLIGHT_LADDER_POINTS` and `GPU_PREFLIGHT_LADDER_FLAT_FRAC`, with their unchanged defaults, beside the retained throughput comparison. Singleton cohorts have no operating-point ranking. The report selects no age policy, changes no original verdict and authorizes no full submission; a justified prospective policy still requires fresh native normal/failure evidence and a qualifying ladder.

## Prospective Verification

Prepare separate normal and collector-failure attempts with `separate_arm_probe.py` and attach `prepare_sampler_intervention.py` only to the fresh failure attempt. Bind the candidate policy, original policy, mode and unchanged ladder flatness in `monitoring-candidate.json`, then include it and `verify_monitoring_candidate.py` in the prospective file inventory. Freeze explicit monitoring and diagnostic settings before generating the timed native harness. Preserve the original acquisition fidelity and prefix chosen from retained measurements.

Call `verify_monitoring_candidate.run(attempt, mode)` from the executed notebook after the normal arm measurement or expected collector-failure proof. The verifier requires matching sizing, submission, source and sampler identities, rechecks raw retry ancestry and exercises conflicting-policy refusals against the actual new receipt. Report any real selected readings between the original and candidate age limits, separately identifying those inside qualification windows. An absent boundary observation leaves that boundary unexercised even when policy binding succeeds.

The failure diagnostic verifies live collector ancestry, job, device and process identity before signalling, preserves intervention events, and resumes the same process during cleanup. Its short pause must remain below the fatal liveness window. The candidate verifier retains partial native file hashes and requires the timed callback trace to close with an interrupted boundary. This proves collector handling only after a real native run; preparation and syntax checks cannot establish that result.

Keep `monitoring-candidate-verification.json`, the executed notebook, exports and terminal accounting together. A successful verification receipt records coherent evidence, including any failed activity qualification. It does not admit a ladder, freeze a new production default, change historical verdicts or accept a full G2-18 trajectory.

## Independent Collection

Schedule direct NVML queries independently of process-monitor output. Preserve the one-second `G2_NATIVE_PROCESS_SAMPLE_S` cadence, real retry attempts and separate stream counts: `samples` counts process-monitor records and `nvml_samples` counts selected driver queries in the `independent_nvml_v1` layout. Delayed process-monitor output remains diagnostic evidence rather than preventing the next driver query. Unavailable process-memory readings remain explicit.

Freeze prospective coverage and freshness limits before collection. A requested ten-second policy is an operational allowance for counter age and collection gaps, not a sensor-timing budget or a driver refresh guarantee. Preserve the existing policy defaults, retry budget and original failed receipts. The owner checks the selected-query heartbeat after each arm's warmup and refuses an expired collector even if its process remains alive.

Attach `src/experiments/prepare_independent_sampler_probe.py --attempt <fresh-attempt> --mode normal` or `--mode fault` to a current-source separate-arm probe. The normal test pauses the actual owned process monitor after warmup and requires independent queries throughout the pause plus complete qualified capture. The fault test suspends the owned sampler and requires a live refusal with retained partial capture and cleanup. Record actual suspension duration, selected-query coverage, driver age and refusal latency; an unobserved driver-age boundary remains unexercised. Keep both executed notebooks and `independent-sampler-verification.json` receipts before making an operational qualification claim. These bounded tests alone do not admit a long trajectory or change historical evidence.

Use `notebooks/g2_independent_sampler_recovery.py` only for the exact recorded final verification refusal caused by equivalent numeric spellings in the prepared environment. Set `G2_INDEPENDENT_RECOVERY_REPO`, `G2_INDEPENDENT_RECOVERY_ATTEMPT`, `G2_INDEPENDENT_RECOVERY_ROOT` and a fresh `G2_INDEPENDENT_RECOVERY_OUTPUT`. This CPU metadata proof requires successful native scientific checks, the original failed scheduler state and notebook, complete unchanged input inventories and finite numeric equivalence. It preserves the failed notebook and raw captures, records a separate recovery job and repeats no GPU work. It refuses unrelated failures.

Run `notebooks/g2_independent_sampler_terminal.py` after both native diagnostics and the task acceptance audit terminate. Set the `G2_POLICY_TERMINAL_` parameters declared in its input cell and retain its prospective source manifest and SHA-256. Dependencies follow `g2_independent_sampler_terminal_requirements.txt`. The CPU proof checks terminal accounting, notebook parity, real interventions, current native source compatibility and the unchanged original monitoring refusal. This recovery-specific notebook requires an explicit normal-recovery receipt and preserves the original failed job alongside successful metadata recovery; the standalone pair verifier also accepts directly successful normal proofs. The resulting operational policy qualification admits no sizing ladder or full trajectory. The same notebook prepares the additive G2-18 delivery request without copying retained records or exporting PDFs.

The [terminal proof](/data/groups/benchmark/runs/g2_monitoring_review_8imstjxd/terminal/result/monitoring-pair.json) verifies independent collection, actual driver-age boundary observations and a live collector refusal. The [executed notebook](/data/groups/benchmark/runs/g2_monitoring_review_8imstjxd/terminal/evidence.ipynb) and [HTML](/data/groups/benchmark/runs/g2_monitoring_review_8imstjxd/terminal/evidence.html) retain its outputs. These are working operational records awaiting delivery, not sealed publication. Keep subsequent sizing tied to the verified policy and source, and preserve all prior failed receipts.
