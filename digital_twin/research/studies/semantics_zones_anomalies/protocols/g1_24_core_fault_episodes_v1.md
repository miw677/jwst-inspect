# G1-24 Core Fault Episodes V1

## Question
Can the current G1-24 v2 temporal families be replayed as the frozen, full-mode JWST episode set with a matched healthy no-fault control for every episode?

## Inputs
Use the v2 JWST fault registry, the sealed retained JWST encounter, the G1-23 inspector measurement specification and an accessible EGM96 input directory supplied as `DT_FAULT_GRAVITY_SOURCE`. The gravity metadata is reconstructed only by normalizing its source-path field; both metadata and coefficient hashes must match the retained checkpoint pins before they are staged in the new attempt. This experiment runs the current episode generator under a new core-specific attempt identity. The retracted G1-24 fault-episodes v1 attempts and their outputs are not inputs or evidence.

## Run
Allocate with `tools/allocate_attempt.py --study semantics_zones_anomalies --experiment g1_24_core_fault_episodes_v1`, request a Slurm GPU allocation, set `DT_FAULT_GRAVITY_SOURCE` to the matching model directory, and execute the percent-format episode notebook in full mode with `DT_FAULT_TARGETS=jwst`. The generator records full/test mode, registry digests, attempt identity and Slurm job in `outputs/run_metadata.json`; each commanded fault is also written as event-level supervision truth, including measurement-only attitude faults.

## Measures and gates
- Healthy replay must pass its retained-encounter guard.
- Generate the frozen 100 episodes per family and severity at the 1,800-second horizon.
- Preserve each seeded command, event-level truth, inertial and state Parquet stream, healthy control, channel statistics and detection summary. Measurement-only attitude truth retains normal scenario events from its matched control and appends the injected fault; controls must not contain another injected fault.
- The core-pack assembler independently verifies every indexed path and stream digest before packaging.

## Completion
A successful full-mode attempt with its manifest and proof exports is the evidence for this experiment. Pilot-only thermal coupling is excluded until its validation is complete.
