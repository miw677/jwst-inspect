# G1-24 Fault Episodes Protocol V1

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Handoff](#6-handoff)

## 1. Hypothesis

A retained survey encounter replayed from its own checkpoints and interval environments reproduces the retained states exactly while the fault hook is inactive, so a paired healthy and faulted episode differs only by the commanded fault. The same replay runs on the JWST and Roman encounters with configuration alone, and each temporal family is either seen in an allowlisted inspector channel or reported as unobservable through those channels.

## 2. Conditions

- **Inputs:** each target's fault registry, which freezes the episodes per family and band and the horizon; the G1-23 measurement specification for sensor rates and noise; one retained encounter per target.
- **Guard:** before any episode, the healthy replay and two inactive fault windows reproduce a run of retained intervals with zero difference and bit-identical step histories.
- **Episodes:** each target draws seeded distinct survey starts whose next horizon stays inside one running survey. Every episode id has one healthy control shared by every family and band drawn on it.
- **Commands:** `src/programs/fault_inject.py command` writes every temporal command with the project seed plus the episode id. Thrust and power faults change the dynamics through the encounter hook inside their window; attitude-estimate faults change only the measurement, so they are applied to the healthy truth when the channels are sampled.
- **Truth tables:** each simulated unit writes its step-rate inertial truth at the inertial unit's rate and its attitude, relative state and resources at the attitude-estimate rate, as lossless parquet, beside a record of its window, events and kernels.
- **Channels:** the inertial and attitude-estimate streams are drawn from the G1-23 noise models. The faulted stream and an independent healthy draw are compared inside the fault window; two healthy draws over the same window give the null.
- **Execution:** one Slurm job runs the percent-format notebook built with `jwst-nb`; the notebook launches single-threaded replay workers inside the allocation at the worker count chosen from the measured ladder.

## 3. Metrics

- **Guard:** largest absolute difference from the retained states and bit identity of inactive windows, per target.
- **Statistic:** the mean squared difference between faulted and healthy streams inside the window in units of the summed noise variance, about one under the null; the inertial statistic removes the pre-onset mean difference so independent per-episode biases do not count.
- **Detection:** a faulted unit is detected in a channel when its statistic exceeds the configured quantile of that cell's null statistics. Battery housekeeping is deterministic and reported as the largest energy or load difference.
- **Coverage:** units completed, units identical to their healthy control and the commanded nozzle's duty inside the window for thrust faults.

## 4. Acceptance

- The guard passes on both targets.
- Every planned unit completes with a record and both truth tables; no unit ends outside a running survey without the event recorded.
- Every cell carries the frozen number of episodes.
- The detection summary names, for each family, band and channel, the detected fraction and its null false-alarm rate.

## 5. Evidence

- **Attempt:** allocate with `tools/allocate_attempt.py --study semantics_zones_anomalies --experiment g1_24_fault_episodes_v1`; the Roman encounter is copied into the attempt inputs so it is sealed with the attempt.
- **Proof:** the executed notebook with its HTML and PDF exports, guard reports, the episode index, channel statistics, detection summary and figure sidecars, sealed under `records/runs/semantics_zones_anomalies/`.

## 6. Handoff

The G1-24 pack notebook publishes the commands, truth tables, episode index and channel statistics. Group 3 applies the same commands in its runtime and can check its own episodes against these references.
