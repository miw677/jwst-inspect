# Target Swap Benchmark Protocol

We score the reuse claim on stored evidence: two executed target_build_v1 attempts, the swapped target and the JWST baseline, joined per the target comparison specification without recomputing any stage result.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

Given only a new target's raw NASA sources and a target config layer, the unchanged pipeline rebuilds a digital twin whose chain verdicts, geometry fidelity, scale, and rendered appearance hold to the same bars the JWST build met, so the pipeline is a telescope-agnostic instrument rather than a JWST program.

## 2. Conditions

- **Inputs:** two completed target_build_v1 attempt roots on the same source revision, the swap bound through `DT_ATTEMPT_ROOT` and the baseline through `DT_BASELINE_ATTEMPT_ROOT`.
- **Spec:** the metric plan in `analysis/specifications/target_comparison.md`; a side with an incomplete chain blocks the benchmark rather than scoring a partial comparison.

## 3. Metrics

- **Chain:** identical declared stage lists green on both sides, with the swapped gate's criterion verdicts matching the baseline's terminal pattern.
- **Geometry:** each rebuild's stored chamfer against its declared ceiling with per-tolerance F-scores and both-direction sample counts.
- **Scale:** every gating reference within tolerance or passing through a cited model deviation block, both sides.
- **Visual:** matched rig views of reference beside rebuild under the same exposure contract, mean absolute luma delta reported against the chain's own sampler noise floor.
- **Degradation:** every non-pass criterion on either chain names its blocker; a silent failure is a defect.

## 4. Acceptance

- BENCH-01 through BENCH-05 in the synthesis acceptance sheet, one per metric family above, all green.

## 5. Evidence

- The synthesis run under the swap attempt: `chain_verdicts.csv`, `gate_dimensions.csv`, `geometry_fidelity.csv`, `scale_validation_pair.csv`, `visual_pairs.csv`, `stage_degradation.csv`, `target_swap_findings.md`, and the figures with their sidecars.
