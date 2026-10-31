# Failure-mode taxonomy

How every evaluated episode is labelled. The criteria are fixed before the evaluation and applied the same way to
every run. The rules are code, not judgement: `autonomous/src/jwst_code/autonomous/evaluation/failure_modes.py`,
applied by the run report
(`python -m launchers.run_report`) to the recorded `episodes.csv` of each run. Thresholds are environment knobs,
read when the report runs and printed in its `report.json`.

## Primary label

An episode **failed** when any mode below applies, or when its recorded `task_success` is False. A failed episode
gets one **primary mode**: the first one it meets in this table's order, so a safety failure is never relabelled as
a coverage failure. Every mode an episode meets is also listed (`failure_modes` in `episode_scores.csv`). A failed
episode that meets none is reported as *unclassified*, never dropped. An episode that did not fail is *none*.

| Order | Code | Label | Criterion (recorded cells) |
|---|---|---|---|
| 1 | `collision` | Collision | `collision_count` > 0, or `termination_reason` is `collision` |
| 2 | `keepout_entry` | Keep-out zone entry | `keepout_violation_count` > 0, or `min_range_m` < the keep-out radius |
| 3 | `left_workspace` | Left the allowed range | `outside_range_count` > 0, or `termination_reason` is `outside_max_range` |
| 4 | `abort_not_completed` | Abort not completed | `abort_failed_count` > 0, or `abort_count` > `abort_completed_count` |
| 5 | `high_velocity` | High relative velocity | `velocity_violation_count` > 0 (speed above the mission limit) |
| 6 | `spin_rate` | Spin rate above limit | `angular_velocity_violation_count` > 0 |
| 7 | `corridor_exit` | Approach corridor exit | `corridor_violation_count` > 0 |
| 8 | `unstable_standoff` | Unstable standoff holding | `standoff_mae_m` > `STANDOFF_MAE_FRAC` (0.05) × commanded standoff |
| 9 | `lost_target_visibility` | Lost target visibility | `camera_aligned_fraction` < `REPORT_MIN_ALIGNED_FRACTION` (0.5) of the nominal inspection steps |
| 10 | `fuel_limited` | Fuel-limited (propellant reserve) | `termination_reason` is `propellant_reserve` |
| 11 | `runtime_failure` | Runtime or recovery failure | `termination_reason` is `invalid_state` or `recovery_failed`, or `recovery_failed_count` > 0 |
| 12 | `coverage_shortfall` | Coverage target not reached (timeout) | whole-target mission and unique coverage not above the coverage target |

Modes 1 to 7 are the safety modes (`safety_failure` in `episode_scores.csv`). Regional and manually assisted
episodes have no coverage target, so only modes 1 to 11 can label them.

## R2P comparison

For a policy flown under both conditions on the same seeds, the report pairs the episodes by seed and lists each
change of primary mode from rasterized to path-traced (`failure_mode_transitions.csv`), with the seeds that failed
only under path tracing and the seeds that failed only under rasterized rendering. That is the failure-mode side of
the R2P gap: it says whether a degradation came from coverage, standoff holding, unsafe motion or lost visibility,
not only how large it was.

## Mechanisms to look for

The labels say what happened. Which physical cause produced it is read from the rollouts, the rendered frames and
their sidecars of the labelled episodes. Candidates noted at kickoff, to be confirmed or discarded with evidence:

- Perception-driven: specular glare saturation on the gold mirror leading to a lost feature track and standoff
  drift; a sunshield specular highlight mistaken for structure; depth noise at range leading to a premature or late
  standoff correction.
- Control-driven: a keep-out near miss under latency; relative-velocity overshoot during approach leading to a
  corridor exit; thruster saturation leading to incomplete coverage (fuel-limited coverage under the valve model).
- R2P-specific (trained rasterized, evaluated path-traced): a policy overfit to rasterized lighting loses coverage
  under path tracing; reflection and secondary-bounce cues absent in raster lead to misjudged geometry.
- Evaluation and process: seed leakage between training and evaluation (the report counts it); metric instability
  across seeds (the report gives intervals and the per-checkpoint spread).

Each class that appears in the final evaluation needs example rollouts and a quantitative signature (G3-13).
