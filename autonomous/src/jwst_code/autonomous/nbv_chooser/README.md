# PPO viewpoint chooser (G3-07)

A learned policy that chooses the next Total NBV viewpoint, flown by the team's Scripted controller. It replaces one decision, `NBVPlanner.select_and_lock_goal`. Everything else is the team's code:

- approach, shell cruise and attitude;
- keep-out recovery, abort, retreat and return;
- the replanning triggers: arrival within 5°, a goal with no uncovered patches left, and the completed-survey patrol map.

The candidates and the eligibility mask are the Scripted planner's, so a chooser flight differs from a Scripted flight only in which eligible viewpoint comes next. This is the M3 sense of "a telemetry-driven model changes a permitted inspection action".

Controller name `ppo_nbv`; checkpoint = a bundle `chooser.pt`. Example:

```bash
CONTROLLER=ppo_nbv POLICY_CHECKPOINT=<bundle>/chooser.pt sbatch sbatch/run_batch.sbatch
```

Each flight writes `chooser_decisions.jsonl` beside its telemetry: every choice and the Scripted rule's choice for the same input.

## Tracks

| Track | Chooser inputs | Use |
| --- | --- | --- |
| `oracle` | truth direction from the task origin, the environment's coverage map | oracle-state result; cannot stand in for the sensor-driven result |
| `estimated` | a declared position estimate (bias 1.0 m, noise 0.3 m per axis, delay 0.5 s; 5× the plan's 0.20 m pose bar) and the chooser's own coverage belief built from it | estimated-state track; the flight controller stays truth-state Scripted, because the runtime has no estimated-state source yet (`OBSERVATION_SOURCE=truth` only) |

The estimated track's truth firewall is tested: with the estimate fixed, the choice ignores the supplied truth map (`tests/autonomous/nbv_chooser`). The estimate uses its own random stream, so scenario sampling is unchanged.

## How it is trained

The gate's coverage is the team's directional proxy:
- 256 Fibonacci patches;
- a patch counts when the inspector's direction from the target is within 40° of it;
- coverage is counted during HOLD/INSPECT/HOVER only.

So the survey can be modelled at the decision level without PhysX (`surrogate.py`). The model keeps the runtime's candidates, coverage rule, eligibility mask and replanning triggers, and flies the Scripted shell cruise with its timing:
- cruise 0.5 m/s;
- velocity gain 0.8 s⁻¹;
- thrust/mass acceleration limit;
- HOLD 4.9 s before INSPECT;
- 800 s surveys.

`calibration.py` replays recorded runtime flights. Over 5 Scripted gate flights (jwst 50–52, simple 50–51), the Scripted rule in the model:
- picks the same first 7–11 of 11 goals;
- reaches 0.95 coverage within −4.6 s to +8.7 s of the runtime (≤ 1.5 %).

The same tool replays a chooser bundle against a chooser flight.

PPO is semi-Markov: rewards between decisions are discounted per second, and GAE runs over decisions (`ppo.py`). Reward terms, each logged per update:
- 10 × the truth coverage gained;
- +2 once at 0.95.

Starts:
- `cloned`: behaviour cloning of the Scripted choice, then PPO;
- `random`: PPO from random initialisation.

Checkpoints carry the model with its input normalization, the optimizer and every random stream. A killed run resumed from `checkpoints/latest.pt` continues update for update as the uninterrupted run would (`sbatch/drill_nbv_chooser.sh`, and a unit test). Slurm may preempt jobs on the CPU lane, and a requeued job resumes the same way.

Selection rule, predeclared: `best.pt` is the lowest mean time to 0.95 on 512 development surveys (seed 900000), evaluated every 10 updates. The gate's scenario seeds 50–149 are never used in training or selection.

## Commands

All commands run from `autonomous/src/jwst_code` with the Isaac Lab environment.

```bash
# one run (CPU lane, resumable: resubmit the same root)
sbatch sbatch/train_nbv_chooser.sbatch <root> --seed 0 --track oracle --start random --iterations 300
# many runs in one allocation: one line per run, "<root> <train options>"
sbatch -c 14 --mem=24G sbatch/train_nbv_chooser_matrix.sbatch <matrix.txt>
python -m launchers.run_nbv_chooser status --root <root>
# reward-exploitation probes and robustness (CPU)
python -m launchers.run_nbv_chooser exploit --checkpoint <root>/checkpoints/best.pt --out probes.json
# freeze: checkpoints, bundles, model cards, cloned-vs-random table, REPRODUCE.json, MANIFEST.sha256
python -m autonomous.nbv_chooser.freeze --out <folder> <root> [...]
# gate: seeds 50-149, 20 per training seed, injected abort on 54, 59, ..., 149; the driver keeps WINDOW flights
# of this set queued, within the member QOS submit cap, and resumes where it stopped
GATE_ROOT=<dir> SCENE=jwst LABEL=oracle WINDOW=2 BUNDLES=<b0>:<b1>:<b2>:<b3>:<b4> sbatch sbatch/gate_nbv_chooser_driver.sh
python -m autonomous.nbv_chooser.gate_report --gate <dir> --scene jwst --label oracle
# kill/resume drill
bash sbatch/drill_nbv_chooser.sh <dir>
```

Measured costs on the workstation:
- a gate flight takes about 100 s of wall on 1 shard (peak VRAM 0.7 GB, peak RSS 2.1 GB);
- a 300-update training run takes about 50 min on one CPU thread.

`gate_report` applies the learned-policy floors (alignment 5.3): coverage at least 90 % of the matched Scripted flight, zero keep-out or contact entries, and 100 % correct abort. The reference is the baseline-of-record gate. It lists failed seeds, and reports paired time-to-0.95 and coverage differences with a hierarchical bootstrap (training seed, then scenario) of 2,000 resamples.

## Limits

- Coverage is the directional proxy, not image-qualified useful coverage.
- The estimated track uses a declared stand-in for a pose estimate, not a perception output.
- The chooser was trained for the gate envelope (800 s, 0.5 m/s cruise, 25–27.4 m stand-off). `exploit` reports robustness outside it.
