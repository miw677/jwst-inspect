# Qualification: the team's acceptance recipe as one command

`python -m launchers.run_qualify` runs the recipe the team used by hand for the Oct 4 sign-off, the Oct 6 baseline merge and the milestones D/E merge, on any checkout, under your own account, and compares the result with the baseline in `baseline.json`. Run it on the workstation from the package directory of the checkout you want to qualify, inside the Isaac Lab environment.

| Level | What runs | Time |
| --- | --- | --- |
| 1 | the package test suite on the CPU lane | 3 min |
| 2 | level 1 + Haibin's unified CLI driven as a member would, against this checkout (`--capabilities`, a dry run of a scripted headless flight, `--list`; `--cli-flight` adds a real flight the CLI submits itself) | + 1 min |
| 3 | levels 1–2 + the nine gate flights at the recorded bar (seed 50 and the seven drift seeds on both scenes), each compared byte for byte with the baseline, + one smoke per optional capability (valves and the propellant ledger, comms delays with an injected abort, Clohessy-Wiltshire forces followed by the drift check) | + 25 min |
| 3 `--full` | + the 100-seed gate on both scenes, in dependency lanes on `batch` | + 5 h |

```bash
source /data/shared/env/IsaacLab/env_isaaclab/bin/activate
cd <your clone>/autonomous/src/jwst_code
python -m launchers.run_qualify --level 3                 # the default
python -m launchers.run_qualify --level 3 --dry-run       # print every command, submit nothing
python -m launchers.run_qualify --level 1 --tree ~/other_clone --branch jcirone/topic
```

**How it flies.** Seed 50 on both scenes goes to `interactive` (exempt from the plan gate up to one hour) and measures the wall and the process's own VRAM peak; those numbers write the plans (`plan_<scene>.json`, checked by `jwst-gpu-plan`) that the drift seeds carry onto `batch`. Smokes run on `interactive`. Every flight goes through the package's own `sbatch/run_batch.sbatch` with the gate environment (`CONTINUOUS=0`, `EPISODES=1`, `MAX_STEPS=8000`, abort at step 600 on the abort seeds, `survey_mode="directional"`); completion is read from `status.json`, never from an exit code.

**What green means.** Tests: zero failures. Flights: completed, 8,000 steps, zero events, coverage ≥ 0.95 and the gate applicable and green (abort seeds: the injected abort completed), and `telemetry.csv` and `episodes.csv` byte-identical to the baseline run of the same scene and seed. Smokes: completed, zero events, and the output records what the capability claims (a thruster model and propellant used; the delays in the manifest and a completed abort; the CW model in the manifest and the drift class met). The verdict is RED on any failure, INCOMPLETE when a job did not finish, GREEN otherwise; the exit code follows (0, 1, 2).

**Outputs.** `/data/scratch/<you>/qualify/<head>_<time>/`: `latest.json` (schema `g3-qualification-status-v1`), `summary.md`, `tests.log`, one directory per flight with the recorder's files, `plan_<scene>.json`, and `cli/`. Unless `--no-publish`, the small files are copied to `/data/groups/autonomous/runs/qualify/<head>/`, group-readable; telemetry stays in your scratch.

**The baseline.** `baseline.json` names the tag, the `main` commit, the evidence folder, and the SHA-256 of `telemetry.csv` and `episodes.csv` for every run of the 100-seed gate on that commit. A change that alters flight output on purpose shows up as "differs from the baseline"; the merge request then says why, and after it merges the pointer is replaced through a merge request of its own, generated with `qualify.baseline.build_pointer` from the new evidence folder.

**Tests of the tool.** `tests/qualify/` runs the whole flow against a fake scheduler whose flights are real recorder outputs; nothing touches Slurm or Isaac.
