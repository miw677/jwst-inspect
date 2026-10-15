# Qualification: the team's acceptance recipe as one command

`python -m launchers.run_qualify` runs the recipe the team used by hand for the Oct 4 sign-off, the Oct 6 baseline merge and the milestones D/E merge, on any checkout, under your own account, and compares the result with the baseline in `baseline.json`. Run it on the workstation from the package directory of the checkout you want to qualify, inside the Isaac Lab environment.

| Level | What runs | Time |
| --- | --- | --- |
| 1 | the package test suite on the CPU lane | 3 min |
| 2 | level 1 + Haibin's unified CLI driven as a member would, against this checkout (`--capabilities`, a dry run of a scripted headless flight, `--list`; `--cli-flight` adds a real flight the CLI submits itself) | + 1 min |
| 3 | levels 1–2 + the nine gate flights at the recorded bar (seed 50 and the seven drift seeds on both scenes), each compared byte for byte with the baseline, + one smoke per optional capability or alternative configuration (valves and the propellant ledger, comms delays with an injected abort, Clohessy-Wiltshire forces followed by the drift check, the `regions` survey mode, the Roman scene, the U2 handoff export, the valve vehicle with the propellant-saving deadbands, a close-up inspection scheduled at step 900) | + 40 min |
| 3 `--full` | + the 100-seed gate on both scenes on `batch`, submitted through a window of 16 unfinished jobs (the member QOS allows 24 submitted) | + 3 h |

```bash
source /data/shared/env/IsaacLab/env_isaaclab/bin/activate
cd <your clone>/autonomous/src/jwst_code
python -m launchers.run_qualify --level 3                 # the default
python -m launchers.run_qualify --level 3 --dry-run       # print every command, submit nothing
python -m launchers.run_qualify --level 1 --tree ~/other_clone --branch jcirone/topic
```

**How it flies.** Seed 50 on both scenes goes to `interactive` (one-hour requests there need no plan; the partition's default is 1 h, its maximum 8 h) and measures the wall and the process's own VRAM peak; those numbers write the plans (`plan_<scene>.json`, checked by `jwst-gpu-plan`) that the drift seeds carry onto `batch`. Smokes run on `interactive`. Every flight goes through the package's own `sbatch/run_batch.sbatch` with the gate environment (`CONTINUOUS=0`, `EPISODES=1`, `MAX_STEPS=8000`, abort at step 600 on the abort seeds, `survey_mode="directional"` except for the regions smoke); completion is read from `status.json`, never from an exit code.

**What green means.** Tests: zero failures. Flights: completed, 8,000 steps, zero events, coverage ≥ 0.95 and the gate applicable and green (abort seeds: the injected abort completed), and `telemetry.csv` and `episodes.csv` byte-identical to the baseline run of the same scene and seed. Smokes: completed, zero events, and the output records what the capability claims (a thruster model and propellant used; the delays in the manifest and a completed abort; the CW model in the manifest and the drift class met; `survey_mode` `regions` in the manifest, with coverage reported but not yet a bar; the Roman scene mode in the manifest; a U2 package, where the run's manifest points, that passes the receiver validator it ships, `tools/u2_native_validation.py`; a close-up whose hover and retreat both completed once, recorded in `episodes.csv`). The verdict is RED on any failure, INCOMPLETE when a job did not finish, GREEN otherwise; the exit code follows (0, 1, 2).

**Outputs.** `/data/scratch/<you>/qualify/<head>_<time>/`: `latest.json` (schema `g3-qualification-status-v1`), `summary.md`, `tests.log`, one directory per flight with the recorder's files, `plan_<scene>.json`, and `cli/`. Unless `--no-publish`, the small files are copied to `/data/groups/autonomous/runs/qualify/<head>/`, group-readable; telemetry stays in your scratch.

**The baseline.** `baseline.json` names the tag, the `main` commit, the evidence folder, and the SHA-256 of `telemetry.csv` and `episodes.csv` for every run of the 100-seed gate on that commit. A change that alters flight output on purpose shows up as "differs from the baseline"; the merge request then says why, and after it merges the pointer is replaced through a merge request of its own, generated with `qualify.baseline.build_pointer` from the new evidence folder.

**When you add a feature.** Three different places, depending on what the change does:

1. *Any change:* unit or integration tests beside the module in `tests/`, as every merge so far has done. That is where the feature's own behaviour is pinned; the qualification suite does not replace it.
2. *A new optional capability* (off by default, like the valve model or the comms delays): add one `Flight` to `recipe.SMOKES` with the flag that switches it on, and an entry in `recipe.SMOKE_EXPECTATIONS` saying what its output must record (a manifest field, a file, a completed abort). An alternative configuration of an existing path (a survey mode, a scene) takes the same shape with the `survey_mode` or `scene` field instead of a flag. The nine gate flights stay byte-identical because the default path did not move. Add a line to the index.
3. *An intended change to default flight behaviour* (a planner, a reward, a physics fix): the nine flights will report "differs from the baseline". That is the expected signal, not a failure of the change: the merge request says what changed and why, and after it merges a follow-up merge request replaces `baseline.json` with a pointer generated by `qualify.baseline.build_pointer` from a new published gate set. Until then, later branches compare against the old pointer and must say so.

A change to the recipe itself (seeds, smokes, bars) is a team decision recorded in `decisions.md`, and `tests/qualify/test_qualify.py` asserts the flight list, so update that test in the same change.

**Campaigns: measuring a capability at the gate's scale.** `python -m launchers.run_qualify --campaign valves` flies the gate's 100 seeds per scene with one capability switched on (`valves`, `delays`, `cw`, `regions`, `roman`, `propellant-saver`, `coasting`, `close-up`, `all-constraints-with-valves`; the table is `recipe.CAMPAIGNS`; a campaign may name its own reference folder, as the propellant saver names the plain valve campaign) and compares every metric with the reference runs named in `baseline.json` (`reference_runs`, the published full qualification whose runs are byte-identical to the baseline): coverage, time to 0.95, standoff error, closest approach, pointing, speed, path length, safety events, abort success, the fraction of nominal flights at the bar, and the propellant ledger where the capability records one. Differences are campaign minus reference, paired by scene and seed, with a 95 % bootstrap interval. A campaign is a measurement, not a gate: its verdict is MEASURED once every flight completed, whatever the numbers say; the gate's bar is shown per flight for information. Outputs go to `/data/groups/autonomous/runs/qualify/<head>_campaign-<name>/`. This is the "before and after" evidence the G3-04 protocol asks for, one command per constraint. To add a campaign, add one `Campaign` entry.

**Tests of the tool.** `tests/qualify/` runs the whole flow against a fake scheduler whose flights are real recorder outputs; nothing touches Slurm or Isaac.
