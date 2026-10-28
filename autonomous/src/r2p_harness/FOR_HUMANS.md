# G3-08 R2P Harness For Humans

A short tour of this folder for a person, not a machine. The full contract is `README.md`; the design is `docs/g3_08_r2p_paired_harness.md`. Card: G3-08 in the project alignment document.

## Contents

- [1. The Question](#1-the-question)
- [2. Words We Use](#2-words-we-use)
- [3. One Run, Start To Finish](#3-one-run-start-to-finish)
- [4. What Each File Does](#4-what-each-file-does)
- [5. Where The Outputs Go](#5-where-the-outputs-go)
- [6. The Ten Checks](#6-the-ten-checks)
- [7. What We Learned So Far](#7-what-we-learned-so-far)
- [8. How It Got Here](#8-how-it-got-here)
- [9. Known Gaps](#9-known-gaps)

## 1. The Question

Policies are usually trained on fast, approximate images and would meet physically accurate images in a more realistic test. R2P asks how much worse a policy does when its camera images change from the first kind to the second, with everything else held fixed. Here the fast images are "RT", the RTX Real-Time mode, and the accurate ones are "PT", RTX path tracing. Plainly: the arm labelled `rasterized` renders with the RTX real-time mode, recorded in every frame as `RealTimePathTracing`. Group 1 measured on Isaac Sim 6.1.0 that none of the RTX modes rasterizes what the camera sees; they all cast rays, and the two lanes that truly rasterize are Hydra Storm and nvdiffrast, both outside Kit's RTX renderer (their finding, claims C-10 and C-11). Our base runs Isaac Sim 6.0.1, and we have not checked that version ourselves. So every result names the backend token beside the protocol's label `rasterized` and cites Group 1's finding as theirs, on 6.1.0.

This harness is the measuring instrument. It flies the same mission twice with the same seeds. At every capture step each flight freezes and takes one RT and one PT picture of the same moment. The harness records everything and checks that the two flights match in everything that should not change. Today no policy looks at images, so both flights are identical and the arm name only says which pictures a future visual policy would use.

The harness does not fly anything itself. It drives the team's flight package `autonomous/src/jwst_code` (built on Isaac Sim and Isaac Lab; Haibin owns the flight core, and Gwen added the delay, published-thruster and orbital-motion flags) as an external program, the same way a member would launch it, and reads what it writes.

## 2. Words We Use

- **Base:** the flight package the harness drives, `autonomous/src/jwst_code` by default.
- **Pair:** one scenario flown twice with the same seed. Its id is a hash of the scenario settings, the policy and the pair index, so the same settings always give the same pair ids.
- **Seed:** the number that sets a flight's starting distance, speed and direction. Each pair's seeds come from a hash of the project seed (50) and the pair id, folded into a range: from `R2P_SEED_MIN` (0 unless set) to `R2P_SEED_MAX` (2147483647 unless set). Changing either end of the range changes the scenario, so the pair ids and every seed change too; leaving both alone keeps every earlier pair id and seed.
- **Held-out seeds:** seeds no development flight has used, so a result on them is a fair test (G3-12). Development (R01, G01) stays at or below 1073741823; G3-12 sets `R2P_SEED_MIN=1073741824` and also checks its seeds against the list of seeds earlier attempts really flew, because some development runs at the default range already used seeds above 1073741823 (D-jwei-083).
- **Arm:** one of the two flights of a pair, named `rasterized` or `path_traced` after the pictures a future visual policy would see. Both flights take both kinds of picture.
- **Attempt:** one planned batch of pairs, with its own folder of outputs.
- **Closed loop:** the policy flies and reacts as it goes, so a visual policy may act differently on the two arms and the flights may drift apart.
- **Null control:** a closed-loop pair flown by a policy that does not look at images (today the scripted baseline). Both arms must produce byte-identical telemetry. If they do not, something other than the pictures is leaking into the comparison.
- **Replay:** the capture steps of one flight, where both renderers photographed the same frozen state, so a perception model can be scored on identical inputs.
- **Capture:** every `R2P_CAPTURE_EVERY` steps (100 by default) the base freezes physics and takes one RT and one PT picture of the same view.

## 3. One Run, Start To Finish

Run from `autonomous/src` with the Isaac Lab interpreter `/data/shared/env/IsaacLab/env_isaaclab/bin/python`.

1. **`python -m r2p_harness.cli doctor`** (seconds, no GPU): asks the base what it offers and checks it against everything the harness relies on. Run this first whenever the base code changes; it names each mismatch.
2. **`python -m r2p_harness.cli plan --scenario jwst_nominal --pairs 3`** (seconds, no GPU): derives pairs and seeds, builds every arm's launch command, and has the base's own validator approve each command before any GPU time is spent. It writes the attempt folder and prints its path.
3. **`srun -p interactive --gres=shard:6 --cpus-per-task=8 --mem=32G --time=03:00:00 bash ../sbatch/r2p_pairs.sbatch <attempt>`**: flies every arm, one after another by default, closes each flight's session when it is done, then collects and checks the outputs. The job takes the launch mode, the number of workers and the other launch settings from the plan, not from your shell, and refuses to run if your shell sets one of them to something else. The check of the scheduler's accounting stays provisional until the next step. For a long attempt, set `R2P_COLLECT_IN_JOB=0` when you submit the job: it then ends right after the flights and prints the collect and receipt commands instead of collecting, because collecting uses no GPU and a job that holds GPU slices for an hour without using them is cancelled (job 27570 was, 3581 s into its collect). Submit those two commands as a job on the `cpu` partition that waits for the GPU job (`--dependency=afterany:<job>`); `README.md` section 9 shows both submissions.
4. **`python -m r2p_harness.cli receipt --attempt <attempt>`**: after the job ends, adds the scheduler's accounting and gives the final verdict. With `R2P_COLLECT_IN_JOB=0` the `cpu` job runs it right after the collect.
5. **`srun -p interactive --gres=shard:3 --cpus-per-task=10 --mem=32G --time=01:00:00 bash ../sbatch/r2p_perception.sbatch <attempt>`** (optional, for the perception pilot): runs Group 2's frozen segmentation model on both pictures of every capture step, and writes how much the rasterized and path-traced predictions agree. It picks up where it stopped if it is interrupted, and writes nothing citable if the GPU memory counters show a fault.
6. **Gated dwell (version 1.4):** `cli gate-calibrate` fixes the threshold from a scored scripted run flown under the same conditions with other seeds (a run under other conditions needs `R2P_GATE_ALLOW_CROSS_CONDITION=1`); `cli plan --policy scripted_gated_dwell` with `R2P_GATE_CALIBRATION` set plans the treatment, and `R2P_GATE_ENFORCE=0` or `R2P_GATE_STREAMS=rasterized` or `path_traced` plan the shadow and the two same-picture runs; after flying and scoring them, `cli validate` and `cli gate-report` give the verdict and the comparison (`README.md` section 9).

For a held-out run (G3-12), first write the list of seeds development already flew, then plan above the development range against it: `cli seed-registry --scan /data/scratch/$USER/jwst_output/r2p_harness --out <folder>/flown_seeds.csv`, then `R2P_SEED_MIN=1073741824 R2P_SEED_EXCLUDE_FILE=<folder>/flown_seeds.csv cli plan ...`. Writing the list stops, and writes nothing, if it cannot open a folder or use a plan it finds, so the list never has a silent hole; it also counts flight records someone moved out of their attempt folder, and the seed a flight record itself names when that differs from its plan. The plan stops and names the seed if any of its seeds is on the list, and otherwise keeps a copy of the list and of its description (which folders were read, when, by which harness commit) beside `plan.json`, so anyone can check later what it was compared with. The plan checks the list only when it is made, and the attempts of one held-out lane fly the same seeds, so write the list once, plan every attempt of the lane against it, and only then fly them (`README.md` sections 3 and 5).

Every limit is an environment knob with a default (`R2P_MAX_STEPS`, `R2P_CAPTURE_EVERY`, `R2P_SURVEY_MODE`, `R2P_LAUNCH_MODE`, `R2P_ARM_WORKERS` and the rest); `README.md` section 3 lists them all. Knobs that change how a flight is launched are set when you plan, because the plan is what the base checked.

## 4. What Each File Does

- **`cli.py`:** the commands above: doctor, plan, run, collect, receipt, validate, seed-registry.
- **`base.py`:** what the harness knows about the base: which modules and flags to use, where outputs land, which columns mean what, how to close a session. Each fact carries the file and line it came from. A few file-format constants live next to their only reader (`records.py`, `divergence.py`, `streams.py`, `identity.py`), also with their source lines.
- **`base_probe.py`:** runs inside the base's own Python, without starting Isaac Sim, and reports what the base really offers: flags, columns, pins, scenes, seed range, and its validator's verdict on each planned command.
- **`pairs.py`:** turns the knobs into a plan of pairs and arms and writes or reads `plan.json`.
- **`streams.py`:** derives pair ids and seeds; the same inputs always give the same seeds, and seeds stay inside `[R2P_SEED_MIN, R2P_SEED_MAX]`, which must lie inside the range the base accepts.
- **`seed_registry.py`:** lists every seed the attempts under some folders already flew (a pair counts once any of its arms left a receipt or a launch record, inside its attempt folder or moved out of it), refuses to write that list when it could not read everything, and stops a plan whose seeds are on that list.
- **`arms.py`:** launches one arm, watches it on a stall window, closes its session, reads the GPU memory counters before and after, and accepts the arm only if the launcher exited 0, memory stayed clean and its outputs pass every check. A clean exit alone is never enough. It also decides which worker flies which arm and takes the launch settings from the plan.
- **`identity.py`:** hashes everything that can change a run: the base code, the scene and its layers, the inspector vehicle, the Group 2 capture code, renderer settings.
- **`records.py`:** turns an arm's raw outputs into step, episode and frame rows.
- **`divergence.py`:** compares the two arms of a pair row by row and picture by picture, and says where they first differ.
- **`validate.py`:** the ten checks of section 6.
- **`export.py`:** writes the exports atomically with a sha256 manifest.
- **`schema.py`** and **`schemas/r2p_v2.json`:** the exact shape of every exported table and document.
- **`slurm.py`:** reads the allocation, samples the GPU (with the ECC counters in every sample), reads and judges the ECC counters, fetches accounting.
- **`knobs.py`:** reads every limit from the environment and prints the value it used.
- **`decisions.md`:** the harness decisions, one line each.
- **`tests/`:** run against the real base and real run outputs; nothing fakes Isaac Sim or the scheduler.
- **`perception.py`:** the perception pilot. It finds the two pictures of every capture step, runs a frozen segmentation model on them on the GPU through Group 2's own loading and preprocessing code, and compares the two predicted masks. It saves each finished step in a journal so a stopped run resumes, and it reads the GPU memory counters before and after. Nothing in the ten checks reads its output.
- **`../../sbatch/r2p_pairs.sbatch`:** the job script that runs inside the allocation.
- **`../../sbatch/r2p_perception.sbatch`:** the job script for the perception pilot.

## 5. Where The Outputs Go

Attempts go under `R2P_RUN_ROOT`, by default your own scratch `jwst_output/r2p_harness/`, in folders named `r2p_<UTC time>_<hex>`. Inside one attempt:

- **`plan.json`, `base_profile.json`, `base_tree.json`:** what was planned and the exact base it was planned against.
- **`identity.json`:** the hashes of section 4.
- **`job/`:** what the Slurm job saw (allocation, GPU samples, sizing, probe), plus `sacct.json`, the scheduler accounting that `cli receipt` adds after the job ends.
- **`pairs/<pair>/<arm>/`:** each flight's launch command, log, receipt, and the base's own outputs under `run/` (telemetry, episode table, pictures).
- **`exports/`:** the tables other tasks read (`pair_manifest`, `step_records`, `episode_records`, `frame_records`, `divergence`, `frame_divergence`, `seed_records`, `identity_records`), `run_receipt.json`, `validation_report.json` and a sha256 manifest.
- **`perception/<model>/`:** the perception pilot's tables in `tables/` (one row per picture, per capture step and per mission) with its sidecar, and its working files (journal, predicted masks, GPU samples). It is kept out of `exports/`, so the attempt's sealed package never changes because of it. The two missions of a pair fly the same flight, so the pair, not the mission, is what a statistic should count.

## 6. The Ten Checks

- **`matching_start`:** both arms start from the same state with the same seeds and conditions.
- **`modes_distinguishable`:** closed-loop and replay rows are kept apart.
- **`divergence_trace`:** each pair says whether and where its arms diverged.
- **`null_control`:** for a policy that does not see images, the two arms' telemetry is identical.
- **`truth_firewall`:** shows that a policy using pictures saw no ground truth through them. It reads "not applicable" for the scripted baseline, which flies on state by design. For the gated dwell of version 1.4 it runs six checks from the saved files alone: the right model and code flew (F1), no label file or truth path was reachable (F2), every decision read the very picture the arm archived (F3), every decision can be recomputed from its recorded pixel counts (F4), the inputs the wrapper recorded agree with the flight's own phase, decisions and commands (F5), and Group 2's scorer run again offline gives the same masks (F6, "not run" until that scoring exists). That the gate was the only thing that changed a command is checked by `cli gate-report`, which compares every gated arm with the same arm flown without the gate up to the first moment the gate acted, and then every two runs of the same seeds over the whole flight: their records must be identical exactly when the gate acted the same way, and otherwise first differ right after the gate first acted differently.
- **`clean_headless_export`:** every arm was accepted and the Slurm job completed.
- **`clean_memory`:** the GPU's error-correcting memory counters (ECC) were read before and after every arm and around the whole run, ECC was on, and no uncorrectable error or pending or failed memory repair showed up. A run without these readings cannot claim clean memory. This is its own check so the G3-09 campaign tool, which re-flies a cell whose only failure is the Slurm job's accounting, never mistakes a memory fault for an accounting hiccup.
- **`frame_pairing`:** every capture step has both an RT and a PT picture of the same frozen state.
- **`schema_valid`:** every export has the declared shape.
- **`inputs_pinned`:** every pinned input matches its hash, the scene traces to its published version, and every arm flew the planned base, survey mode, conditions and optional-feature settings.

## 7. What We Learned So Far

The numbers live in the attempts' `exports/` and in the merge requests that delivered each version.

- **The flights are deterministic.** The same pair gives byte-identical telemetry in both arms, across Slurm jobs, and across the GitTemu and GitLab copies of the base. Only the older base code v1 flew gave different telemetry.
- **RT and PT never give the same picture** of the same state.
- **Neither renderer gives the same picture twice.** RT repeats differ only a little; PT repeats sometimes differ a lot. We ask for 128 samples per pixel, but by default the capture waits for a number of frames, not a number of samples, so an image-level R2P gap has to be read against this PT noise floor. It shows inside one job too: a PT picture more than 1.25 times as bright as the RT picture of the same moment came up at 40 of 288 steps in the one-worker ladder job 26539, 11 of 288 with two workers (26555) and 2 of 288 with three (26567), counted from the PNGs by `d6_counts.py` (`/data/groups/autonomous/runs/g3-08_v13_ladder_d6_collect_bfc39d2/d6/`). The two other one-worker attempts show 57 of 288 and 17 of 144, so the rate fell as more workers flew at once: it depends on how the run was flown, not only on chance. The base can now wait until the renderer reports all samples of each PT picture done (`capture.pt_wait` `converged`), and every PT picture of the J3 pilot recorded the 128 asked for, yet in its run without the gate 169 of 288 PT pictures were still more than 1.25 times as bright as their RT partner and every PT picture was brighter; a short test flight earlier that day had shown none of 24, which was too small to show the problem gone. J3 also changed the exposure settings (`production_v1`) at the same time, so its share cannot be compared with the earlier runs'. The cause is still open (the exposure calibration, the denoiser, the renderer, or what the reported sample count really measures), and it can sway any comparison of the two renderers. Pictures we compare must come from runs flown with the same worker count, capture timing and waiting rule, or these are recorded as factors of the comparison.
- **Pictures need a visual Kit launch today.** The base's capture code renders through a Kit viewport and switches capture off for a launch without one. Since version 1.3 the default is `--viz kit` with no stream, which uses no network port and gave byte-identical telemetry to the streamed launch (`--livestream 2 --viz kit`) on the same code. `plan` refuses a plain headless launch because the base would fly without taking pictures. Headless capture needs a change to that capture code.
- **One arm takes minutes** at full settings (2400 steps, 24 captures at 2464x2056) and about 9.2 to 9.5 GB of GPU memory. Two arms can now be started at once (`R2P_ARM_WORKERS=2`), In the first try (job 26431) the second Kit process waited until the first had finished, so the two flights did not overlap and the pair took longer than two arms in a row; in the next three tries (jobs 26433, 26437 and 26444) both arms took pictures at the same time. Nobody knows yet why the first try waited. With separate Kit caches, the default, the harness allows a second worker for any arm length, because both runs with separate caches (jobs 26460 and 26469) took pictures at the same time; if the wait ever comes back, the waiting arm is stopped as stuck, and a rerun flies it again once its half-written run folder is moved aside. With one shared cache the harness still refuses a second worker whenever such a wait would outlast the stall window (8000-step arms are refused; 2400-step arms are not). The wait has not come back in any of the eight jobs with two or three workers since (26433, 26437, 26444, 26460, 26469, 26555, 26567, 26804). A worker ladder on October 26 flew the same three 2400-step pairs with 1, 2 and 3 workers (jobs 26539, 26555, 26567) and accepted 9.164, 10.998 and 12.580 arms per hour, but other members' jobs shared the card throughout, more of it at 2 and 3 workers (one of them started during the last arm of the 1-worker point), so these are uncontrolled numbers, neither a clean measurement nor a bound (README section 12).

## 8. How It Got Here

Proof folders are named in UTC, so a run flown in the evening Pacific time carries the next day's date.

- **v1 (October 4):** the first harness, run on the GitLab base of that day (GitTemu request 157). Job 10435 flew both arms, but Slurm marked the job FAILED, so one check failed; the repeat, job 10451 (`r2p_20261004T204910Z_f57f67f2`), passed all nine checks.
- **v1.1 (October 6):** we moved to the copy of `jwst_code` inside the GitTemu monorepo. That code had changed a lot, and v1 stopped on it before flying anything (job 11099). v1.1 gathers base knowledge into `base.py`, asks the base at plan time instead of assuming, closes the streamed session the base leaves open after a flight, fixes a seed range bug, and reads tables by column name. It flew the base's default regional survey (job 11211, `r2p_20261006T101406Z_e7b94615`).
- **v1.3 (October 25):** the plan now decides how arms are launched and the job follows it (a job that defaulted to the streamed launch had refused a plan made for `--viz kit`, job 26421); `--viz kit` is the default (job 26422 passed all nine checks); several workers can fly arms at once; the GPU's ECC memory counters are recorded and checked; and twelve optional base features that change the pictures or the flight (delivery option, close-up, regional history, coasting and others) are held off unless you ask for one through `R2P_CONFIG_SET`. The default scenario keeps its digest and pair ids. Job 26431 flew the first two-worker attempt: both arms accepted, all checks passed, memory clean, no overlap. After review: the memory verdict became a tenth check, `clean_memory`; a run stops before launching on a card whose memory state rules it out; Ctrl-C now ends every worker's Kit process cleanly (jobs 26443 and 26444); and job 26433 flew two 2400-step arms at the same time and passed all ten checks.
- **v1.4 (October 27):** the first policy that acts on a picture, `scripted_gated_dwell`. Each arm still flies the scripted inspection on true state, but at every capture Group 2's frozen segmentation model reads the arm's own picture inside the flight, and when the picture shows enough of the telescope's supported parts the craft pauses its sweep until the next capture. The two arms read different renderers' pictures, so a renderer-dependent decision changes the commands and the flights part; the checks then show where and why. The threshold comes from an earlier scripted run with other seeds. A shadow run (decisions logged, never used) and two same-picture runs measure how much of that comes from noise between processes. It has flown twice on the GPU: the shadow run J2 (`r2p_20261027T182657Z_ca72d709`), whose arms flew byte for byte like the run without the gate, and the pilot J3 (the run without the gate, the shadow, the gated run and the two same-picture runs, three pairs each, Slurm jobs 27465, 27490, 27528, 27547 and 27556), every attempt passing all its checks.
- **v1.2 (October 6, evening):** moved to Gwen's GitLab repository, the team's repository of record. Pins `survey_mode` to `directional` like the team's gate, and pins the delay, published-thruster and orbital-motion flags at off, with a knob each (`R2P_OBSERVATION_DELAY_STEPS`, `R2P_COMMAND_DELAY_STEPS`, `R2P_PUBLISHED_THRUSTERS`, `R2P_RELATIVE_MOTION`). The checks now also work when an attempt is re-read from another checkout (job 11890, `r2p_20261007T030114Z_180717eb`, GitLab merge request 7). On our three pairs the survey pin changed nothing: within 2400 steps coverage never reaches the point where the regional survey takes over, so the v1.1 and v1.2 telemetry is byte-identical.

## 9. Known Gaps

- **Only an oracle visual policy:** the gated dwell is the one policy that acts on pictures, and only through one pause decision; navigation, pointing and the inspection phase still come from true state, so it is a reference, not a learned or vision-based policy (G3-19, G2-23). It has flown in the J2 shadow run and the J3 pilot; one gated arm with the model loaded peaked at 10976 MiB in J2 against 9440 MiB for the same flight without the gate (D-jwei-056).
- **Only the scripted policy is supported:** behaviour cloning takes no pictures on the current base, and PPO has no verified paired run.
- **RT is the RTX real-time mode.** Group 1 found on Isaac Sim 6.1.0 that every RTX mode casts rays and that Storm and nvdiffrast are the rasterizing lanes; our 6.0.1 base is not checked, so results name the backend token and cite that finding as Group 1's (D-jwei-022).
- **Why one concurrent run queued is still open:** each worker gets its own Kit cache slot, and both arms flew at once with slots (jobs 26460 and 26469). The one run that queued (job 26431) shared a cache, but three other shared-cache runs did not queue, so the cache is not proven to be the reason. The first flight in a new slot is slow while Kit compiles its shaders. The ladder that picks the worker count for the G3-09 missions (8,000 steps, a picture every 100) still has to be run on a card nobody else is using.
- **The scene comes from the team's runtime snapshot,** traced to its published version through the lock files, not loaded from the published asset itself.
- **Non-neutral conditions** (delays, published thrusters, orbital motion) pass the base's own check at plan time, but no arm has flown them yet.
- **The PT noise floor is not fixed,** it moved with the worker count in our runs (section 7), and the minimum GPU slice count for one arm is not measured.
