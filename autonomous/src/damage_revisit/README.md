# Damage Revisit (Stage 1 And Stage 3)

Group 3's part of the three-stage anomaly concept for the JWST inspector: known-target damage checks at flight
poses (Stage 1) and a learned decision about which suspected sites to revisit before returning home (Stage 3).
Stage 2, the detector, is Group 2's area; until their model is wired in, this package carries its own Stage 2
detector, trained on Group 1's paired damage renders (see "Stage 2 Detector").

The coverage mission is the camera-navigation mission in `../camera_nav` (frozen iteration-2 coverage PPO,
camera-only estimate, fail-soft supervisor). When the coverage policy dispatches RETURN, a revisit phase takes over
(`dmg/revisit.py`). A chooser picks the next target or STOP. The inspector flies there on its camera estimate along
the shell route, aims the instruments at the site and settles. It then dwells 4 s and takes an inspection capture,
and finally flies home. Fail-soft keeps priority: a back-off drops the current target.

Each capture is scored at the true pose against the fault pack's drawn sites (`dmg/observe.py`), using Group 1's
observability rule for the inspector v3 instruments (decision D-apmc5-686, `dmg/instruments.py`):

- craters need ≥ 2.5 px and perforations ≥ 3.0 px in the 150 mm telephoto (23 µrad IFOV), with
  footprint_px = size / (range × IFOV);
- tears must be seen in LWIR at ≤ 25 m;
- the site must be in frame within 90 % of the half-FOV, with a clear line of sight to the flown scene's triangles
  and incidence ≤ 60°.

Damage is never scaled up (D-apmc5-502). Choosers see only the navigation estimate, target poses and cue scores, never
truth.

Coverage and detection are reported separately: `score.json` keeps the camera-navigation coverage score, and adds
a `revisit` block (per-target outcome, range, footprint, incidence, position error), `confirmed_any` (sites
resolved by any capture or revisit) and delta-v split into coverage and revisit.

## Layout

- `dmg/`: instruments and the observability rule, scene triangles and occlusion, the revisit phase, scripted
  choosers, the Stage 3 policy network, the Stage 2 cue at RETURN (`dmg/detect.py`), and `dmg/mission.py` (the camera-navigation mission loop with the revisit
  phase).
- `tools/`:
  - `audit.py`: triangles, revisit feasibility sweep, audit of flown missions;
  - `plan_targets.py`: one revisit pose per resolvable site;
  - `candidates.py`: healthy decoys and the leg matrix;
  - `fit_travel.py`: travel model from flown legs;
  - `cues.py`: candidate files (targets + test decoys);
  - `patches.py`, `detector.py`: Stage 2 detector data and training;
  - `looks.py`: coverage looks per candidate over flown missions;
  - `train_revisit.py`: Stage 3 environment, PPO and evaluation;
  - `summarize.py`: mission table;
  - `pairs.py`: Stage 3 matched-pair gain;
  - `decoy_draws.py`, `env_draws.py`: pre-registered decoy draws, environment across draws, replay, delta-v cap;
  - `final_starts.py`, `final_registry.py`: FINAL starts and the frozen FINAL registry;
  - `detector_metrics.py`: detector against the plan's damage-detection bars.
- `tests/`: truth firewall and injected-abort tests of the revisit actor.
- `prereg/`: the pre-registration; `REPRODUCE.json`: entry points, tags and input hashes.
- `configs/`: `queue-stage1.txt` (Stage 1 missions), `queue-stage3.txt` (Stage 3 matched missions: S1, S2, PPO) and `final/`
  (FINAL starts, candidate files, queues, registry).
- `../../sbatch/damage_revisit/`: `dmg.sh` (the entry point), `env.sh` and one Slurm job script per step under
  `jobs/`.

It runs on the camera-navigation runtime. Run `sbatch/camera_nav/cnav.sh setup` once first; see
`../camera_nav/README.md`. The fault pack v3 is read from
`/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v3`. Its flagship scene `combined_full` shares the
frame of the flown scene `space_supported.usdc` (sunshield and mirror prims have identical bounds), so site
coordinates are used as published.

Work goes to `DMG_WORK` (default `/data/groups/autonomous/runs/damage-revisit-<user>`). Paths given to `dmg.sh`
steps are container paths: `/work` is `DMG_WORK`, `/pack` is the fault pack, `/root/dmg` is this package.

## Run

From a clone of the personal fork (`DMG=autonomous/sbatch/damage_revisit/dmg.sh`). Each step is a Slurm job;
wait for one step to finish before starting the next, or chain the steps with
`DMG_SBATCH_OPTS=--dependency=afterok:<id>`.

```bash
$DMG stage1                     # triangles, revisit sweep (60° cone), targets.json, 60 decoys -> /work/stage1
$DMG fly-queue autonomous/src/damage_revisit/configs/queue-stage1.txt     # 13 starts, camera (s1-*) and truth (t1-*)
$DMG fit                        # travel model, p_confirm, start states, leg matrix -> /work/stage1
$DMG cues 13 0.80               # candidate files for the Stage 3 missions -> /work/cues
$DMG detector                   # Stage 2 detector from Group 1's renders -> /work/detector/v1 (cue_table.json, metrics.json)
$DMG looks                      # coverage looks of every candidate in the truth Stage 1 missions -> /work/detector/looks.json
for s in 50 51 52 53 54; do $DMG train $s; done                           # 5 PPO seeds on detector cues -> /work/policies
$DMG eval                       # seeds vs scripted baselines, held-out starts and decoys -> /work/policies/eval.json
$DMG fly-queue autonomous/src/damage_revisit/configs/queue-stage3.txt     # 13 starts x S1, S2, PPO seed 50, both arms
$DMG summary                    # one row per mission -> /work/summary.csv
$DMG pairs                      # PPO vs S1 and vs S2 per start, gain and paired 95 % CI -> /work/pairs-{s,t}{1,2}.json
```

`fit` uses the camera Stage 1 missions (`s1-*`). A camera mission takes 20-50 min on a quiet card and up to about
4 h when the card is shared (1.67 wall s per simulated s measured under load, 19.2 GB VRAM peak), so `dmg.sh fly`
sends camera missions to the batch partition on 7 shards with the measured plan
`../../sbatch/damage_revisit/plans/fly-camera.json` (`jwst-gpu-plan check` passes). The scheduler refuses a plan file
older than 12 h: measure a mission again and rewrite the plan before a new batch. Truth missions take about
6 min and PPO training about a minute per seed; they stay on the interactive partition. Stay within the member quota
(20 shards, 24 submitted jobs): submit the queues a few lines at a time if other work shares it.

## Stage 3 Environment

`tools/train_revisit.py` is a semi-Markov environment built from flown data:

- **Candidates:** the 15 resolvable sites plus 15 healthy decoys at matched ranges. Decoys sit on the mirror and
  the sunshield, ≥ 1 m from any site, so pose geometry does not reveal health.
- **Episode:** starts where flown revisits began, with a revisit window T ~ U(1200, 2400) s.
- **Leg cost:** t = a + b × shell-route path length, with a and b fitted on flown legs (camera arm: b ≈ 10.1 s/m).
- **Confirmation:** a visited site is confirmed with the flown p_confirm (0.93).
- **Feasibility:** a leg is allowed only if the leg plus 1.2 × the return leg fits the time left. The in-flight
  choosers apply the same rule (`dmg/choosers.py`).
- **Reward:** +1 per confirmed site; returning late ends the episode with the reward lost.

The policy is a pointer network over candidates (cue, leg time, time home afterwards, time left) with a STOP
action, trained with PPO (GAE, clip 0.2).

Baselines:

- S1: nearest first;
- S2: nearest with cue ≥ τ, τ tuned on the training split;
- S3: best cue per metre.

Starts and decoys are split 60/40 and 70/30 between training and evaluation. Cues come from the Stage 2 detector:
each candidate draws a coverage look from the flown missions (`looks.json`) and a detector score for that look
(below). Without `--detector` the environment falls back to a Gaussian cue with AUC ~ U(0.6, 0.95).

The success measure is from the alignment (l.1908): ≥ 10 % more confirmed damage events than the matched scripted
policy, with a paired 95 % CI above zero.

## Stage 2 Detector

Group 1's damage-detection run of record (job 26085) rendered every fault-pack site through the inspector v3
150 mm telephoto, damaged and healthy, at the 21.6 m site range and the 36-48 m survey range, under two lighting
presets and five conditions, with damage masks and Group 1's verdict per frame (visible, below resolution,
unresolved). `tools/patches.py` cuts 48 px patches from the linear HDR buffer at each site's projected centre (with
pointing jitter) and from healthy structure elsewhere. `tools/detector.py` trains a small CNN on an exposure-free
input: positives are damaged-frame patches Group 1 judged visible, negatives are healthy patches (the same pixel in
the healthy frame and random structure). Damaged patches below resolution are neither, per the fault pack's guide;
labels never come from difference images. Folds hold out whole sites, so each site's score comes from a model that
never saw it; scores are Platt-calibrated. Out-of-fold AUC at 21.6 m: 0.985 for visible damage against healthy
surface, 0.78 for any drawn damage, 0.76 for damaged against the same healthy pixel.

In a mission (`dmg/detect.py`, at RETURN), each candidate's closest telephoto look during coverage (in frame, clear
line of sight, incidence ≤ 60°) selects a range bin: site (≤ 30 m), survey (≤ 50 m) or unseen. The cue is a draw
from the detector's out-of-fold scores for that site (a target) or for healthy structure of the same host region (a
decoy); unseen candidates get 0.5, and a tear seen by the wide LWIR at ≤ 25 m gets 0.97. During coverage the
telephoto sees only a few of the 15 targets within 30 m, so most cues stay uninformative and the learned chooser has
to weigh a cue against travel time. Swapping in Group 2's detector means replacing the score pools in
`cue_table.json` with its scores on the same looks; the chooser and the scorer do not change.

## Pre-Registered Evaluation (Decoy Draws, Delta-v Cap, FINAL Run)

`prereg/PREREG-v1.md` fixes the evaluation before it runs (tag `dmg-prereg-v1`). The FINAL registry
(`configs/final/`) is frozen by the tag `dmg-final-v1`.

```bash
$DMG draws                      # decoy draws K1-K5 (+ reference draws W, R), their looks, start points, legs -> /work/draws (CPU)
$DMG env-draws                  # replay of flown missions, delta-v fit, env evaluation across draws, delta-v cap (CPU)
$DMG tests /work/policies/policy-seed50.pt    # truth-firewall and injected-abort tests of the revisit actor (CPU)
$DMG final-starts               # 100 FINAL starts dfin000-099 -> configs/final/starts (CPU)
$DMG final-registry             # candidate files, queues, registry.json with the sha256 of every input (CPU)
$DMG fly-final truth            # 300 truth missions, 16 per job, each job queues the next when it starts (4 shards)
$DMG fly-final camera           # 300 camera missions, one batch job each with the measured plan, DMG_MAXQ at a time
$DMG fly-final camera-card      # or: the camera arm as one whole-card job on the admin GPU, 3 missions at once
python3 autonomous/src/damage_revisit/tools/detector_metrics.py <DMG_WORK>/detector/v1/oof.json out.json <DMG_WORK>/missions/[ts]3-*
```

- **Decoy draws.** The gain over nearest-first depends on which healthy decoys lie on its path, so the environment is
  evaluated on 5 fresh decoy draws that no policy or threshold has seen (`tools/decoy_draws.py`,
  `tools/env_draws.py`). `env-draws` also replays every flown Stage 3 mission in the environment with its own start,
  candidates, cues and window, to check that the environment predicts what was flown.
- **Delta-v cap.** `env_draws.py eval --dv` adds a 1 m/s revisit budget with a 20 % reserve; the per-leg delta-v model is
  fitted on flown missions (`dvfit`). Missions log cumulative revisit delta-v at every revisit event.
- **FINAL registry.** 100 new starts (`tools/final_starts.py`: the option-a stream functions under the family names
  dmg-final-mission-NNN). S1 and S2 fly all 100; PPO seed 50 + j flies starts 20j to 20j + 19; start i uses decoy draw
  1 + (i mod 5). Every launcher runs `final_registry.py check` first and stops if any input hash differs.
- **Detector metrics.** `tools/detector_metrics.py` scores the out-of-fold detector against the plan bars (event recall
  lower bound, per-class F1, false alerts per mission-hour, ECE). The detector is Group 3's stand-in for Group 2's
  G2-20/G2-21.
- **Camera arm.** `fly-final camera` refuses a GPU plan older than 10 h; `sbatch/damage_revisit/replan.sh` measures a
  running camera mission and rewrites `plans/fly-camera.json`. A camera mission takes 22-170 min on 7 shards
  depending on how busy the shared card is; a truth mission about 9 min on 4 shards. `fly-final camera-card` runs
  the arm as one job on the admin GPU (all 32 slices, over 24 h). `tools/camera_ladder.py` builds its plan from
  camera missions already flown: wall time per simulated second against how many camera missions shared the card
  (on the shared card, about 4 missions per hour at 2 or 3 at once). `DMG_DRYRUN=1` checks the plan and the job
  without submitting it.
- **Parallel chains.** Every mission a pack or worker flies is claimed under `/work/claims` and released when it
  ends, so a second truth chain (`fly-final truth 16 <first>`) never flies a mission another chain is flying. A claim
  of an ended job is taken over. Each pack flies the next 16 unflown missions from its first line and queues its
  successor when it starts (held with `afterany`), so a pack that hits its time limit does not end the chain; the
  mission it cut off is flown by a later pack. To start the second chain once other work has left the queue, write a
  job-name regex to `<DMG_WORK>/chain-spawn`: the next chain pack to start also starts it (or `chain-when <regex>`, a
  waiting CPU job).
- **Tests.** `tests/test_firewall.py` removes or perturbs every truth-only channel (candidate truth fields, fault-pack
  sites, true pose) and checks that the actor's commands and decisions do not change; `tests/test_abort.py` injects
  100 retreat, back-off and deadline triggers and checks each response.

**Without Slurm** (any approved machine with the container image): start the container with the mounts of `env.sh`
(`DMG_MOUNTS`), then inside it run `DMG_RUNNER=direct DMG_WORK=/work DMG_CODE=/root/dmg DMG_HERE=<this sbatch dir> bash
jobs/fly-pack.sbatch <queue> <first line> <count>`. Several such runs can share one card; each skips missions that
already have a score.json or a live claim.

## Known Limits

- Delta-v is well above the 1 m/s mission budget. The coverage mission alone uses about 14 m/s; revisits add about
  6.5 m/s for 14 sites. Results are reported against time, not delta-v.
- One crater (A0503) is not resolved from its planned pose: a secondary-mirror strut blocks the line of sight.
- Only one FINAL start (final000) ships with the camera-navigation package; the development runs use the 12
  development starts plus final000. The FINAL run uses its own 100 starts (above).
- In the truth arm the coverage mission ends in one of two places, so truth-arm revisits start from two points;
  their variety comes from the decoy draws and cue seeds.
- Candidate files written by `tools/cues.py` carry no decoy region, so the development flights drew every decoy
  cue from the sunshield healthy pool. The FINAL candidate files carry the region.
- The Stage 2 detector is trained and scored on Group 1's renders at two fixed ranges (21.6 m and 36-48 m); a
  mission look maps to the nearer range bin rather than being rendered at its own pose.
