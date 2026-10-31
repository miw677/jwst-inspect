# Damage Revisit (Stage 1 And Stage 3)

Group 3's part of the three-stage anomaly concept for the JWST inspector: known-target damage checks at flight
poses (Stage 1) and a learned decision about which suspected sites to revisit before returning home (Stage 3).
Stage 2, the detector, belongs to Group 2. A cue file stands in for it here (see "Stage 2 stand-in").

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
  choosers, the Stage 3 policy network, and `dmg/mission.py` (the camera-navigation mission loop with the revisit
  phase).
- `tools/`:
  - `audit.py`: triangles, revisit feasibility sweep, audit of flown missions;
  - `plan_targets.py`: one revisit pose per resolvable site;
  - `candidates.py`: healthy decoys and the leg matrix;
  - `fit_travel.py`: travel model from flown legs;
  - `cues.py`: Stage 2 stand-in;
  - `train_revisit.py`: Stage 3 environment, PPO and evaluation;
  - `summarize.py`: mission table;
  - `pairs.py`: Stage 3 matched-pair gain.
- `configs/`: `queue-stage1.txt` (Stage 1 missions) and `queue-stage3.txt` (Stage 3 matched missions: S1, S2, PPO).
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
$DMG cues 13 0.80               # cue files for the Stage 3 missions -> /work/cues
for s in 50 51 52 53 54; do $DMG train $s; done                           # 5 PPO seeds -> /work/policies
$DMG eval                       # seeds vs scripted baselines, held-out starts and decoys -> /work/policies/eval.json
$DMG fly-queue autonomous/src/damage_revisit/configs/queue-stage3.txt     # 13 starts x S1, S2, PPO seed 50, both arms
$DMG summary                    # one row per mission -> /work/summary.csv
$DMG pairs                      # PPO vs S1 and vs S2 per start, gain and paired 95 % CI -> /work/pairs-{s,t}{1,2}.json
```

`fit` uses the camera Stage 1 missions (`s1-*`). On the shared card a camera mission takes about 5.2 h (2.16 wall s per
simulated s, 11.1 GB VRAM), so `dmg.sh fly` sends camera missions to the batch partition on 4 shards with the measured
plan `../../sbatch/damage_revisit/plans/fly-camera.json` (`jwst-gpu-plan check` passes). Truth missions take about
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

Starts and decoys are split 60/40 and 70/30 between training and evaluation. The test cue AUC is drawn per
episode from U(0.6, 0.95), and evaluation also covers fixed AUCs and a short window.

The success measure is from the alignment (l.1908): ≥ 10 % more confirmed damage events than the matched scripted
policy, with a paired 95 % CI above zero.

## Stage 2 Stand-In

Until Group 2's detector is wired in, each candidate carries a cue: the posterior of a Gaussian detection score
with a stated AUC. Tears are visible in the wide LWIR and get a cue of 0.97. Swapping in the real detector means
writing its per-site confidence into the same cue file (`tools/cues.py` format). The chooser and the scorer do not
change.

## Known Limits

- Delta-v is well above the 1 m/s mission budget. The coverage mission alone uses about 14 m/s; revisits add about
  6.5 m/s for 14 sites. Results are reported against time, not delta-v.
- One crater (A0503) is not resolved from its planned pose: a secondary-mirror strut blocks the line of sight.
- Only one FINAL start (final000) ships with the camera-navigation package. The workstation runs use the 12
  development starts plus final000. The held-out parts of Stage 3 are the decoys, the cue seeds and the start
  split.
- The Stage 2 cue is a stand-in, not a detector result.
