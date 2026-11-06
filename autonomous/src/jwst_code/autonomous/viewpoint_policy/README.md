# Viewpoint policy: an inspection policy that reads the camera

The flight policies on `main` (Scripted, BC, PPO) act on the state vector, so no rendering change can move them and
every R2P harness pair is a null control. This package adds a high-level inspection policy that chooses the next
viewpoint from what its camera has seen, so the rasterized-to-path-traced (R2P) question can be asked of a policy:
does a policy trained on Raster images keep its coverage when its images are path traced, and does domain
randomization keep it closer?

It follows the structure of the team's earlier viewpoint PPO (a viewpoint choice from image features and geometric
state) and changes what made the camera irrelevant there: each episode hides the target's attitude and draws its own
candidate views, so only the images say where the components are, and a blind control (images blanked) measures how
much they help.

## The pieces

| Module | What it does | Runs in |
|---|---|---|
| `atlas_truth.py` | uniform poses on the standoff shell, camera aimed at the mission origin; what the survey geometry sees from each | a python with pxr, CPU |
| `atlas_raster.py` | the nominal and randomized Raster images of every pose (template capture's mounts) | Raster environment, GPU |
| `atlas_rtx.py` | the RTX real-time and path-traced images of every pose, after a parity check | Isaac Lab, Kit, GPU |
| `atlas_features.py` | every segmentation model on every image: 24 features per image (class fractions and centroids), resumable | jwst-base, GPU |
| `atlas.py` | the atlas format and the feature contract (`mask_features`) | |
| `env.py` | batched episodes: the candidates, the hidden attitude, the travel budget, observations, the truth-informed expert | torch |
| `policy.py` | a set policy over the candidates (shared encoder, masked choice, value head) | torch |
| `learn.py` | BC with DAgger, PPO from BC, paired evaluation under any image condition | torch |
| `study.py` | the domain-randomization study (arms none, full, perception, policy, strong and the blind control), every perception and policy seed, resumable | torch |
| `analysis.py` | coverage, R2P gaps, effects and divergence with paired bootstrap intervals; the plan's verdict | numpy |

## One episode

- 96 candidate poses drawn from the atlas; the episode starts at the first.
- A random rotation of everything the policy observes: the target's attitude is unknown.
- A travel budget (400 m; each move costs its arc on the shell plus 3 m per view); visited and unreachable candidates
  are masked.
- Each candidate's image comes from the episode's image condition: `raster`, `rt`, `pt`, or a draw among the
  randomized training images `dr0` to `dr4`.
- Optionally a floor on family area (`--feature-floor`, off by default): a family covering less than that fraction of
  an image reads as absent, in training and evaluation alike.
- Optionally feature noise in training (`--feature-noise NOISE.json`, off by default; never in evaluation): per family,
  the chance a present family reads absent (`drop`), the chance an absent one reads present as a small false part
  (`extra`, its fraction log-uniform in `extra_fraction`), and the spread of centroids and log fractions
  (`centroid_sd`, `fraction_log_sd`). It stands in for what a renderer change does to the masks, so it is sized from a
  perception model's Raster and path-traced predictions of the same validation views, never from the atlas.
- Reward: the new true coverage, the mean over the eight families of the share of samples seen.

Larger tasks (`--candidates 512 --budget-m 800`: every atlas pose a candidate) keep (episodes, candidates, candidates)
arrays in each environment pass; `--chunk N` plays the same episodes N at a time. `evaluate` with several `--policy`
files plays a seed ensemble (the mean of their action probabilities).
- Observation, never the truth: budget, views taken, the current image's features, what has been seen and from
  where; per candidate its direction, distance, reachability, the classes seen around it and the image direction
  evidence (in the views around it, how far each family's mask centroid lies toward the candidate).

## Running the study

From the package root, each step through Slurm in its environment:

```bash
python -m autonomous.viewpoint_policy.atlas_truth ATLAS/truth.npz --directions 512
python -m autonomous.viewpoint_policy.atlas_raster ATLAS --template SOURCE --stage STAGE --calibration CALIBRATION
python -m autonomous.viewpoint_policy.atlas_rtx ATLAS --template SOURCE --parity-only     # check, then without
python -m autonomous.viewpoint_policy.atlas_features ATLAS base_s50 ... dr_s52 --models-dir MODELS
python -m autonomous.viewpoint_policy.study ATLAS/atlas.npz STUDY --workers 3
python -m autonomous.viewpoint_policy.analysis STUDY
```

`STUDY/analysis/summary.md` holds the tables and the verdict; `policy_results.csv` and `.json` every number with its
interval and inputs (with their sha256).

`atlas_features` takes hours on a shared card (nine models, eight images per pose, 512 poses: about 26 s per pose on
2026-11-01). It saves the finished poses to `ATLAS/atlas_partial.npz` every `--save-every` poses and on SIGTERM (a
Slurm time limit or `scancel`; it then exits 75), so the same command in a following job continues after them, and
one that finds the atlas built with the same settings, checkpoints included, exits at once.

Another randomization (other randomized renders and other perception models) shares the atlas's poses, nominal and
RTX images, and gets its own folder, atlas file and study. `atlas_raster` keeps a complete folder rendered with the
same settings and refuses one rendered with others:

```bash
python -m autonomous.viewpoint_policy.atlas_raster ATLAS ... --randomization MILD.json --dr-name raster_mild
python -m autonomous.viewpoint_policy.atlas_features ATLAS base60_s50 ... mild60_s52 --models-dir MODELS \
    --snapshot snapshots/epoch_060_ema.pt --dr-name raster_mild --out atlas_mild.npz
python -m autonomous.viewpoint_policy.study ATLAS/atlas_mild.npz STUDY_MILD --arms none full perception policy blind \
    --base-prefix base60 --dr-prefix mild60
```

## Tests

`tests/autonomous/viewpoint_policy/`: the atlas format and features (stopped and resumed), reproducible episodes
that hide the attitude, observations that never carry the truth, the direction evidence, BC and PPO on a synthetic
atlas, the study driver end to end (resume, failures) and the analysis arithmetic and verdicts.
