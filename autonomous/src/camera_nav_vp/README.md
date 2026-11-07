# Camera navigation with the viewpoint policy: perception on Christian's scene

Work toward one inspector that both locates itself and chooses its next view from images: Christian's camera
navigation (`../camera_nav`, unchanged) with Group 3's segmentation and viewpoint policy. This folder holds the
perception half so far: how our segmenters do on his scene, and U-Nets trained on his scene with and without our
domain randomization (DR). Nothing here changes his package; files are added beside it.

## What is measured

His deployed U-Net (the "native-appearance" model his loop flies) was adapted on path-traced images of his own scene.
His fresh-view confirmation (2026-10-18) froze 12 views of that scene before rendering them, each rendered with
real-time path tracing (RTPT) and 128-sample path tracing (PT128) from the same registered camera, with one shared
family truth per view. Those 12 views are the test set here, reused rather than re-rendered:

- `score_fresh12.py` scores any of our checkpoints on them with his metric (core IoU: the mean of mirror, sunshield
  and bus IoU from pooled confusions, truth 255 not scored) and ours (8-family mIoU). It re-scores his two models
  from their stored masks and must reproduce his published values exactly (it does: 32.8/41.2 delivered,
  46.1/63.3 updated, RTPT/PT128 core IoU). With `--raster-root` a third arm joins: his own science raster at the same
  cameras, so each model's Raster-vs-path-traced gap is read on identical views; his updated model runs on it through
  his portable bundle, checked first against his stored masks.
- `cnav_raster.py` builds the raster his loop uses for science images (`SciCamera('fixed2k')`: his FAST scene, the
  truth runs' Key and Opposing lights, an unoccluded dome term, the frozen Reinhard encoding) from the runtime root on
  the host, without his container, and labels every pixel with the team's family table (the mesh instance's
  `semantics:labels:class` through `interface.group2.component_gt.FINE_TO_FAMILY`; his Inspector's meshes are the
  inspector family). His camera convention is taken from his own records: `camera_position = body + R_body @ MOUNT`,
  `camera_to_world = R_body @ R_BODY_CAMERA`.
- `make_poses.py` draws training and validation cameras the way his views are laid out (a shell around the target,
  aimed at a target sample, no roll), refused near any of his 12 test views or 192 mission views (the dataset
  builder's seen scale, s = max(d / 2 m, theta / 10 deg) < 1.5) and inside his clearance (3.5 m).
- `render_set.py` renders them (resumable, in parts), and renders the 12 test cameras first: the share of his truth's
  target pixels that get the same family here must reach `RENDER_MIN_AGREEMENT` (default 90 %; a misplaced camera
  fails it, small differences between his path-traced and raster scenes do not) before anything else runs.
- `build_dataset.py` writes a `G2_benchmark` dataset (`rows.csv`, `dataset.json`), so our trainer runs unchanged. The
  trainer reads each view's crop window from an RT row; this scene has no RT render, so each view's `rt` row is a label
  carrier naming the Raster image and labels, never trained on or scored with `--train-renderers raster`.
- `cnav_unet_dr.sbatch` runs it all in one GPU allocation: poses, renders, dataset and cache, then one
  `G2_benchmark.training.campaign` with two runs from the same Group 2 start, seed and length, no DR against our DR
  recipe (the shape run's: targeted camera effects, per-part brightness/contrast/shadow, turns and flips, affine moves,
  backgrounds and reflections), then the scores on the 12 test views beside his models and the reference models.

## The viewpoint policy on his task

- `cnav_task.py` reads his task from his atlas (`live-nav-mission200` atlas.npz and config.json): 192 views on the
  18.94 m shell, his visibility under his view-quality rules, area-weighted samples and per-component denominators
  (his geometric coverage: the union of all 192 views reaches 94.2 / 67.6 / 96.9 / 88.0 %, mean 86.7 %), and a time
  model from his flight config (trapezoid moves along the shell arc at 0.1 m/s and 0.01 m/s2, 16 s settle and dwell
  per view, 9,000 s, 128 decisions, the return home). Its truth-informed greedy pilot, from home, reaches 81.0 % in
  6,000 s and 83.5 % with all four component targets met by his 8,400 s return rule (his frozen PPO's flights:
  78.1 %).
- `cnav_env.py` puts his task behind the viewpoint policy's episode interface (`ViewpointEpisodes`), so our
  behaviour cloning, PPO and evaluation run on it unchanged: every view a candidate, costs in seconds, a view
  admissible only while the time left covers the move there and home, his geometric coverage as the reward, and the
  policy's own observation from our segmenters' features of each view's image (target attitude hidden).
- `cnav_features.py` computes those features for his 192 views from `render_set.py`'s images (any checkpoints, and
  the render labels themselves as the perfect-segmentation reference); `cnav_policy.py` trains and evaluates
  (`bc`, `ppo`, `evaluate`, `expert`, as `autonomous.viewpoint_policy.learn`).
- `vp_producer.py` makes our policy his mission loop's chooser: one episode of his task kept in step with the
  mission (the start at the view nearest where the approach ends, the capture at each view reached, the policy's own
  choice from the views it has taken, whose features come from the mission's science images, the return when no
  view fits), his 194 actions out, dispatched by his ledger's argmax. `loop_vp.py` runs his `oa/loop.py` unchanged
  with two hooks: that chooser in place of his frozen PPO, and each committed science image handed to it. Its
  missions are ours, not admitted runs of his runtime; his science camera is rasterized in both of his arms, so a
  path-traced test of our image-reading policy needs his path-traced sensor on the science camera too.
- These need the viewpoint policy package at GitLab commit 3866ff7 or later (the `chunk` option) on
  `PYTHONPATH`; this branch does not carry it yet. Their tests skip without it.

## Running it

From `autonomous/src/jwst_code` of a Git Temu checkout bound to the pull request, with the inputs the AWS lane must
stage (his runtime root, nvdiffrast and usd-core alone in `envs/raster_site`, the Group 2 originals, the DR configs,
the fresh-view pairs):

```bash
ROOT=/data/groups/autonomous/runs/g3_cnav_unet_dr_<stamp>_$USER
W=/data/scratch2/$USER/g3_dr/camera_nav_work
sbatch -p aws --gres=shard:aws:32 -c 32 --mem=200G --time=11:00:00 -o $ROOT/logs/job_%j.log \
  --comment="aws_inputs=$HOME/camera-nav-runtime/o2,$W/envs/raster_site,$W/g2_root,$W/configs,$W/fresh12 aws_outputs=$ROOT" \
  ../camera_nav_vp/cnav_unet_dr.sbatch $ROOT
```

`TARGET_EPOCHS` (default 120) sets the training length; a later submission with a larger target resumes both runs.
`REFERENCE_MODELS="name=checkpoint ..."` adds other checkpoints to the final scores (stage them too).

Checked on the CPU: the dataset builder, cache and one training epoch per arm on synthetic frames; the scorer's Raster
arm and his bundle on a stand-in arm of his PT128 images (his model scores 63.3 there, as on PT128).
