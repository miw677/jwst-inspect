# G2_benchmark

Component segmentation for Scripted/BC orbit photos: collect RT/PT images with ground-truth masks, render the same
views with a rasterizer, train a segmentation model and score it per renderer and per class. Flight behaviour,
controllers, physics, lighting and asset locks are not changed by anything in this folder.

| Folder | Contents |
| --- | --- |
| `factory/` | Group 2 Factory used by live RT/PT capture (vendored, see `VENDORED.md`) |
| `raster/` | Raster renderer (`g3-raster-v1`, from Group 1's nvdiffrast arm), the per-flight driver `render_flight.py`, the family table and the light keys (`light_keys.py`, one name per L0 light), plus the light calibration in four steps: `rtx_calibration.py` renders RTX single-light cases of recorded frames; `fit_light_calibration.py` (GPU, `sbatch/fit_light_calibration.sbatch`) fits the exposure gain, fill factor and lamp candela against them; `render_flight.py --calibration` re-renders with the result; `compare_renders.py` (CPU) compares the Raster with RTX `all` and the live RT/PT photos |
| `capture/` | collection flights: the per-flight source export (`flight_export.py`), the job wrapper (`collect_flight.py`, `sbatch/capture_flight.sbatch`) and the per-source QA (`check_source.py`); the capture index (`source_index.py`), pose conventions (`pose_restore.py`), preview-material recovery (`material_stage.py`, `--scene-version` for Group 1's later versions), and those versions' changes to a capture's scene (`scene_versions.py`, shared with the RTX scene-version check) |
| `models/` | `taxonomy.py` (class policy: the 10-family table checked from a dataset manifest, scored and core classes, target rules: Inspector and 255 ignored; Raster rows also ignore RT-ignore pixels; consensus scope), `group2_nets.py` (Group 2's UNet and DeepLabV3-R50, extracted), `deeplabv3plus.py` (DeepLab backbone and ASPP plus a stride-4 decoder), `checkpoints.py` (the six originals, contender start points, our `g3-seg-checkpoint-v1` format), `unet_width.py` (Group 2's UNet layout at another width, the smaller student), `infer.py` (the one preprocessing and prediction path; `Segmenter` for delivery), Group 2's `metrics.py` (never modified) |
| `dataset/` | `build.py` (split spec -> `rows.csv` + `dataset.json`, split by whole flight; poses, duplicates, seen/unseen, clusters), `tables.py` (the rows.csv format and atomic CSV/JSON writers), `images.py` (PNG decoding, content-addressed uint8 RGB cache), `scene_version_dataset.py` (a dataset's views and labels with their images re-rendered on a later scene version) |
| `training/` | `data.py` (one view per item, one 1024^2 window for all renderers), `losses.py` (CE + Dice, renderer consistency), `train.py` (one trainer for unet_ft, deeplab_ft and deeplabv3plus), `select.py` (val-only epoch choice, logit-bias calibration, `best.pt`) |
| `eval/` | `score.py` (per-frame confusions, `per_frame.csv`, `summary.csv`, prediction masks), `summary.py` (pooled metrics through `metrics.py`, cluster block bootstrap), `overlays.py`, `compare.py` (`eval/comparison.csv`), `check_22900.py` (per-capture check against Group 2's job 22900), `ensembles.py` (each member and every combination of flip-averaged members scored in one pass, and the plan the AWS lane stages) |
| `sbatch/` | one job script per stage: `render_flight`, `rtx_calibration`, `fit_light_calibration`, `capture_flight` (GPU), `build_dataset` (cpu), `train_segmentation` (interactive, or batch with a plan), `eval_segmentation` (score, select, compare, check22900), `score_ensembles_aws` (aws) |
| `reference/` | original Group 2 sources kept for provenance only |

## Collection flights

One Slurm job flies one Scripted JWST flight with Option B capture every 50 steps and publishes its capture source
(`capture/collect_flight.py`). Region mode starts on the first of 1-3 regions; a region flow sends each next region
after the previous one's completion Hover, and the wrapper stops the flight when the flow is done. `TOTAL=1` flies
whole-JWST Total NBV to `MAX_STEPS` instead. The wrapper refuses a request whose step estimate (the larger of the
plan's and the measured first-flown steps per region, 60 per intermediate Hover, 500 for the final Hover) exceeds
`MAX_STEPS` (16000), holds its Kit cache slot, leases WebRTC ports, starts `run_autonomous --exit-after-flight
--group2-source-export`, stops the running flight on flow completion or a Slurm signal, terminates it when
`metrics/status.json` is not `running` 20 min after launch, no frame arrives for 15 min while running, or Isaac is
still alive 10 min after the status became final, then checks it: state completed or stopped, no failed frame, one
capture run, equal counts of automatic frames, archived steps, `pairs.csv` rows and source rows, and `check_source`'s
contract checks (index rows included). Only a passing export is renamed into `captures/sources/`, so `sources/` only
ever holds complete sources; `raw/<run>/collection.json` records the command, ports, package revision (with the
sha256 of the `G2_benchmark` code that ran), stop, signal, watchdog, flow receipt, safety counters, checks and the
hashes of `telemetry.csv` and `episodes.csv`.

```bash
mkdir -p /data/scratch/$USER/jwst_output/G2_model_output/captures/logs
RUN_ID=scripted_seed1013_solar_array_mirror_mli_L0 SEED=1013 REGIONS="solar_array mirror mli" KIT_CACHE_SLOT=0 \
  sbatch --job-name=g2cap-1013 --export=ALL G2_benchmark/sbatch/capture_flight.sbatch
```

- `KIT_CACHE_SLOT=default` reuses the warm Kit cache of Live flights; `N` gives the flight
  `$HOME/.cache/jwst_inspect/g2_capture_N`, cold the first time. Concurrent flights need different slots: a second
  collection flight on a busy slot is refused at start (a Live session on the default cache is not detected).
- Running jobs share the account's slice ceiling (6 for a member by default, 12 with the administrator's grant): a job
  past it waits in the queue (`QOSMaxGRESPerUser`), so give queued jobs slots no running job uses.
- Slurm's USR1 (180 s before `--time`) and TERM become a Stop once the flight runs. Isaac starts with USR1 ignored, so
  the warning cannot kill it during startup or shutdown; a TERM there still ends it, and that flight is not
  published.
- The source export (`capture/flight_export.py`) writes the flattened scene (flight guides hidden, live MDL
  selection; `material_stage` recovers the preview materials from the locked layers in `source_layers`), the 12 L0
  lights, the six hashed tone settings, the capture camera's exposure, the unhashed render settings (responsivity,
  sRGB, renderer modes and path-tracing settings from the Factory, the sensor render product's `omni:rtx:*`) and one
  hash-bound row per automatic frame, in the `group3-scripted-static-replay-source-v1` layout every tool here reads.
  `lighting_state_sha256` should equal the 2026-10-22 L0 value `44653563…`; that is recorded, not a gate.
- A/B check that the export leaves the flight unchanged: two `TOTAL=1 MAX_STEPS=600` flights of one seed, one with
  `SOURCE_EXPORT=0` (allowed only with `TOTAL=1`), must record the same `metrics_sha256` in their `collection.json`.
  `TOTAL=1` (`--inspection-mode total_nbv --continuous`; success never ends a flight) also serves real whole-JWST
  collection flights, which publish their source.
- Per-source QA on the CPU (`$RASTER_PYTHON`, which has usd-core for the pose check):
  `python -m G2_benchmark.capture.check_source --source <captures>/sources/capture_<id> --output <new>.json`
  with optional `--reference <other source> --frames 0` (same-pose GT, visible pixel counts, RT/PT differences) and
  `--raster <render_flight output>` (per-class Raster mask IoU against the RT GT).
- Never move a captures root after flying: archive paths are compared literally. Test flights go to their own
  `CAPTURES_ROOT`.
- The two launcher flags and their hooks live in shared Group 3 files; `VENDORED.md` lists those Temu-only lines,
  which a GitLab-to-Temu sync must keep.

Normal maps are off by default. `material_stage.py --normal-maps` builds a stage that keeps the Inspector's normal
textures and wires each target material's MDL detail normal map (Group 1's membrane wrinkles and MLI crinkles) into
its preview normal as the MDL reads it: green toward -v, the MDL strength folded into the texture's scale and bias,
the mesh st repeating untransformed (other texture-coordinate inputs are refused). Texels are decoded as RTX reads
the image: an image without colorSpace metadata (Group 1's maps) or with `auto`/`sRGB` decodes sRGB, which tilts a
flat texel by about 39° and was the only reading that reproduced RTX's single-light sunshield highlights
(2026-10-23); `raw` reads data; other colour spaces are refused. The receipt records each map as `detail_normal`
(with its `source_color_space` and the MDL's normal-induced roughness strength, which the Raster does not model)
and owns the choice for every renderer; the Inspector's OmniSurface normal image stays omitted
(`normal_map_scope`). The Raster reads the maps through per-vertex mesh tangents and mip-mapped lookups, keeps shadows
on the geometric normal and bends a mapped normal that faces away from the camera back into view. With
`NORMAL_MAPS=1` both sbatch scripts build missing stages that way into `material_nm/` (`render_flight.sbatch` also
takes `MATERIAL_DIR`, `fit_light_calibration.sbatch` `MATERIAL_NAME`) and refuse a stage whose receipt holds the
other choice. A fit records its stage folder and normal-map choice in `light_calibration.json`; `render_flight`
refuses a calibration fitted with the other choice (a calibration without the record counts as fitted without normal
maps) unless `--allow-calibration-normal-maps-mismatch` (sbatch `ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH=1`), which
the report records. Render one frame first with `NORMAL_MAPS=1` and check its peak device memory.

Outputs go to `/data/scratch/<user>/jwst_output/G2_model_output/` (`captures/`, `raster/`, `datasets/`, `inputs/`,
`models/`, `eval/`). Tests live in `tests/G2_benchmark/`.

## Training and scoring

Import rule: `models/`, `training/` and `eval/` import no `interface`, `omni`, `pxr` or `isaac*` module, not even
transitively (`tests/G2_benchmark/test_import_isolation.py`). The family table reaches them only through
`dataset.json`; `dataset/build.py` is the one module that reads it from `interface.group2.component_gt` (through
`raster/families.py`).

**Split spec.** A split spec is a data file, `<G2>/datasets/splits/<name>.json` (`g3-seg-splits-v1`). It names the
`raster_run` (for example `g3_raster_v1_full_d_nm`) and lists `train`/`val`/`test` captures. Each of val and test has
a status (`final`, `provisional` or `absent`). The spec also holds `excluded` ({capture: reason}) and an optional
`optionb_root`.

The builder refuses a spec in three cases:
- a capture under `captures/sources/` is neither assigned nor excluded;
- a capture sits in two splits;
- two splits share a seed (same-seed flights repeat their approach frames).

Option B is its own eval set (`optionb`) and is never trained on. Its rows carry `lighting=optionb_updated`.

**Dataset.** Build it on the `cpu` partition:

```
python -m G2_benchmark.dataset.build --splits <spec> --out <G2>/datasets/<dataset_id>
python -m G2_benchmark.dataset.images --dataset <G2>/datasets/<dataset_id>
```

`rows.csv` has one row per frame and renderer (rt, pt, plus raster when the capture has that Raster run). Each row
carries:
- route type and segment;
- camera pose;
- the nearest deduplicated training view (`seen` means within both 2 m and 10 deg);
- the view cluster (leader clustering at the same scale, for the block bootstrap);
- per-class GT pixels and the ignore counts;
- file paths and hashes.

`dataset.json` holds the spec, the class table, the roots, the split statistics, `train_fingerprint` (refuse a later
build whose training rows moved, with `--expect-train-fingerprint`) and the 48 probe views. The RGB cache
(`<G2>/datasets/cache/`) costs 15.2 MB per training image.

**Training.**

```
python -m G2_benchmark.training.train --model unet_ft|deeplab_ft|deeplabv3plus --dataset D --out RUN --resume auto
```

Run it under `sbatch/train_segmentation.sbatch`.

Start points:
- unet_ft: Group 2 UNet seed 3;
- deeplab_ft: DeepLab seed 1;
- deeplabv3plus: DeepLab seed 1's backbone and ASPP plus a fresh decoder.

Recipe:
- AdamW, weight decay on conv/linear weights only, one warm-up epoch then cosine, 20 epochs;
- per view, one native-resolution 1024^2 window shared by all renderers, 2 views per step;
- bf16 forward, fp32 losses (CE + Dice, ignore 255);
- EMA 0.999 with warm-up;
- BatchNorm frozen.

The run folder holds `config.json`, `ckpt_last.pt`, `snapshots/epoch_NNN_ema.pt` and `epochs.csv`. Snapshots and
`best.pt` record the training split's `train_fingerprint` and seeds, so scoring can check what a model was trained on.

Start-up checks:
- Every training image must be in the RGB cache (a PNG decode per crop starves the GPU); `--allow-uncached` overrides.
- `--crop` and `--late-crop` must be multiples of 8 (UNet pools three times) and at most 2056 (the frame height), and
  must fit the dataset's frames.
- On CUDA, a job holding fewer slices (`SLURM_SHARDS_ON_NODE`) than the recipe (3/4/5) exits 64. After a probe shows
  fewer suffice, pass `--min-slices N`.
- On CUDA the trainer uses cuDNN benchmarking. Weights are not bitwise reproducible on CUDA anyway (no deterministic
  bilinear or adaptive-pool backward); `--deterministic` turns on the slower deterministic settings. The CPU always
  runs deterministically.

Resume:
- `ckpt_last.pt` is written every epoch (before the epoch's scoring), every 15 min and on SIGTERM, always at an
  optimizer-step boundary.
- A SIGTERM during the end-of-epoch scoring stops it between frames; the trainer exits 75 with the epoch saved. A
  CUDA out-of-memory error during that scoring skips the score and training goes on.
- Loader workers ignore SIGTERM (Slurm signals every process of the step); the main process decides when to stop.
- A resume continues bitwise on the CPU. On CUDA, data order and crops stay identical.
- A requeued job keeps its job id and so its run folder.
- On the time limit the trainer saves and exits 75; resubmit with the same `OUT`.

`--probe-steps N` writes `probe.json` (peak memory, crops/s, s/step, loader stall, granted slices and VRAM budget) for
`jwst-gpu-plan`, then stops.

Slice budget: running all three models together takes 3 + 4 + 5 = 12 slices. On 2026-10-23 the live QOS
(`sacctmgr show qos`: `gres/shard=12` per user on normal, interactive and long) allowed 12, while
`slurm-policy.json` said `member_max_slices` 6. Run `jwst-submit --status` before submitting them together; under a
6-slice cap, run them one after another.

Validation runs in training only when the dataset's val split is `final`, as a screen (every 2nd view, bf16,
`scored_by=in_training_screen`). Otherwise, and in any case for the fp32 choice, run this once val exists:

```
python -m G2_benchmark.training.select --run RUN --dataset D
```

It does four things:
1. screens every snapshot (bf16, every 2nd view), reusing epochs already screened with these settings in training
   (`--rescreen` screens all again);
2. rescores the top 3 at fp32;
3. calibrates a per-class logit bias on val, kept only if it improves val;
4. writes `best.pt` and `selection.json`.

The run must have trained on the dataset's training split (same `train_fingerprint`). `--allow-train-mismatch` selects
anyway after checking that no val flight shares a seed with the run's training flights; `selection.json` records both
fingerprints and `train_match`.

**Scoring.**

```
python -m G2_benchmark.eval.score --dataset D --eval-set val|test|optionb --models a0_original unet_ft=RUN/best.pt ...
```

Scoring runs full frame at fp32 with TF32 allowed: without TF32, DeepLab's dilated convolutions took 44 s per frame on
the workstation GPU (0.26 s with TF32; `models/infer.py`). a0_original scores the six untrained originals under
`g2_squash` (Group 2's 1920x1080 PIL resize) and `native`. Each model gets `eval/<model>/<eval_set>/` with:
- `per_frame.csv`: one row per frame x renderer x mask scope (own GT, or the RT/Raster consensus). Each row has
  per-class TP/FP/FN/IoU, the frame's 8-class and core mIoU, the 100-int confusion, and the model's `init_seed`,
  `train_fingerprint`, the dataset's `dataset_train_fingerprint` and `train_match`;
- `summary.csv`: pooled IoU through `metrics.py`, with cluster-bootstrap intervals, by renderer and subset
  (all, seen, unseen, gt_ge256);
- `pred/<flight>/<step:08d>/<renderer>.png` (one level deeper per variant for a0, and per tag for a tagged contender);
- `overlays/`.

Model names and training sets:
- Each `model_id` may appear once per call. A second run of one contender takes a tag: `unet_ft:seed1=RUN2/best.pt`
  becomes `unet_ft/seed1`. Score every variant of one model in one call, since its folder is written once.
- A contender trained on another training split is refused. `--allow-train-mismatch` scores it after the seed-leak
  check, with `train_match=false`; comparison.csv leaves those rows out.
- Results go to a hidden `.<eval_set>.partial-<id>` folder that is renamed at the end, so a crash or requeue leaves
  no half-written eval folder. A dead attempt's partial folder can be removed by hand.

Metrics: `mIoU_8class`, `mIoU_core` and `mIoU_all_g2` follow `metrics.summarize` (classes with a zero union skipped),
as job 22900 does. `macro_8xR`, the headline and selection metric, averages IoU over the (renderer, class) cells with
GT support, so models scored on the same frames share the same cells.

Then `python -m G2_benchmark.eval.compare --eval-root <G2>/eval` writes `eval/comparison.csv`. It has every model,
each contender's gain over its pre-registered a0 reference (the a0 original at the `init_seed` the run started from),
and a paired bootstrap interval for the macro gain. `primary` marks test / all renderers / own masks / all views.

Before any training, check the extraction and the scorer against job 22900 on 20 Option B captures, on the CPU:

```
python -m G2_benchmark.eval.check_22900 --stats .../per_capture_stats.npz --dataset D --captures 20 --device cpu
```

The check counts pixels, since one flipped near-tie pixel moves a 90-pixel class's IoU by about 0.01:
- per capture, the summed |dTP| + |dFP| + |dFN| must stay within 1e-4 of the capture's valid pixels;
- per model and renderer, the 8-class mean IoU pooled over the checked captures must agree within 1e-3.

The report also gives the exact-match rate and the largest per-capture |dIoU|.

**Workstation-only checks** (`tests/G2_benchmark/test_group2_nets.py`). Run these in jwst-base (no pytest there yet, so the runner needs an isolated pytest on `sys.path`, as locally).

| Variable | Test it enables |
| --- | --- |
| `G2_MODEL_INPUTS=<G2>/inputs` | the six originals load strictly, with the manifest's and the golden file's bytes and sha256 |
| `G2_REFERENCE_TRAINER=<release>/benchmark/src/perception/perception_baseline.py` (optionally `G2_REFERENCE_CONTRACT`) | the extracted classes equal the imported trainer's on seed-1 weights |
| `G2_GOLDEN_LOGITS=<json from python -m G2_benchmark.models.checkpoints --logits <G2>>` | probe logits reproduce across environments |

## Domain randomization and the perception R2P gap

All of it is off by default: with every option off, renders, training items and scores are unchanged.

**Randomized Raster renders** (`raster/randomize.py`, `sbatch/render_randomized.sbatch`). K more renders of every
recorded view under randomized lights and materials (`DEFAULT_RANDOMIZATION`; a `g3-raster-randomization-v1` JSON
overrides any range):
- the Sun's direction and intensity, the fills' and lamps' intensities and the fills' specular weight;
- light colours and an ambient term;
- material roughness, metallic and base colour;
- the exposure.

Geometry and masks never change, so the nominal frame's `component_ids.png` is every variant's GT. Each image's draw is
seeded by (seed, capture, frame, variant). With nothing randomized the output is the nominal `rgb_raster.png` byte for
byte (checked on the workstation against `g3_raster_v1_full_d_nm`, 3 of 3 frames). Output per capture:
`frame_<id>/rgb_raster_dr<k>.png`, `randomization_index.jsonl` (each image's draw, file, sha256 and image checks) and
`report.json`. Measured on 2026-10-31: 0.4 s per image at 2464x2056 with SSAA 2, a device peak of 13.8 to 14.7 GB
(6 slices) and 1.8 GB resident.

```
RASTER_PYTHON=<raster-nvdiffrast venv>/bin/python LIST=<file> VARIANTS=4 SEED=50 CALIBRATION=<light_calibration.json> \
  sbatch --export=ALL -o <log> G2_benchmark/sbatch/render_randomized.sbatch
```

**Training options** (`training/train.py`, `training/data.py`):
- `--train-renderers raster` trains on the Raster images only, the rasterized arm of an R2P study. The RT row still
  sets the crop window and the ignore band, and the in-training probe and val screens score the trained renderers
  only.
- `--raster-variants RUN...` draws each view's Raster crop from its nominal render and its randomized variants,
  uniformly per seed, epoch and view. `dataset/variants.py` reads the runs and refuses mixed variant counts or a view
  from two runs.
- `--aug sensor` (optionally with `--sensor-config JSON`) randomizes the camera per image: gain, white balance,
  gamma, blur, read and shot noise (`SENSOR_RANDOMIZATION`).
- A `--sensor-config` may also name camera effects past what the renders show (`SENSOR_EXTRAS`, from
  `dataset/camera_effects.py`): motion blur, vignetting, a black level (shadows crushed to black), occasional stray
  light, blooming around glints, readout banding, hot pixels and radiation hits, and a JPEG round trip. They join only when named and draw from their own generator, so a
  configuration without them gives the same images as before.
- `--part-config JSON` (with `--aug sensor`) randomizes each component's brightness, contrast and a soft shadow from
  the crop's masks (`PART_RANDOMIZATION`, keys `<part>_brightness`, `<part>_contrast`, `<part>_shadow_p`,
  `<part>_shadow_depth` and `shadow_share`); every channel of a pixel gets the same factor, so hues stay.
- `--ramp-epochs N --ramp-start S` (with `--aug sensor`) grows every randomization from strength S to full strength
  over the first N epochs (ranges move toward "no change", probabilities scale), by the epoch alone, so a resume
  continues it exactly.
- `--copy-paste-p P` (with `--train-renderers raster`) pastes up to `--copy-paste-max-parts` components of another
  training view's Raster crop, with their labels, into the crop before any randomization.
- `--geometry-p P` (any `--aug` but `geo_photo`, which turns and flips the view itself) turns the whole view by 0 to 3
  quarter turns and mirrors it half the time, with probability P, so P 1 gives each of the square crop's 8
  orientations equally often (`GEOMETRY_DEFAULTS`). Every renderer's crop moves with its labels and masks, after
  copy-paste and before any photometric randomization, so camera effects stay in the camera's frame. Its draws have
  their own stream, so every other draw is the one made without it.
- `--affine-p P` then shifts the whole view by up to a fifth of the crop along each axis, scales it by 0.75 to 1.33
  and turns it by any angle, with probability P (`AFFINE_DEFAULTS`; `--affine-config` JSON overrides `shift`, `scale`,
  `rotate_deg`). Labels move with the view by nearest neighbour; what comes in from outside the crop is black space,
  labelled background.
- `--background-p P` adds stars, hot pixels and speckle to the background pixels only, with probability P
  (`BACKGROUND_DEFAULTS`, `--background-config`): path-traced space shows stars and render noise that Raster space
  lacks, and the models read some of them as parts.
- `--reflection-p P` paints smooth reflection fields (spots and bands, brighter or darker) on the mirror and the
  sunshield, with probability P (`REFLECTION_DEFAULTS`, `--reflection-config`, whose `parts` may name others): the
  path tracer draws these parts' reflections, the Raster renderer does not. These three come after the flips and
  turns and before any photometric randomization, each from its own stream.
- `--teacher SNAPSHOT...` distils the teachers' mean softmax into the student. Each teacher, one of our snapshots
  trained on this dataset's training split (any other is refused), sees the student's own crop after every
  randomization, and the loss adds `--kd-weight` × T² × KL(teachers ‖ student) at `--kd-temperature` T (defaults 1
  and 1) on the pixels the cross-entropy sees (`training/losses.py`, `distillation`). `loss_kd` in `epochs.csv`
  tracks it.
- `config.json` records all of them (the variant runs by their index digests, the teachers by their sha256), and a
  resume with other settings is refused.
- Measured for `unet_ft` with `--train-renderers raster` (probe 30136): a device peak of 2.0 GB (2 slices) and
  0.043 s per step.

`training/select.py` scores every renderer of the val split. A run whose RT and PT images must stay unseen is scored
at its final epoch instead.

**Campaigns on one card** (`training/campaign.py`, `sbatch/train_campaign_aws.sbatch`). Several long runs share one
allocation: each trains as its own Slurm step (`train:<run>`) to its next doubling, is stopped there with a save, and
its snapshot is scored with `eval.score` (fp32, every renderer of the score set) beside the previous doubling's. The
campaign file's rule continues it only when path-traced mIoU gains more than `pt_gain_pts` or Raster or real-time mIoU
more than `other_gain_pts`, up to the run's `max_epoch`. Errors, non-finite steps, a stalled run and an ECC rise stop
every step (each saves first, exit 3); a collapse of a run's in-training screen stops that run alone. Evidence lands
under the campaign root: `monitor/heartbeat.csv`, `monitor/gates.jsonl`, `monitor/ecc_*.json`, `monitor/summary.json`,
`verdicts/` and `eval/`. `training/run_inputs.py` lists what the runs read (the trained renderers' cache entries and
labels, the probe and score frames, the Group 2 original checkpoint, the teachers, the campaign root) as the plan the
AWS lane stages:

```
python -m G2_benchmark.training.run_inputs <root>/campaign.json --out <root>/plan.json
sbatch -p aws --gres=shard:aws:12 -c 16 --mem=110G --time=3-00:00:00 -o <root>/logs/campaign_%j.log \
  --comment="plan=<root>/plan.json" G2_benchmark/sbatch/train_campaign_aws.sbatch <root>/campaign.json
```

An AWS node can place inputs only under the job owner's `/data/scratch2/<user>`, home and the team run folders; a
dataset under another account's `/data/scratch` is copied to a mirror there first, and the campaign file's `cache_root`
and `g2_root` point the runs at it (`--cache-root` and `--g2-root`; a resume records the move in `config.json` under
`relocations`). The aws QoS refuses a job without a time limit, so give `--time`.

Slices, CPUs, loader workers and memory per run come from the run's entry (`slices`, `cpus`, `workers`, `mem_gb`) or
the `CAMPAIGN_RUN_*` knobs; size the job to their sum plus one CPU. The gates' thresholds are the other `CAMPAIGN_*`
knobs at the top of `training/campaign.py`. `scancel <job>.<step>` stops one run with a save.

**The perception R2P gap** (`eval/r2p_gap.py`). From `eval.score`'s `per_frame.csv`, per eval set:
- each model's score per renderer and its gaps PT − Raster, RT − Raster and PT − RT;
- arm means over training seeds, and each arm minus a reference arm;
- intervals from `eval.summary`'s cluster block bootstrap with the same draws for every renderer, model and arm, so
  every difference is paired, plus each seed pair's own difference.

```
python -m G2_benchmark.eval.r2p_gap --per-frame <eval>/unet_ft/test/per_frame.csv \
  --arm baseline=unet_ft/base_s50,unet_ft/base_s51 --arm dr=unet_ft/dr_s50,unet_ft/dr_s51 --reference baseline --out <new>
```

**A camera stress test** (`eval/camera_model.py`, `eval.score --camera-model JSON`). Every scored image, of every
renderer, passes through one fixed camera before the models see it: exposure and gamma, an optics blur, motion blur,
vignetting about the frame centre, a stray-light veil, blooming, read and shot noise, banding, hot pixels and JPEG
(`CAMERA_DEFAULTS`, all neutral). Values are single settings, not ranges; each frame's draws are seeded by the camera's
seed and the row id, so a rescore gives the same images. The camera is written beside the results as
`camera_model.json`; score into its own eval root so the results stay apart from the unstressed ones.
