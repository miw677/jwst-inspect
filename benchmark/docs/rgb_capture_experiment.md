# RGB Capture Experiment

## Purpose

Test whether capture settling, exposure or tone mapping explains dark RT images and clipped highlights. The notebook calls the existing generation launcher and image-quality checker, retains all required artifacts, and compares matched camera records. It does not compare RT bytes with PT bytes or enforce RGB reproduction.

## Criteria

Chi Chun agreed to spacecraft coverage at least 0.5%, spacecraft nonblack pixels at least 80%, and median spacecraft brightness at least 16/255. Near-white spacecraft pixels at most 2% and nonblack background pixels at most 2% are accepted for now and may be revised with a recorded decision. The experiment changes none of these limits. The original whole-image nonblack floor is a distinct launch check.

## Trial Design

Select the shortest contiguous prefix of the retained reference run containing its first brightness failure. This preserves frame IDs and the camera generator. The full diagnostic mode renders every selected frame for the baseline, extra settling updates, half and double baseline film ISO, and Reinhard tone mapping. Each trial changes one factor, using the same seed, resolution, scene, materials and diagnostic lighting. This is a diagnostic slice, not a reduced acceptance run.

The pinned Isaac Sim container's `omni.rtx.settings.core` post-processing UI defines ACES as operator 6 and Reinhard as operator 2. Read baseline settings at runtime, derive ISO factors from that value and fail if auto exposure is enabled. Capture receipts record global settings and authored camera/render-product exposure settings before and after capture; global-setting retention alone is not proof of causal effect on pixels. Inspect the measured images as well.

## Execution

Use the existing `jwst-dt` environment, with versions recorded in `notebooks/diagnostics/rgb_capture_requirements.txt`. Run the notebook inside a CPU Slurm allocation; each rendering trial submits its own two-shard GPU job through `sbatch/rgb_capture_trial.sbatch`. Do not execute the GPU renderer on a login session.

```bash
export JWST_REPO="$HOME/jwst_inspect"
export RGB_EXPERIMENT_ROOT="/data/scratch/$USER/benchmark/rgb_capture/$(date -u +%Y%m%dT%H%M%SZ)"  # or under /data/groups/benchmark/runs/ to share it
jwst-nb check benchmark/notebooks/diagnostics/rgb_capture_experiment.py
jwst-nb build benchmark/notebooks/diagnostics/rgb_capture_experiment.py
sbatch --output="$HOME/rgb-notebook-%j.log" benchmark/sbatch/rgb_capture_notebook.sbatch "$RGB_EXPERIMENT_ROOT"
```

The CPU submission executes the generated notebook end to end with the configured `jwst-dt` environment, retains a failed notebook if execution raises, and exports readable HTML after complete execution. Existing executed notebooks cannot be overwritten; use `--output-name` to name a new evidence snapshot when reviewing cached results. `RGB_RUN_MODE=full` is the default diagnostic plan; `test` uses a minimal structural smoke and is not equivalent evidence. Configurable notebook controls include `RGB_TRIAL_FRAMES`, `RGB_WARMUP_UPDATES`, `RGB_ISO_FACTORS`, `RGB_TONE_OPERATOR`, `RGB_RESOLUTION`, `RGB_SEED`, `RGB_SUN_SCALE`, `RGB_FILL_SCALE` and `RGB_POLL_SECONDS`. Changing controls requires a new attempt root. Complete trial results are reused visibly; recorded jobs are reattached rather than blindly resubmitted. Failed jobs remain failed. The notebook records renderer failure separately from image-quality failure, then can continue distinct planned trials. An explicit RTX resource-descriptor fatal error triggers cancellation of that job and preserves an incident record; a merely slow job is not cancelled.

The normal generation path is unchanged unless a capture-experiment JSON is explicitly passed to preparation. The opt-in `renderer.capture_experiment` configuration accepts `enabled`, nonnegative `warmup_updates`, and supported numeric `settings`. Unsupported setting paths or missing runtime settings fail; changed settings after capture produce a failed receipt and stop generation. No validator limits are exposed through this configuration.

## Evidence And Interpretation

The initial execution record is `/data/scratch/chuang/benchmark/rgb_capture/20260920T234902Z`; the continuation is `/data/scratch/chuang/benchmark/rgb_capture/20260921T000919Z`. The continuation transparently reuses successful baseline/warmup controls through `reused_evidence.json`, because neither requests a setting write and the later redundant-write guard does not affect their code paths. Each trial retains its immutable source/config bundle, rendering log, settings receipts, telemetry, Slurm accounting, launch result and original quality report. The notebook saves per-frame CSV, matched camera verification, original-image comparisons and a final summary. A quality failure remains a failure even when the notebook finishes normally.

Review dark detail, highlight detail and background before selecting a candidate. A better diagnostic count is not enough for acceptance: freeze a candidate and validate a fresh full run before claiming success. This experiment does not close A3, formal repeatability or the 10k candidate.

## Renderer Incident

The first half-ISO trial (job 5977) reached 20 completed frames before RTX reported `Out of resource descriptors`. A retry with a redundant-setting-write guard (job 5981) reached 24 completed frames and reported the same fatal error. Both failed renderer allocations were cancelled after the fatal message and stalled frame output were observed. Their partial outputs and executed failure notebooks are retained. Neither trial supplies a complete quality verdict. The guard avoids unnecessary setting writes but is not a proven fix for descriptor exhaustion.

Do not substitute either partial trial for the planned full diagnostic slice, and do not lower frame counts to hide the failure. Continue the distinct predeclared double-ISO and tone-mapping trials while keeping this stability finding open. Default production rendering remains unchanged without the opt-in capture configuration.

## Exposure Rationale

Basic photography knowledge helps interpret this experiment. ISO, exposure duration and aperture jointly affect brightness. The ISO factors are a controlled one-stop bracket around the measured baseline, not a recommendation to adopt a particular camera. See [Nikon's ISO explanation](https://www.nikonusa.com/learn-and-explore/c/tips-and-techniques/understanding-iso-sensitivity) and the [OpenUSD camera exposure model](https://openusd.org/dev/api/class_usd_geom_camera.html).

[NVIDIA's camera documentation](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/cameras.html) distinguishes exposure attributes from motion-blur and depth-of-field controls, and explains camera-level precedence. The actual baseline receipts record ISO 100, exposure time 0.02 seconds and exposure f-stop 5. Keep those distinctions explicit: a brighter simulated image is not proof of a calibrated physical sensor or realistic ISO-dependent noise.

Agree a camera/sensor preset with Chi Chun using the intended observation, motion, focus, noise and dynamic-range requirements. Then validate that preset. [Tone mapping](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx_post-processing.html) controls how rendered brightness is encoded for display; test its effect on saved pixels and useful detail, rather than assuming a global setting guarantees the desired output.

## Measured Results

| Trial | Complete Quality Result | GPU Job |
|---|---|---|
| Baseline, ISO 100 / ACES | 21/28 pass | 5973 |
| Extra settling | 20/28 pass | 5976 |
| Half ISO, 50 | Incomplete renderer failure; no complete quality verdict | 5977, retry 5981 |
| Double ISO, 200 | 17/28 pass | 5989 |
| Reinhard, ISO 100 | 21/28 pass | 5992 |

The baseline flags the same seven views as the corresponding prefix of the prior 200-frame evidence. Double ISO removes all nonblack/median-brightness failures in this slice but increases clipping failures (nine RT and eleven PT). In the dark review view, RT nonblack coverage changes from 77.53% to 81.95%; this is a brightness/clipping tradeoff, not an overall fix. Extra settling does not improve the observed pass count. Reinhard retains the requested runtime setting but does not improve the observed pass count; the reviewed matched images look very similar. Do not infer that another tone curve would solve the problem or that this setting necessarily controls every stage of saved-image encoding.

All four completed render trials pass generation and schema checks. Matched camera records, camera/randomization configurations and scene-overlay bytes agree across those trials. The five quality limits remain unchanged. No candidate passed the full diagnostic slice, so no 200-frame confirmation or larger run was submitted. The descriptor-exhaustion issue and the physical camera/sensor preset remain open.

Evidence: the continuation's `summary.json`, `quality_by_mode.csv`, `matched_views.json`, per-trial `quality.json`, `result.json`, `accounting.txt` and capture receipts. The original GPU-trial notebook is `rgb_capture_experiment.gpu_trials.ipynb`; the final review notebook reuses those recorded results explicitly and adds the sourced exposure explanation. Notebook elapsed time for the cached review is not GPU study time; use the per-trial scheduler records, including both failed allocations.
