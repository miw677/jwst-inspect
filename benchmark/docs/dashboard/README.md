# Group 2 Experiment Dashboard

Our local dashboard supports G2-17 split visibility and G2-24 rendering/perception inspection. It is a development aid approved by Crystal and Chi Chun; scientific acceptance and the D2/D5 scope amendment remain separate.

For setup, access, everyday use and the source-code map, see the [user guide](USER_GUIDE.md).

## Contents

- [Start](#start)
- [Configuration](#configuration)
- [Selected Run Review](#selected-run-review)
- [Saved Outputs](#saved-outputs)
- [Splits And Protection](#splits-and-protection)
- [Policy And Flight References](#policy-and-flight-references)
- [Limits](#limits)

## Start

Use Python 3.11 or later with the pinned dependencies in `benchmark/src/dashboard/requirements.txt`. The workstation system Python 3.12 was verified with image decoding; the installed Python 3.11 sees incompatible system Pillow binaries and must use a compatible environment before overlays work. No framework, node build, Isaac import or GPU is needed to inspect saved results.

```bash
PYTHONPATH=benchmark/src python3 -m dashboard.cli inspect
PYTHONPATH=benchmark/src python3 -m dashboard.cli validate --overlay /path/to/local.json
PYTHONPATH=benchmark/src python3 -m dashboard.app --overlay /path/to/local.json
```

The default config starts empty. Copy the local example outside the checkout and configure permitted existing inputs. `G2_DASHBOARD_PORT` defaults to `8092`; `--port` overrides it. The server binds to loopback and rejects foreign Host headers. Use an SSH tunnel to the same local port, then visit `http://127.0.0.1:8092`. Follow the workstation student README for a scheduled CPU allocation when leaving the viewer running; no GPU resources are requested by the application.

The CLI `export --output /path/to/new/report.json` creates a new file, refuses overwrites and refuses writing into configured source roots. The browser downloads the same metadata report. Neither changes registry, dataset, model or capture files.

## Configuration

`benchmark/configs/g2_dashboard.json` is our central source/settings index, validated by `benchmark/interface/dashboard_config_v1.schema.json`. Each reference states its owner, purpose, source commit/hash and runtime qualification. Source hashes validate the personal checkout; they do not certify an old run or current deployment. Each setting documents the authoritative value source and rationale. Read-only deployment overlays may replace only data roots, registries, datasets and metric report lists. Unknown keys and out-of-root paths, including symlinks, are refused.

G2-17 policy remains in `benchmark/configs/split_registry.json`; compiled registries must carry their exact file hash. No allocation knobs are copied into the app. Read settings from actual run evidence, rather than assuming that latest defaults produced old images. Published scene versions and runtime/model pins require separate capture-time evidence.

## Selected Run Review

Choose a saved run in the sidebar, then browse image numbers directly. Image counterparts, saved overlays, recorded data-use counts, family membership, run notes and explicitly linked evaluation reports stay together. Report configuration uses `dataset_id`; reports without a link are not guessed into a run. The selected-run export includes only that run, its families and linked reports. Original aggregate scores retain their scoring subset and renderer; they do not become per-frame or Raster-transfer scores.

The Generate a dataset function combines guided settings, an optional lighting preview and explicitly enabled bounded capture. Our JWST v2 scene is hash-pinned and fixed in the workspace. The setup catalogue reads saved CLI manifests and checks telemetry availability for flight choices; it does not claim that replay is already qualified. Seeds, capture interval and camera profiles come from the recorded campaign/configuration, and output folders derive from our preparation convention. Full text entry is limited to the experiment name.

The Model setup tab is marked Design in progress. Its form and export endpoint are disabled; the retained implementation is not an available workflow. Proposed or unbound registries cannot become training eligibility through the UI. Existing development splits remain development-only; new flight data needs whole-flight grouping.

Benchmarking follows model selection and freezing: score the same reserved test captures across renderers, preserving preprocessing/class mapping, and report component metrics, renderer transfer and inference cost. Training and benchmark comparison are separate stages.

Download settings JSON saves selections and provenance without submitting a job. Start capture can submit the bounded randomized Factory runner when explicitly enabled. The separate optional lighting preview renders one angle on demand. Replaying an existing flight preserves its recorded policy/route, while a proposed new flight can name a Group 3 policy/configuration. The capture progress section shows job state, rendered counts, output location and logs. Reference settings remain available from the header.

## Saved Outputs

- **Factory:** choose `format: factory` and the dataset directory containing `rgb_rt_*.png`, `rgb_pt_*.png` and `semantic_segmentation_*.png`.
- **Flight:** choose `format: flight` and one episode directory with `step_*/frame.json`. Counterparts are `rgb_rt.png`, `rgb_pt.png` and family GT `component_ids.png`.
- **Triplet review:** choose `format: triplet_csv` and a directory with `frames.csv` columns `frame_id,raster_display,rt,pt`. Raster display images may be log-transformed previews; preserve that limitation in `scope`.
- **Raster counterparts:** an optional `raster_source` links a hash-pinned PR223 frame/archive index to an allowlisted raw HDR root. A hash-pinned pairing receipt must bind the selected RTX root and all frame IDs. The raw `.npy` buffers are read only when an eligible frame is viewed; the recorded fixed-gain log display contract produces a PNG in memory. Raw data and RT/PT PNGs stay unchanged. These previews do not establish photometric equivalence, full semantic alignment or model-input qualification.
- **Predictions:** an optional hash-pinned `prediction_index` JSON maps the exact capture key to renderer-specific PNG slots such as `prediction_rt`. Paths resolve within that dataset root. Declare GT and prediction class-map hashes; presence alone does not prove alignment or calibrated inputs.
- **Metrics:** each explicitly permitted development report is hash-pinned and retains its original scoring scope. Original aggregate reports are displayed separately from image selection. No renderer gap or per-frame score is invented from unmatched reports.

Integer-mask overlays use deterministic display colors without changing IDs, treating zero as transparent. Overlay rendering requires equal image sizes; Colorized Factory masks require their recorded segmentation_classes sidecar; unknown/background IDs remain transparent. Missing or incompatible outputs produce errors. Base, mask and optional class-map hashes are returned in the source header (combined digest for an overlay). RGB files are served byte-for-byte without a server cache. Partial inventories are discarded if dataset validation fails.

## Splits And Protection

The bridge reuses the canonical G2-17 `validate_registry` function. It never compiles or allocates a new registry. Dataset-to-family bindings must identify an existing family in a valid pinned registry. Unbound datasets require explicit `development_review` access and display unknown lineage rather than imply acceptance or independence. Dataset prior-use declarations remain configured evidence, not an inferred clean history.

Optional hash-pinned legacy split files map capture keys to original roles. Legacy test, final_hidden and quarantined content is withheld. Protected rows contain permitted identity/status only: no image slots, overlays or per-frame scores. The service enforces this for direct API calls and exports. Missing registry bindings fail closed. Existing report access is independently declared and must not point at protected raw evaluations. Reviewing an existing published development aggregate does not reserve any untouched test data.

## Policy And Flight References

Group 3's `policy_registry.py` declares scripted, BC and PPO integrations. `run_config.py` owns shared resolved CLI/dashboard settings. Scripted controller code consumes guidance from the environment's NBV or regional planner; a route is not necessarily a fixed waypoint file. The recorder retains resolved config, mission/runtime metadata and actual step history. Our `policy_trajectory` config references these sources without executing or copying their physics/controller logic.

Store run-specific policy/flight metadata in the dataset's `policy` object, citing recorded evidence. Include policy, inspection mode, seed, capture cadence, resolved config/manifest hashes and checkpoint hash where applicable. Keep intended planner settings distinct from actual camera/body poses. Flight execution uses a private pinned runtime snapshot and our owned capture adapter, as described below.

## Limits

Run `G2_DASHBOARD_REVIEW=/path/to/permitted/local.json PYTHONPATH=benchmark/src python3 -m unittest discover -s benchmark/tests/dashboard -v` to exercise the real retained-data paths. The review overlay must include development images with GT, protected/unknown split rows, a real registry and metric report; these checks are skipped when no real-data overlay is supplied. Basic empty-config and refusal checks run without one.

Split editing, training and model inference remain disconnected. Randomized Factory capture is available only through its explicit enable flag and measured bounds. Split proposal/diff support remains a later increment. Internal operational scope amendments remain in our implementation planning and are not shown in app reference settings. The viewer does not demonstrate operational sensor integration, GT alignment, calibrated renderer equivalence, model transfer or CPA closure.

### Capture control panel

Experiment identity and the locked scene are a compact header; Reference settings carries the scene file and manifest pins. Camera setup is derived from the selected view source and retained in the downloaded draft; there is no separate camera-type selector. Randomized captures can retain the template distance or request a minimum/maximum radius in metres from the target bounding-box centre. The range is retained in settings, exports and native camera metadata; framing checks can narrow the accepted distribution. For close views, an explicit partial-target framing option preserves clipping and minimum occupancy while permitting the target to extend outside the image; template framing remains the default. Flight and fixed preview distances are unchanged. Output resolution remains an independent draft choice. Resolution presets include Full HD, square 1080, inspector native and 4K, plus custom integer dimensions with a minimum of 1080 pixels on each axis. Execution must regenerate calibration and match aperture to aspect ratio, never stretch saved captures. Seed is a numeric input defaulting to 50. Randomized capture budget is a positive-integer input defaulting to 100 views. Reusing a recorded flight starts a new simulation from its settings; it does not replay historical poses.

Timing separates interval value, simulation steps/seconds and flight duration. Seconds convert through the recorded simulation timestep and must resolve to whole steps; the displayed target is not a promise of valid frames. Render choices include matched outputs. PT sampling is inherited from the source configuration; no sampling control is exposed. Lighting allows source settings, a Sun-only candidate or directional fixed-fill requests; the six preset multipliers are parsed from the hash-pinned Group 3 isaac_lighting.py without importing simulation code. Exposure offsets are separate from illumination. New controls are non-executable requests saved as g2_generation_setup_draft_v3; they do not establish backend support or scientific qualification.

The historical Raster reference button is removed. The lighting probe is a separately enabled, bounded real rendering capability described below.

### Distance investigation (configuration unchanged)

The retained v2 production configuration at /data/groups/benchmark/runs/group1_v2_10k_11173_evidence/production_10000/group1_smoke.yaml specifies relative distance scales 1.5–4.0. generation/factory/camera.py multiplies those scales by the largest dimension of the target bounding box, measured from its center, before framing rejection. The candidate frame_0000.json reports a 28.3627153573 m largest dimension, giving approximately 42.54–113.45 m configured sampling for those bounds. This is not an aggregate measurement of accepted camera distances.

The CLI reference flight 20261016_2023_scripted_webrtc_6765/metrics/manifest.json has mission standoff 27.3952788287 m, keep-out 19.6903566581 m, maximum range 41.0929182431 m and approach-start range 35–40 m. Its policy/planner uses the mission task origin; these nominal values are not measured trajectory extrema and are not automatically interchangeable with Factory target-bounds distance.

Crystal reports Group 3 feedback that randomized views can be too distant. A separate closer-view candidate should reference the mission standoff, check target centers and collision clearance, and explicitly choose between whole-spacecraft and component-focused partial framing. The current requirement to keep the target fully visible can reject useful closer views. Preserve v2 and its split; no distance or framing configuration was changed in this UI update.

Output defaults to `/data/scratch/{username}/benchmark/scene_check/{experiment_name}/`, resolved using the workstation account running the dashboard. The experiment name is normalized to a safe folder name. This is a draft destination; downloads do not create folders.

Capture settings use a compact shared row for resolution, matched render outputs, seed and randomized budget. Flight timing and custom dimensions expand in that same panel. Calibration and exposure explanations are collapsed notes; responsive layout stacks fields on smaller screens.

### Real lighting probe (explicit opt-in)

Start the loopback server with `--enable-lighting-probe` to permit one scheduled GPU probe at a time. Without the flag, all POST requests remain blocked. This flag enables only `/api/probe`; randomized dataset submission requires its own `--enable-dataset-capture` flag. Training, inference and split mutation remain disconnected. Flight capture uses its separately enabled endpoint. The endpoint requires the exact local Host, same-origin Origin and a per-process token, limits request size, and validates numeric bounds and enrolled pose IDs. Browser input cannot select commands, runtime paths, resource requests or source assets. The source-controlled `lighting_probe` config pins the development fixture and sets runtime executables, maximum measured resolution and the prior-probe resource plan. Other users must enroll readable fixture/runtime paths in trusted configuration; the output account resolves from the server process, not browser text.

Choose an explicit reference pose (frames 0, 24 or 49 of the earlier 50-view held-triplet run). Rendered pixels are **new**, not copied from that run. The fixture is a fixed composed JWST v2 / inspector scene with the authored Group 3 wrapper, not a new randomized view or a replay of a live flight. The probe applies the selected resolution with matching vertical aperture, records the new calibration, and applies source-authored lighting, Sun-only lighting or six fixed-fill multipliers before the held capture. Source exposure is currently required; requests for manual exposure are refused. Seed, dataset budget and flight-policy settings do not choose or generate a probe pose.

Each job renders all three arms with PT 128 samples using the existing Factory viewport path and published Raster worker. It validates the final held triplet and image/buffer hashes. Raster display uses a fixed scale from the same reference pose across lighting candidates; it never recomputes a per-candidate brightness percentile. RTX and Raster display transforms still differ; comparisons are diagnostic, not calibrated RGB equivalence, GT qualification, production-dataset acceptance or improved model transfer.

Requests, source pins, scheduler plan, job script, logs, native receipts, raw buffers, display images and result hashes go under `/data/scratch/{username}/benchmark/scene_check/{experiment_name}/lighting_probe_{id}/`. Current-job tracking is kept under `scene_check/lighting_probes/`; the first integration probes also used that tracking root for their outputs and remain there as historical evidence. The status panel reports queue/running/failure and exposes newly generated images only after validation. The default 15-minute limit and six-shard/one-view resource envelope reference the earlier native 2464×2056 capture measurement (job 23555); larger resolutions require a new sizing measurement rather than silently reducing requested pixels. No automatic job retry occurs. Existing dataset files are untouched.

### Start capture and settings download

The lighting preview is visibly **optional**, collapsed by default, and is not a prerequisite for Start capture. Its angle labels describe camera choices, not old images to review. The image area says **Newly rendered preview images** and identifies the last submitted resolution and lighting. Current controls do not alter completed images until another preview is rendered. For randomized source lighting, the preview uses Sun-only illumination to match the v2 base lighting instead of the authored flight-wrapper fills.

`Download settings JSON` saves `g2-capture-settings.json`: experiment name, view source, fixed scene/version/hash pins, seed, budget or cadence, resolution, renderer choices, lighting/exposure requests and available flight/policy provenance. It is a non-executable settings record, not rendered data, a training package or an accepted run. Some planning choices remain unsupported by execution; Start capture validates current runtime capabilities separately.

Use `--enable-dataset-capture` to enroll the `/api/capture` endpoint. It shares the exact same-origin/Host/token boundary as the probe, with its own token and one active dataset job. Server-controlled configuration pins the retained v2 Factory template, semantic/material contracts and runtime. Browser input cannot pick commands, asset paths or resource requests. Current execution supports **randomized views with matched RT/PT**, source exposure and resolutions within the measured inspector-native pixel envelope. Raster is optional. The initial configured caps are 100 views for RT/PT and 40 with Raster; larger requests need sizing before enrollment. Flight replay/new-flight setup can still be saved to JSON, but their Start action is disabled with an explicit explanation.

The capture worker creates a fresh overlay of the pinned JWST v2 scene, retains Factory's original scene-relative camera-distance and framing settings, applies the selected seed/resolution/lighting, then uses canonical Factory generation for RGB, semantic labels, depth, boxes and frame metadata. It preserves the configured bbox refinement stage. Fixed fills copy authored distant lights from the pinned Group 3 composition into the new local overlay; original assets are untouched. The run-local overlay disables collision/rigid-body simulation and pauses the timeline for static image capture; `static_physics_scope.json` records these overrides. This preserves geometry/materials and does not implement flight dynamics. PT remains 128 spp. Optional Raster captures are requested from the same paused camera state and complete before releasing the native freeze. Run-level calibration matches resolution/aspect ratio. Ordinary Factory runs omit the opt-in `dashboard_capture` hook and retain their prior behavior.

Artifacts go to `/data/scratch/{username}/benchmark/scene_check/{experiment_name}/capture_{id}/`, with source snapshots/pins, request, resolved configuration, scheduler plan, telemetry and logs. The nested Factory output contains the dataset and per-frame checkpoints. UI completion requires verified native checkpoints and, when requested, held Raster completion. This is a development capture, not split allocation, dataset promotion, appearance qualification or model acceptance. No automatic retry or resume is performed; failed attempts and complete/partial artifacts remain for diagnosis.

Preview history is not a review feature: a fresh page does not automatically load the last completed preview. A newly submitted preview, or a still-running preview reattached after refresh, displays its newly rendered images when it completes.

### Workstation Slurm export

`Export Slurm job` downloads a ZIP containing the selected settings, hash-bound campaign manifest, `submit.sh` and workstation instructions. Downloading has no scheduler side effect. The endpoint uses the capture enable flag and the same Host/Origin/token checks. Current export supports randomized matched RT/PT with optional Raster, source exposure and the existing resolution envelope. `dataset_capture.max_campaign_frames` configures the campaign limit; the smaller per-job RT/PT and Raster limits are unchanged.

After extracting into a personal workstation directory, use `bash submit.sh --plan`, then `--submit`; use `--status` to inspect outputs and `--resume` to explicitly restart unfinished chunks. The launcher requires a matching personal checkout (default `$HOME/jwst_inspect`, overridable with `G2_REPO`), readable pinned inputs and executable configured runtimes. It refuses changed code or pins. Assets, Python environments and model weights are not bundled; paths currently include development-owner scratch references and require enrollment/access checks before other-account reuse.

The launcher submits bounded GPU jobs linked by `afterok`, with invalid dependencies cancelled, so only one chunk runs at a time. Each job retains the existing measured/projected resource plan and creates fresh source snapshots and outputs. Seed is the requested uint32 seed plus chunk index modulo uint32 range. Native frame numbering restarts within each chunk: chunk identity must accompany it. This sequence differs from one monolithic same-seed Factory run. A campaign is not a set of independent flights and does not allocate a model split.

Completed chunks are revalidated against native checkpoints before skipping them on resume. Incomplete chunks receive fresh attempt directories; partial attempts remain intact. Resume operates at chunk boundaries, not within a partial frame stream. A launcher lock prevents concurrent submissions from the same export. An ambiguous submission outcome prevents blind retries and requires reconciling the saved attempt with scheduler state. The manifest cannot change after submission. `submission.json` records job IDs/attempts and output paths; `--status` writes `datasets.json` for later enrollment through the existing Compare data overlay. Compare does not automatically import campaign results.

Sizing remains based on small real captures and conservative per-job projections; a 10K campaign is not scale-qualified. Inspect the first chunk's timing and checkpoint evidence before continuing a large campaign; the export README documents scheduler inspection and control. No large campaign is launched as part of export verification.

### Flight capture through Group 3

The dashboard now delegates new flight capture to the personal checkout's existing `launchers.run_cli`, rather than implementing a second simulator. `flight_capture` in the reference config names the package, Python runtime, step cap and tracking root. Start capture runs Group 3's dry-run preflight before starting its managed CLI with `--wait`; Group 3 owns GPU sizing, Slurm submission and session closure. The same controls export `flight.json`, settings, `submit.py` and instructions for direct workstation use. The exported launcher refuses accidental repeat submission. Source files are pinned; recorded configurations are copied only from enrolled, hash-checked flight manifests.

Our owned adapter adds held Raster and explicit lighting overrides to the copied flight runtime; see Group 2-owned flight capture below. Scripted policy is directly available. BC/PPO require a compatible checkpoint and are not covered by the scripted capture verification. Reusing a recorded flight starts a new simulation from saved settings.

### Model settings and Slurm export

Model setup and its HTTP export endpoint are currently disabled and labeled Design in progress. The following describes the retained implementation for later review, not an available dashboard function. Architecture, model/backbone variant, initialization and recipe are separate controls. Compact U-Net supports random or compatible segmentation-checkpoint initialization; DeepLabV3/ResNet-50 also supports a pinned pretrained backbone. Choosing a recipe fills editable hyperparameters without changing architecture or initialization. The current runtime reuses the maintained perception baseline for training; fine-tuning strictly loads the selected segmentation state dict with a fresh optimizer, and evaluation scores only the selected validation or development-test role through the shared metric implementation.

Datasets may come from the catalogue or an explicit workstation path. Split source may be recorded, another JSON membership table, or a proposal. Counts are expectations, not allocation commands. Proposals export but cannot execute until a concrete membership table exists. Current runnable layout is prepared Factory RGB, semantic PNG and label-sidecar files. Raw flight captures require a compatible data-preparation step; a directory path alone does not convert them. Raster inputs require prepared `rgb_raster_*.png`, not diagnostic HDR previews. A shared frame split keeps renderer counterparts together. Whole-flight/family grouping additionally requires a frame-to-group map, checked for cross-role leakage.

The ZIP contains settings, source pins, `submit.sh`, `model.sbatch` and pending-requirement instructions. Custom paths are not read by the HTTP exporter. On the workstation, `--plan` verifies exact split counts, input files, group membership, weight hashes, source hashes and the supplied measured GPU plan. Protected/unknown eligibility and registry-bound datasets are refused by this split-file launcher rather than overridden. `--submit` schedules the model only after preflight; it writes a submission receipt and refuses repeat submission. Runtime paths and semantic-contract references are centralized in `model_workspace.runtime`. CPU/memory/time fields are requests; they are not presented as measured model sizing. No model GPU job was run in this dashboard-change verification.


### Group 2-owned flight capture

Navigation follows Generate a dataset, Set up a model, then Review and benchmark. Model setup is unavailable while its design is in progress.

The owned capture adapter lives in `benchmark/src/generation/flight/`; `UPSTREAM.json` records the source of the adapted code. Flight exports pin the local Group 3 runtime files, copy them into a private per-package `flight-runtime/`, and install our capture adapter and the canonical frozen Raster helper there. The upstream checkout is not modified. `runtime-pins.json` detects later snapshot changes. No Group 3 PR or merge is required to revise our adapter; policy/dynamics and published assets remain explicit dependencies.

All renderers observe the physical camera under the existing physics/time guard. The camera's vertical aperture follows the selected resolution's aspect ratio in its active session layer. Lighting can retain source values, select Sun only, or apply the six fixed directional-fill multipliers. Source exposure remains required. These settings do not change the flight policy's observation model or its navigation camera.

With Raster selected, the adapter retains a composed USD snapshot and RTX pair, renders nvdiffrast before releasing the freeze, checks camera/state identity, and seals the triplet only after the native guard passes. Each frame record links the Raster packet and completion receipt. Raw HDR and backend-local Raster semantics are retained; the paired RT component masks remain the family GT. Raster HDR is not asserted to be calibrated RGB or equivalent to indirect illumination.

Recorded settings create a fresh flight. Output remains in the account's scratch experiment folder. Dataset/model acceptance, split assignment and large-run throughput qualification remain separate.

Fill controls are normalized to each source light: 1× preserves its authored intensity, including the wrapper’s original directional weighting. Restoring source fills sets every multiplier to 1×. Flight job time limits project from the retained two-view triplet cost, selected pixels and capture count with configured headroom. A configurable cold-start floor and scheduler warning reserve also apply, including for existing personal configurations; see AGENT_HANDOFF.md for the timing keys and fresh-plan requirement. This is not large-campaign qualification.
