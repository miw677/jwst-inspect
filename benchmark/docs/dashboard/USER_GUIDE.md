# Group 2 dashboard: user and developer guide

The dashboard configures synthetic capture jobs and reviews saved results. Tabs follow **Generate a dataset → Set up a model → Review and benchmark**. Model setup is **Design in progress**; its controls and HTTP export are disabled.

## Access and sharing

The preview address `http://127.0.0.1:8092/` is a laptop-local address, not a team website. Sending that URL alone does not give another person access. The browser, SSH tunnel and workstation server are three separate processes.

For normal use, each member runs a server from their own workstation checkout and tunnels to its port. Jobs run as that member and output goes to their scratch folder. Do not share a capture-enabled server as though each browser has its own identity: it runs jobs as the server owner. The HTTP token protects local requests; it is not multi-user authentication.

No firewall change, public hosting or administrator permission change is needed for this SSH workflow. Each member needs their own existing workstation SSH access, repository access, readable inputs and Slurm allocation rights. Never share credentials.

### Get the code

Use the personal Git Temu checkout at `~/jwst_inspect`, not a published shared source tree. Before the dashboard PR is merged, obtain its published head branch/commit from the PR. After merge, update from `canonical/main` following the repository workflow. Unpushed local changes are not available merely because a preview server is running.

Do not reset an existing checkout with local work. Follow the repository `CONTRIBUTING.md` for obtaining the branch in a personal checkout.

### Prepare dependencies and configuration

On the workstation:

```bash
cd ~/jwst_inspect
python3 -c 'import jsonschema, PIL, numpy'
```

The viewer uses Python 3.11 or later with compatible packages; system Python 3.12 was exercised on this workstation. If imports fail, create a personal virtual environment and install `benchmark/src/dashboard/requirements.txt`. Do not modify shared environments. Rendering additionally needs the configured Isaac, Factory and nvdiffrast runtimes; installing viewer dependencies does not install those.

Keep your deployment configuration outside Git:

```bash
dashboard_root="/data/scratch/$(id -un)/benchmark/dashboard"
mkdir -p "$dashboard_root"
cp benchmark/configs/g2_dashboard.json "$dashboard_root/config.json"
cp benchmark/configs/g2_dashboard.local.example.json "$dashboard_root/data.json"
```

Edit `config.json` for trusted executable paths, capture fixtures and asset pins. Edit `data.json` for readable datasets and reports. A local data overlay can replace only `data_roots`, `registries`, `datasets`, `metric_reports` and `setup_sources`; runtime paths belong in the full config passed with `--config`.

Add the fixed scene's asset directory to `data_roots`, along with only the actual dataset/record directories you want to inspect. Each dataset entry names its format, root, split provenance and eligibility. Use the JSON schema and an existing reviewed enrollment as references; do not invent a split hash or mark unknown data eligible. Empty datasets give an empty review catalogue.

Check configuration from the personal checkout:

```bash
PYTHONPATH=benchmark/src python3 -m dashboard.cli validate \
  --config "$dashboard_root/config.json" --overlay "$dashboard_root/data.json"
PYTHONPATH=benchmark/src python3 -m dashboard.jobs check \
  --config "$dashboard_root/config.json" --overlay "$dashboard_root/data.json"
```

`jobs check` reports input hash/path readiness by feature. It reads no image buffers and submits no jobs. A passed path check is not proof of rendering or another account's access.

**Current development-profile limitation:** rendering fixture/interpreter defaults use explicit `/CONFIGURE` placeholders. The original development fixture has owner-only access. Teammates cannot use those features unchanged. Enroll a readable, hash-bound prepared fixture and update its dependent paths; do not remove the hash checks or open all of Crystal's scratch directory. The Raster Python environment is also an explicit development dependency. Flight capture uses a pinned copy of the flight runtime and published/runtime assets; those dependencies must be available to the receiving account too. Team-readable evidence or fixtures should be retained through the team workflow. No independent recipient execution is claimed yet.

### Start the workstation server

Choose an unused port; this example uses 8093. The CPU job serves the UI and files, not model or rendering computation.

```bash
cd ~/jwst_inspect
dashboard_root="/data/scratch/$(id -un)/benchmark/dashboard"
dashboard_port=8093
sbatch --parsable --partition=cpu --cpus-per-task=2 --mem=2G \
  --time=02:00:00 --job-name=g2-dashboard \
  --output="$dashboard_root/server.log" \
  --wrap="cd $HOME/jwst_inspect && PYTHONPATH=benchmark/src python3 -u -m dashboard.app --config $dashboard_root/config.json --overlay $dashboard_root/data.json --port $dashboard_port"
```

This starts read-only. To enable generation, append `--enable-dataset-capture` to the Python command after verifying the capture configuration. That flag enables randomized and flight capture/export. Add `--enable-lighting-probe` only when its fixture is ready. Each render job obtains its own Slurm GPU allocation; the server's CPU allocation does not authorize GPU use.

Save the printed server job ID. Check `squeue -j JOB_ID` and `tail "$dashboard_root/server.log"` for “Dashboard ready”. Use the chosen personal virtual environment's Python path instead of `python3` if applicable.

### Connect from a laptop

In a laptop terminal, using your configured workstation SSH alias:

```bash
ssh -N -L 8093:127.0.0.1:8093 jwst
```

Leave that terminal open, then open `http://127.0.0.1:8093/`. Keep the laptop and workstation ports the same: the service checks Host and Origin against its configured port.

A page refresh is enough for HTML/JavaScript/CSS changes. Restart your server after changing Python code or configuration. Reconnect the tunnel if SSH disconnects. Restart the CPU server job when its allocation ends. Stop only your own server with `scancel JOB_ID`; stopping the server is not a capture-job cancellation mechanism. Inspect active GPU jobs separately before stopping them.

## Use the dashboard

### Generate a dataset

- Name the experiment and choose **Randomized camera views**, **Capture a new CLI flight**, or **Reuse a recorded flight’s settings**.
- Randomized views use Factory camera sampling. A flight uses its policy/playbook and records the actual camera state. Reusing settings starts a new simulation; it does not replay historical poses exactly.
- For flights, choose a policy/playbook and any component focus. Scripted capture was exercised. BC/PPO need compatible checkpoints and have not been covered by that scripted verification.
- Select resolution, seed, and either a randomized view budget or flight cadence/duration. Camera aperture/calibration follows aspect ratio. The scene is fixed by Group 2; source details are in Reference settings.
- Keep matched RT and PT selected; add Raster (nvdiffrast) if needed. With flight Raster, all three render inside the same physics freeze.
- Choose source lighting, Sun only, or fixed fills. Each fill slider is relative to that source light: 1× keeps its intensity, 0× turns it off. **Source exposure is currently required**; manual exposure is not implemented.
- The optional lighting preview renders new images at a chosen diagnostic pose. It is not a flight-policy preview and is not required before capture.
- **Download settings JSON** records choices and provenance; it does not render.
- **Export Slurm job** packages those settings and the workstation launcher. Downloading does not submit.
- **Start capture** launches the selected supported workflow. Check the progress panel and retained logs. An error or missing completion receipt is not success.

Outputs default to `/data/scratch/<account>/benchmark/scene_check/<experiment>/`. Flight frame records link actual pose, calibration, GT, lighting and optional Raster packets. Raster retains raw HDR and backend-local semantic IDs; those IDs are not the shared component-family GT. Do not treat diagnostic RGB display transforms as calibrated training RGB.

Long randomized campaigns use bounded chunks and the exported resume instructions. Flight time limits are projections from small measured captures, not qualification of a large campaign. Review the first completed outputs before a large experiment.

### Review and benchmark

Choose an enrolled saved run. Browse matched renderer views and available GT/prediction overlays. Split use, flight/family metadata and linked reports belong to the selected run. Protected or unassigned records may show metadata only.

New captures are not automatically enrolled. Add their supported dataset entry and provenance to your data overlay, validate it, and restart the server. Review reads existing evidence; it does not train a model, create a split, or produce a new benchmark result.

### Set up a model

This is an unavailable design preview. Training, fine-tuning and model exports are disabled. Existing saved reports can still be reviewed. Split editing and model selection remain outside the active dashboard workflow.

## Use from an AI agent or terminal

An agent can inspect the catalogue, export reports, and create capture job packages without a browser:

```bash
PYTHONPATH=benchmark/src python3 -m dashboard.cli inspect --config /absolute/path/config.json --overlay /absolute/path/data.json
PYTHONPATH=benchmark/src python3 -m dashboard.cli export --config /absolute/path/config.json --overlay /absolute/path/data.json --output /absolute/path/new-report.json
PYTHONPATH=benchmark/src python3 -m dashboard.jobs export --config /absolute/path/config.json --settings /absolute/path/capture-settings.json --output /absolute/path/new-capture.zip
```

Use the settings JSON downloaded by the UI or author the same contract. Both export paths refuse overwriting an existing output. Capture export creates no GPU job.

For a new scripted flight, the essential settings are:

```json
{
  "name": "flight-check",
  "viewpoint_source": "new_flight",
  "policy": "scripted",
  "playbook": {"id": "whole-spacecraft"},
  "resolution": [1920, 1080],
  "seed": 50,
  "episode_steps": 100,
  "capture_interval_steps": 50,
  "renderers": ["rt", "pt", "raster"],
  "lighting_condition": "recorded",
  "exposure_offset_ev": null
}
```

Extract the ZIP into a new personal workstation directory and keep its files together. Follow its README:

| Package | Inspect without submitting | Submit | Inspect/resume |
|---|---|---|---|
| Randomized campaign | `bash submit.sh --plan` | `bash submit.sh --submit` | `--status`, `--resume` |
| Flight | `python3 submit.py --plan` | `python3 submit.py --submit` | `python3 submit.py --status RUN_ID` |

Run from the matching personal checkout; `G2_REPO` can override its default `$HOME/jwst_inspect` location. The package verifies source hashes. After code changes, export a new package; do not alter hashes to bypass a mismatch. A flight package refuses repeat submission. Inspect an uncertain task before making another package; do not duplicate an active run.

Agents must follow the repository instructions and retain logs. Browser/API access does not remove scheduler, pin, split or ownership checks. No model CLI workflow is exposed by this dashboard while its design is pending.

## Where to change the code

All paths below are relative to the personal checkout.

| Area | Source |
|---|---|
| Page structure, labels and tab order | `benchmark/src/dashboard/views/index.html` |
| Controls, settings serialization and progress UI | `benchmark/src/dashboard/views/app.js` |
| Layout and styling | `benchmark/src/dashboard/views/style.css` |
| Loopback HTTP routes, origin/token checks and enable flags | `benchmark/src/dashboard/app.py` |
| Central settings and upstream references | `benchmark/configs/g2_dashboard.json` |
| Config schema and validation | `benchmark/interface/dashboard_config_v1.schema.json`, `benchmark/src/dashboard/config.py` |
| Saved-run inventory, image access and split protection | `benchmark/src/dashboard/catalog.py`, `service.py`, `splits.py` |
| Policy/playbook and recorded-flight catalogue | `benchmark/src/dashboard/setup_catalog.py` |
| Flight validation, runtime snapshot, launch/export/status | `benchmark/src/dashboard/flight_capture.py` |
| Owned live camera/lighting/Raster adapter | `benchmark/src/generation/flight/` |
| Frozen Raster packet and receipt contract | `benchmark/src/generation/factory/frozen_raster.py` |
| Randomized job validation and native worker | `benchmark/src/dashboard/capture.py`, `capture_worker.py` |
| Randomized Slurm campaign/resume | `benchmark/src/dashboard/slurm_export.py` |
| Optional lighting preview | `benchmark/src/dashboard/lighting_probe.py`, `probe_worker.py`, `probe_lighting.py` |
| Browser-free job export/readiness | `benchmark/src/dashboard/jobs.py` |
| Catalogue/report CLI | `benchmark/src/dashboard/cli.py` |
| Tests | `benchmark/tests/dashboard/` |

Group 2 owns the copied capture adapter. `UPSTREAM.json` records its origin. Policy/dynamics source is copied into a hash-pinned per-run runtime; it remains an explicit dependency, but modifying our adapter does not require a Group 3 PR or merge. Do not edit published asset folders or another group's shared checkout.

Before handing off a change, run `node --check benchmark/src/dashboard/views/app.js`, `git diff --check`, and the relevant dashboard tests. Use the real retained-data overlay for integration tests. Capture changes additionally need a real scheduled render with checked outputs; unit tests alone do not establish working simulator integration.

## Troubleshooting

| Symptom | Check |
|---|---|
| Link works for Crystal but not me | Start your server and SSH tunnel; localhost is per computer. |
| Connection refused | Server job state, server log, tunnel and matching port. |
| Address already in use | Choose an unused port for both server and tunnel. |
| No datasets | The overlay is empty or no readable runs are enrolled. |
| Permission denied / source pin mismatch | Run `dashboard.jobs check`; enroll readable matching inputs, not guessed hashes. |
| Capture button disabled | Read the explanation below it; check enable flags, RT/PT selection, resolution and source exposure. |
| Model controls missing | Expected: Design in progress. |
| Source changed since export | Re-export from the intended reviewed commit. |
| Capture appears stopped | Inspect the retained task ID, CLI log, status and frame receipts before retrying. |

### What can be shared now?

Share this guide and the PR once its branch is published. A member can then launch their own instance. The current Crystal preview is not a permanent, authenticated multi-user deployment. A shared read-only preview would require a separately operated server plus member tunnels; shared capture execution would need an account/job-ownership design. Neither is implied by forwarding the localhost URL.

### Configure local rendering dependencies

The shared config deliberately uses `/CONFIGURE/held-triplet-reference` and `/CONFIGURE/raster-environment/bin/python` placeholders. These are not installed paths. Before rendering, copy the full config to your own working directory, replace those paths with a readable held-triplet fixture and your compatible nvdiffrast Python, and pass that file with `--config`. Replace the fixture paths in both rendering sections, their `pins`, and `dataset_capture.worker_inputs.fill_scene`; keep or regenerate SHA256 pins to match the actual inputs. Do not remove pin validation. Runtime paths cannot be set through the data-only overlay.

Read-only review can use the shared config without these rendering dependencies. Capture/probe requests require real, readable paths; do not commit personal runtime configs. Historical timing descriptions identify development measurements, not downloadable inputs or a qualification of a different machine.

### Personal SSH launcher (recommended)

From your workstation checkout, run:

```bash
PYTHONPATH=benchmark/src python3 -m dashboard.launch
```

The launcher creates your personal config and empty data overlay without overwriting existing files, writes a readiness report, starts a two-hour CPU Slurm server, and prints its selected port, laptop SSH command and browser URL. It starts read-only even when rendering inputs are missing. If queued beyond the short startup wait, run `PYTHONPATH=benchmark/src python3 -m dashboard.launch --status PATH_TO_LAUNCH_JSON` to print access instructions once it is running; do not submit another copy. `scancel JOB_ID` stops only that server; rendering jobs are separate.

Use `--config PATH --overlay PATH` to reuse a configured deployment. Use `--ssh-host USER@HOST` for your workstation address and `--port 8093` if you prefer a fixed unused port. Add `-i ~/.ssh/KEY` to the printed SSH command if your laptop SSH configuration does not select your key. Keep local and remote ports equal. Add `--enable-dataset-capture` and/or `--enable-lighting-probe` only after readiness checks pass. The current conservative preflight requires all listed rendering dependencies; missing inputs do not prevent read-only review.

Every HTTP request checks the Linux loopback connection UID, following Group 3's ownership approach. Tunnel using the same workstation account that launched the server. Unknown/different owners are rejected. This requires Linux `/proc/net/tcp`; there is no unauthenticated shared-server mode. Each member uses their own instance, configuration and output directories. Restart after Python/config changes; reconnect the tunnel when SSH disconnects or the server port changes.

### Review protection and qualification

Prediction indexes may contain only prediction slots. Each value is an object with `path`, `frame`, `renderer` and `sha256`; prediction files use `prediction_<renderer>_<frame>.png` under the dataset root. RGB/GT bindings cannot be replaced, and aliases to canonical assets are rejected. Existing string-only prediction indexes must be migrated before enrollment. Unknown or incompatible class mappings disable overlays; integer masks require a pinned class map with declared label IDs.

An explicitly supplied split must assign each visible capture; empty/missing membership is withheld. Registry/frame contradictions are rejected. Factory frame-level assignments remain distinct from whole-flight grouping. Missing RT files remain visible in inventory when PT or GT exists. Renderer dimensions are checked; retained capture identity is explicitly unverified unless separately established.

Reports expose only validated aggregate metrics, class lists, split counts and scalar model/renderer descriptions. Per-frame rows and arbitrary nested payloads are never exported. Explicit contradictory bindings are rejected; missing dataset/model/configuration/split/class-map/scoring-population bindings are labeled unresolved. Permitted published aggregates can still be shown, including aggregates over a test population, without exposing individual test rows.

**Export metadata JSON** contains metadata and permitted aggregates only. It does not include images or overlays; portable visual reporting is deferred.

Flight completion requires the expected population, successful freeze/GT records, readable matching image assets and label maps; requested Raster outputs additionally require hash-bound held-render receipts and HDR. Partial output, early termination and failed output are distinct from verified completion. This is output-integrity checking, not image-quality or renderer-equivalence qualification.

### Native flight maps and dataset identity

Saved flight GT uses `step_*/component_labels.json` with schema `group3-component-gt-v1` and taxonomy `jwst-component-families-v1`. For a multi-frame episode, enroll `gt_class_mapping_sha256_by_frame` as an object mapping each capture directory name to the SHA256 of that directory's sidecar. Each sidecar contains its own frame identity, so different frames normally have different digests. Compute pins from the actual retained files; do not copy the first frame's digest to every entry. The service still discovers canonical sidecar paths and accepts no arbitrary replacement path through this field.

Use either the per-frame object or the legacy scalar `gt_class_mapping_sha256`, never both. The scalar remains supported when one map digest applies to the selected captures. An absent per-frame entry leaves that frame's overlay unavailable; it does not fall back to another frame's map. A matching digest alone is insufficient: frame identity, capture directory/control step, resolution and family IDs must match the native record. Background (0), inspector (9) and ignore (255) retain their meanings. The ignore label is transparent in overlays. Unsupported explicit schemas reject instead of falling through to Factory mapping rules. Protected frames remain withheld regardless of their map pins. Raw Raster array dimensions participate in counterpart checks alongside PNG dimensions.

Flight integrity checks validate every required Raster buffer against the sealed capture report (hash, shape, dtype and resolution), and reconcile sealed and published RT/PT bytes against the paired RGB digests. A malformed JSON record is a validation failure, not a successful capture. These are integrity checks, not image-quality acceptance.

Perception reports may contain the producer's `dataset` and `dataset_fingerprint`. Provenance fields are validated before resolving the population or layout, including unresolved cases. Nested objects or arrays cannot be used as fingerprints or other scalar provenance. Public provenance contains only permitted fields with their validated scalar types, consistently in the viewer, API and metadata export. The legacy fingerprint covers filenames and sizes only; matching it does not certify byte identity. Contradictions for an enrolled matching population are rejected; unmatched populations/layouts remain unresolved. The dashboard preserves fingerprint/population qualification without exporting the producer's private dataset path.

A report can additionally record `dataset_content_sha256` to establish byte identity for the supported flat Factory population: iterate the selected renderer's complete frames in sorted RGB filename order, then RGB, semantic PNG and label JSON for each frame; feed UTF-8 `basename:sha256|` into SHA256. This digest must be generated with the report, not filled in retrospectively to certify an unrelated run. Other model/configuration/split/class-map/scoring-population bindings must still be established before a report is marked verified.

## Terminal and AI-agent capture workflow

See [AGENT_HANDOFF.md](AGENT_HANDOFF.md) for personal setup, RT/PT/Raster flight or randomized capture, dry-run plans, sequential campaigns and verification without the dashboard server.

`plan` exports and validates a capture plan without submitting jobs; `run` explicitly executes it. The CLI's `--stall-timeout` (also accepted as `--wait-timeout`) observes time without meaningful progress, so advancing work can continue beyond that interval. A stall or client interruption leaves the detached launcher and any remote jobs running, records an `UNKNOWN` interruption receipt with process/task identities, and stops the remaining sequence. Use `status` and `verify` on the same plan to reconcile later receipts and output integrity; do not delete markers or resubmit an uncertain plan. An optional `--client-deadline` limits total observation only and requires `--deadline-reason`. The handoff guide documents progress sources, environment defaults and limits; these checks do not qualify live backend behavior.
