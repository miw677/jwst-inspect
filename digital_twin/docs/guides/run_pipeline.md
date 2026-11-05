# Running The Target Build Pipeline

The operator path for rebuilding a telescope digital twin from raw data, for the JWST target or any target with a config layer.

## Contents

- [1. Prerequisites](#1-prerequisites)
- [2. Allocate](#2-allocate)
- [3. Submit](#3-submit)
- [4. Watch](#4-watch)
- [5. Score](#5-score)
- [6. Proof Sets](#6-proof-sets)
- [7. Publication](#7-publication)
- [8. Another Target](#8-another-target)
- [9. Presentation Gallery](#9-presentation-gallery)

## 1. Prerequisites

Work from your personal clone (`git-temu clone` gives you `~/jwst_inspect`); never run from the published group root. The kernel is `jwst-dt` from the shared Miniforge; the pins live in `environment/`.

## 2. Allocate

```bash
cd ~/jwst_inspect/digital_twin
ROOT=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment target_build_v1 | tail -1)
```

The allocator writes `attempt.json` with the protocol pin and refuses shared, retained, release, and milestone roots.

## 3. Submit

```bash
DT_ATTEMPT_ROOT="$ROOT" sbatch sbatch/run_pipeline.sbatch
```

Knobs: `DT_TARGET` selects the target layer (default `jwst`); `DT_STAGES` narrows the chain for a resume and takes a space-separated list of stage names; `DT_RUN_MODE=test` runs the structural pass; `DT_STAGE_STALL_S` is the liveness window a silent stage is terminated under (default 1800 s, sized against the measured M2 chain in the milestone execution record's ledger); `DT_CONTAINER_STALL_S` is the inner window a silent container step is terminated and retried under (default 900 s, sized from the measured Kit startup baseline, decision D-177); `DT_KIT_CLOSE_STALL_S` is the window a capture_suite step's Kit close may advance neither its main thread's CPU time nor the bytes it writes to storage (`write_bytes`) before the supervising parent kills it (default 90 s, above the longest complete close measured, 70.0 s in perforation v2 job 10537, which includes Kit's own 60 s frame-submission wait); whole-process CPU time and pipe characters are not progress, because both kept advancing through the hung closes of that job. The child's output passes through the parent, and a line matching `DT_KIT_CLOSE_HANG_MARKERS` (default `zenity|not responding|semaphore timed out`, Kit's not-responding dialog and its frame-submission timeout) suspends progress for `DT_KIT_CLOSE_MARKER_GRACE_S` (default 2 s), so Kit's own hang report never counts as work. A close killed after a complete MEASURED report that is unchanged since close began exits 0 with the outcome, `max_idle_s` and marker count in the report's `.close.json` receipt; `DT_KIT_CLOSE_SAMPLE_S` and `DT_KIT_CLOSE_HEARTBEAT_S` set the close sampling and print cadence (defaults 1 s and 10 s); `DT_KIT_CLOSE_INJECT_HANG=1` blocks Kit's main thread before close, for proving the supervisor on a real run; `DT_CONTAINER_CREDENTIAL_ENV_PATTERN` names the environment variables a container step never inherits (default: any name containing TOKEN, SECRET, PASSWORD, PASSWD, API_KEY, ACCESS_KEY, PRIVATE_KEY or CREDENTIAL, plus SSH_AUTH_SOCK), because a profiled step records its whole environment. `DT_EXPORT_ONLY=1` runs each stage once, as its executed notebook, and takes green from that execution's own run summary for this job, so a stage whose renders are uncached by design (the release gate's arms) is not rendered twice; the default 0 runs the script, then re-executes the notebook for the proof set. Either way the notebook execution runs under the same `DT_STAGE_STALL_S` window, where liveness is the export log growing or anything under the attempt's outputs being written, and `DT_EXPORT_CELL_TIMEOUT_S` (default -1, no per-cell deadline) is left to that window. The chain sizes its GPU requirement from the `*_REQUIRED_MIB` knobs of the selected stages and refuses a smaller allocation instead of shrinking work.

The gres directive requests slices of the shared team card (`--gres=shard:user:4` by default; resize at submit with `sbatch --gres=shard:user:N`, one slice is `GPU_SHARD_BUDGET_MIB` in the site shard env, and `jwst-gpu-budget` prints what a grant buys). A shard grant is device-bound by the scheduler, so no CUDA pin is written.

## 4. Watch

Submission is not success. The job log under `/data/scratch/$USER/logs/` carries a chain heartbeat per poll; each stage streams to `$ROOT/logs/dt_<stage>_<job>.log`, and the ledger at `$ROOT/outputs/runs/ledger.csv` gains one row per finished stage. A stage that stops emitting output for the stall window is terminated with its liveness evidence printed; the chain stops at the first stage that is not green.

```bash
jwst-nb-watch --attempt "$ROOT" --label jwst-build --dcgm-entities i:15 --until-done
```

The watcher tracks stage state, error signatures, stalls, acceptance criteria against their floors, and per-instance GPU activity, and announces start, success, failure (with the failed criterion and measured value), and the completion digest over the Temu Jensen WhatsApp lane, so a failed stage is fixed and resumed with `DT_STAGES=<stage>` while the cache keeps every green stage's work.

## 5. Score

```bash
DT_ATTEMPT_ROOT="$ROOT" jupyter nbconvert --to notebook --execute notebooks/syntheses/m3/pipeline_end_to_end.ipynb
```

Build the synthesis first with `jwst-nb build notebooks/syntheses/m3/pipeline_end_to_end.py`. It joins every stage's acceptance sheet, re-reads the release gate report, plots wall clock and compute, and writes `reports/pipeline_summary.json`, the artifact the experiment record cites.

The appearance audit reads a composed release against its target's appearance specification and attributes every finding to the pixels it occupies in that release's validation renders. The release gate runs the same checks as its appearance integrity dimension; the audit is the inventory behind them, and a candidate is audited by naming its package and renders:

```bash
AUDIT=$(python tools/allocate_attempt.py --study materials_radiometry --experiment appearance_audit_v1 | tail -1)
DT_ATTEMPT_ROOT="$AUDIT" DT_TARGET=jwst DT_AUDIT_STAGE=<package>/<release>.usda DT_AUDIT_RENDER_DIR=<package>/validation_renders sbatch sbatch/run_appearance_audit.sbatch
```

## 6. Proof Sets

A green full-mode stage ends with the notebook rebuilt from source, executed end to end in the same allocation, and exported to HTML and PDF from that executed notebook into `$ROOT/exports/<stage>/`. The executed `.ipynb` is the run of record; nothing is exported from the `.py`, and an HTML without its executed notebook is invalid evidence.

```bash
python tools/collect_notebook_exports.py --attempt "$ROOT" --set jwst_full_<suffix> --description "JWST full chain, attempt <name>"
```

The collector refuses an incomplete triplet or an unexecuted notebook, writes `docs/notebooks/<set>/` with a sha256 manifest, and `tests/test_notebook_exports_complete.py` gates the committed sets. A superseding run gets a new set name; an existing set is never edited.

## 7. Publication

A green release gate stages the package for the shared-asset custody under the attempt, at `$ROOT/outputs/publish/<group>/<deliverable>/versions/<version>/`, with the deliverable and version split from `RELEASE_NAME`. Every provenance path that names the attempt is rewritten to the record the attempt is sealed into, and every path into a private checkout is rewritten to `git:<commit>:`, so the version names no private folder. The gate writes `REPRODUCE.json` with the commit, the clean-clone command, the environment, the pinned shared inputs and the sealed run record, lists it in the package manifest, and refuses a staged version the custody scan finds a defect in. The gate runs from a clean checkout, because the record names its commit.

The seal copies `attempt.json`, `outputs`, `exports` and `logs` into `records/runs/<study>/<attempt>/` and refuses a copy that still names a private folder or carries a credential-shaped token (`OBS_AUDIT_CREDENTIAL_PATTERN`, reported by byte offset, never by value); a refusal prints every finding and removes its partial copy, so the id stays free for the corrected seal. The validation stage's Nsight capture (`*_profile.nsys-rep`) and its statistics export (`*_profile.sqlite`) are binary records of the profiled process, environment included, so a capture made before container steps withheld credentials is refused; name the subtrees without those two files, and the statistics tables in `reports/nsys/` carry the profile into the record.

The gate never writes `/data/shared/assets`. After the attempt is sealed with `tools/seal_attempts.py` and the commit is on canonical `main`, a member submits the staged version and the administrator approves it:

```bash
V="$ROOT/outputs/publish/digital_twin/<deliverable>/versions/<version>"
jwst-asset-publish scan "$V"
jwst-asset-publish request --group digital_twin --deliverable <deliverable> --version <version> --source "$V" --candidate
```

## 8. Another Target

Author `config/targets/<target>/` (sources, component spec, taxonomy, reference dimensions with citations, mass budget with citations, validator allowlist, lighting presets, release identity), land the raw data under `/data/shared/raw/` with manifest rows through the administrator, then submit with `DT_TARGET=<target>`. No source edit is part of a target swap; if one is needed, that is a finding.

## 9. Presentation Gallery

`tools/render_gallery.py` renders six whole-fit axis views per rebuilt telescope and two wide views per side-by-side stage under a declared dome fill with per-view exposure; `tools/render_side_by_side.py` renders the side-by-side stages without a fill. Both read their stages from a spec in `config/presentation/` and refuse a stage that is not a pinned `versions/<version>/` path. Their renders are presentation renders and never enter mission training or evaluation data (protocol `research/studies/scene_reconstruction/protocols/twin_render_gallery_v1.md`). The fill intensity comes from the spec unless `DT_GALLERY_FILL_INTENSITY` is set, and the gallery sidecar records the value and its source.

```bash
ROOT=$(python tools/allocate_attempt.py --study scene_reconstruction --experiment twin_render_gallery_v1 --input config/presentation/twin_render_gallery_v2.json | tail -1)
srun -p interactive --gres=shard:3 --cpus-per-task=8 --mem=32G --time=01:30:00 \
  python tools/render_gallery.py config/presentation/twin_render_gallery_v2.json --out-dir "$ROOT/outputs"
```

Size `--time` from the subjects in the spec: with per-view exposure metering the JWST v2 subject took 1971.6 s at 1024 samples per pixel (job 9768, attempt `fb21f8`), so give each subject its own allocation or a limit that covers all of them. `twin_render_gallery_v1.json` and `side_by_side_renders_v1.json` record the inputs the September 9 publications rendered; their Roman stages compose a layer from a private build, so only the account that built them can re-render them.
