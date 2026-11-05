# Canonical Group 1 Factory generation

Use this `src/generation` implementation for new G1 runs. The two Factory trees retained under `benchmark/` are reference history; canonical code now intentionally includes the fixes and schema integration described in [schema v2](../../docs/schema_v2.md).

Preparation accepts --capture annotator to read RT/PT images from the persistent RGB annotator; the default remains viewport. The current-main integration smoke (job 7827) completed 30 frames at 1920x1080 with seed 50 and passed nominal and schema validation; 107 benchmark tests passed job 7826. Retained source, frames, reports and accounting: /data/groups/benchmark/records/capture_review_7827/. This smoke does not replace the longer capture stability study or establish exact RGB repeatability.

Open [Group 1 generation walkthrough](../../notebooks/group1_generation_walkthrough.ipynb) for a 30-frame run, the existing material/class audit, gate reports and sample views. Job 5595 remains evidence for the earlier layout, not proof of the present changes.

Preparation uses the published G1 scene v1.1 and contract v1, creates a camera overlay without modifying the source, pins the material library, and snapshots generation/validation/config/interface code. New bundles live under `/data/scratch/<user>/benchmark/scene_check/<attempt>/`; outputs are under that bundle. Submission uses Slurm and the pinned Isaac Sim 6.0.1 image. Executed notebook output and dataset artifacts remain outside Git.

```bash
/data/shared/env/miniforge3/envs/jwst-dt/bin/python benchmark/src/generation/prepare_group1_shared_run.py --attempt scene_check_01 --frames 30
```

Choose a fresh attempt. Preparation prints the submission command without launching it. To resume a known run, use the same unchanged bundle with `FACTORY_RESUME_RUN_ID=run_...` exported to its Slurm launcher. Resume verifies run identity and checkpoint hashes; the small interrupted/resumed comparison is recorded in [schema v2](../../docs/schema_v2.md), with exact RGB regeneration still unmet. The legacy `FACTORY_SKIP_EXISTING_FRAMES` existence-only behavior is superseded by verified checkpoints.

The config in `benchmark/configs` is a template; use preparation to resolve scene, semantics, camera, output and contracts before launch. Retain accepted evidence through the team records workflow before publication.

Preparation defaults to private scratch. A bundle and its outputs may also live in the team run tree `/data/groups/benchmark/runs/`, where every teammate can read and continue them; `run_roots.py` holds the rule, `BENCHMARK_RUN_ROOTS` lists the allowed roots (`{user}` expands to the invoking account), and `BENCHMARK_PROTECTED_ROOTS` keeps published source, sealed records and `/data/shared` refused. `--work-dir` selects an exact bundle, `--output-root` selects a dataset root, and `--resolution WIDTHxHEIGHT` overrides the profile resolution. Semantic and material contracts remain pinned in the bundle. `FACTORY_OV_CACHE` selects the Kit cache and `FACTORY_SRUN_EXTRA` supplies resource options to the container step.

`FACTORY_RESUME_SKIP_EXISTING=1` uses the same full-frame checkpoint hashes as the outer resume loop; nonempty images alone never qualify. `FACTORY_SKIP_QA_PREVIEWS=1` omits only optional bbox/depth previews. Required frame artifacts and schema validation remain enabled. A small `d2-smoke` run tests integration and does not establish dataset acceptance or exact RGB replay.

## Frame-range shards and finalize

A run can be rendered as several shards, each an Isaac Sim process writing a disjoint global frame range into one named run directory. `FACTORY_RUN_ID=run_<name>` names the run (the first shard to arrive creates it, later ones resume into it), `FACTORY_FRAME_START` / `FACTORY_FRAME_STOP` select the half-open range, and `FACTORY_DEFER_BBOX_REFINEMENT=1` leaves the refined-bbox pass for later. A range requires frame_indexed_reseed to preserve sampled scene state across process boundaries. RGB and raw bounding boxes are not guaranteed byte-identical; the retained pilot and shard comparisons distinguish scene-state equality from renderer nondeterminism. A shard writes `shard_result_<start>-<stop>.json` and never runs the validators.

`benchmark/sbatch/run_frame_shards.sbatch <config.yaml> <run_id> <workers>` launches the shards as overlapping steps of one allocation, splitting frames evenly, and requeues on a wedge; the requeued attempt skips every frame whose checkpoint verifies. Submit it with a plan measured for that worker count (`jwst-gpu-plan`). One worker saturates the shared card at 1920x1080 (`docs/b1_pilot_evidence.md`, PR #69), so more workers pay off only inside a bigslice window; the shard mechanism is what such a window needs, and it also lets a long run be split into independent jobs.

`benchmark/sbatch/finalize_run.sbatch <config.yaml> <run_dir>` runs `finalize_run.py` on the cpu partition after every shard is complete: it verifies every frame checkpoint, refines boxes for the frames that lack them in a process pool (the former in-process pass reran every frame on each resume), runs the nominal and schema validators, and writes `launch_result.json` in the same shape the single-process launcher writes. The in-process pass now also skips frames whose refined artifacts already exist.

Concurrent shard launchers lock their actual frame ranges: disjoint ranges may run together, while overlapping ranges and a whole-run launcher are refused. Named-run manifests become visible only after a complete atomic publication. Invalid worker counts or allocation sizes fail before renderer launch. Finalization verifies the run identity, configuration and scene hashes before reading checkpoints or writing validation results.

Each restart keeps separate shard logs rather than overwriting the failed attempt. Wedge cleanup moves only capture temporaries belonging to the failed shard; other shards keep their in-flight files. FACTORY_SHARD_START_DELAY_SECONDS controls the stagger between renderer starts (default 5 seconds).

Current-main review evidence is retained at /data/groups/benchmark/records/shard_review_7834/. The standalone viewport shard run completed 30 frames after one real watchdog requeue (job 7828), with nominal and schema finalization passing job 7831. All 118 tests passed, and wrong-config, missing-checkpoint and empty-range controls were rejected (job 7832). The temporary combined tree with PR69 completed 30 annotator frames in two shards without requeue (job 7833); 118 tests and both final validators passed job 7834. Concurrent manifest publication passed three rounds of eight processes with shared read access (job 7835). These are 1920x1080, seed-50 integration smokes, not the proposed 10k campaign or formal repeatability acceptance.

## Frozen Raster Draft

The opt-in [frozen Raster handoff draft](../../docs/factory_frozen_raster_draft.md) adds a Factory entry point for capturing the composed USD and actual camera while the consumer owns the freeze. It is not wired into Group 3 CLI, does not change existing RT/PT capture, and does not certify physical-state, RGB or semantic equivalence.
