# Rebuild Bench

Internal administrator tooling on the private network for exercising the reproducibility claim: upload a telescope's raw NASA model, run the target build pipeline on it, and compare the rebuilt twin against the published reference model and a photograph of the real observatory. Not a project deliverable (decision D-158); JupyterHub and Kit App Streaming remain the member-facing surfaces.

## Contents

- [1. What It Wraps](#1-what-it-wraps)
- [2. Environment](#2-environment)
- [3. Running](#3-running)
- [4. Flow](#4-flow)
- [5. Knobs](#5-knobs)

## 1. What It Wraps

The app adds no computation of its own. It shells the same operator path `docs/guides/run_pipeline.md` documents: `tools/allocate_attempt.py` for the private attempt root, `sbatch/run_pipeline.sbatch` for the chain under Slurm, and then reads the finished chain's own artifacts (ledger, renders, geometry metrics, gate report). Every number and image shown is a stored run artifact with a path.

## 2. Environment

The app runs in its own pinned venv so the certified `jwst-dt` lock never drifts; pipeline commands run under the `jwst-dt` interpreter it shells to. Pins live in `requirements.txt` beside this file.

```bash
python3 -m venv /data/shared/admin/venvs/rebuild-bench
/data/shared/admin/venvs/rebuild-bench/bin/pip install -r src/apps/rebuild_bench/requirements.txt
```

## 3. Running

From the personal clone's `digital_twin` package:

```bash
/data/shared/admin/venvs/rebuild-bench/bin/python src/apps/rebuild_bench/app.py
```

Open `http://jwst-ws:7861` on the private network. Nothing is port-forwarded off the box.

## 4. Flow

- **Raw intake:** uploads stage to a scratch intake directory with sha256 digests; the install into the frozen `/data/shared/raw` tree stays an explicit administrator move through `jwst-raw-lock`, mirroring `data/11_roman_geometry.sh`, followed by authoring `config/targets/<id>/` (the Roman layer is the worked example).
- **Run:** pick a target with a config layer, allocate, submit; the status panel shows the scheduler state, the chain ledger, and the live stage log tail.
- **Compare:** the reference model's path-traced render from the geometry stage, the rebuild's validation render, and the curated NASA photograph of the real observatory, beside the chain's measured geometry metrics and gate verdict.

## 5. Knobs

- `DT_BENCH_PORT` (default 7861), `DT_BENCH_BIND` (default 0.0.0.0, private network only), `DT_BENCH_POLL_S` (default 10)
- `DT_BENCH_INTAKE` (default `/data/scratch/<user>/rebuild_bench/intake`)
- `DT_BENCH_GRES_TYPE` (default `user`; the shard pool the submission requests, for example `l4`)
- `DT_PACKAGE_ROOT`, `DT_PIPELINE_PYTHON`, `DT_RAW_ROOT`, `DT_PHOTOS_ROOT`, `DT_BENCH_ADMIN`
