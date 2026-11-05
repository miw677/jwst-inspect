# Digital Twin Guide V2

Our G1-16 executable guide for a data scientist who loads, inspects, regenerates or replaces the JWST or Roman target without our help. Every Python block below runs from a clone's `digital_twin/` folder with `PYTHONPATH=src` in the `jwst-dt` environment. `notebooks/experiments/reuse_reproduction/guide_walkthrough_v2.py` executes every block of every guide and records its output; that executed notebook is the reproduction record.

## Contents

- [1. Guides](#1-guides)
- [2. Before You Start](#2-before-you-start)
- [3. Reproduction Record](#3-reproduction-record)

## 1. Guides

- **[Hierarchy](hierarchy_guide.md):** what a released target stage contains, its layers, component subtrees, semantic classes and zones.
- **[Mission Physics](mission_physics_guide.md):** frames and time, the inspector's dynamics fixtures and the thermal model, and what each does not claim.
- **[Target Adapter](target_adapter_tutorial.md):** how a target is declared, checked against the frozen schema, and swapped from JWST to Roman.
- **[Mission Scene](mission_scene_guide.md):** the published root that selects target, scenario and lighting, and a worked experiment from parameters to an acceptance verdict.
- **[Anomalies And Sensors](anomaly_sensor_guide.md):** the damaged scenes and their labels, the visibility states, the fault pack, and the inspector's cameras.
- **[Sources And Releases](source_release_map.md):** where every current deliverable lives, how to pin it, how to regenerate it, and how the release gate's named checks judge it.
- **Runbook:** [`docs/guides/run_pipeline.md`](../run_pipeline.md) rebuilds a target end to end under Slurm.

## 2. Before You Start

- **Environment:** `source /data/shared/env/miniforge3/bin/activate jwst-dt`, then `cd ~/jwst_inspect/digital_twin && export PYTHONPATH=$PWD/src`.
- **Reading is CPU work:** opening a stage with `Usd.Stage.LoadNone`, reading YAML, JSON and CSV, and running the named checks need no GPU. Rendering, rebuilding a target and every notebook run go through Slurm (`docs/guides/run_pipeline.md`).
- **Pin, do not follow:** cite `/data/shared/assets/digital_twin/<deliverable>/versions/<version>/` and its `PUBLICATION_MANIFEST.csv` digest, never `current/` or a retired alias.

## 3. Reproduction Record

- **Notebook:** `notebooks/experiments/reuse_reproduction/guide_walkthrough_v2.py`, experiment `guide_walkthrough_v2`, run inside a Slurm allocation.
- **What it proves:** each block's exit state and printed output, the digest of every file a block reads, and the absence of any private folder in the guides.
