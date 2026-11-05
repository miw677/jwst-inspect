# LOD Anomaly Fidelity Protocol V1

Task card G1-17 (LOD Fidelity Study) mandates evaluating the level of detail (LOD) overlays on jwst_inspect_scene against anomaly visibility and fault resolvability: "No chosen detail level deletes a required resolvable fault; failure to find a smaller acceptable asset validly retains full detail." This protocol defines the empirical verification of anomaly masks and fault resolvability across all 27 release scenes in jwst_anomaly_scenes v2 under the three decimation overlays (lod_r0500, lod_r0250, lod_r0100).

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

Because `LOD_PROTECT_PATTERNS` in `config/targets/jwst/target.yaml` holds `/World/PrimaryMirror` and `/World/Sunshield` at full resolution (zero decimated vertices or faces), all 59 drawn distinct anomalies in `jwst_anomaly_scenes` v2 sit entirely on unmodified geometry. Under composition with any of the three LOD overlays (`lod_r0500`, `lod_r0250`, `lod_r0100`), the anomaly surface geometry, host geometry, and line-of-sight from inspector cameras remain identical to the reference model, yielding mask Intersection-over-Union (IoU) of 1.0000 and zero deleted resolvable faults.

## 2. Conditions

- **Input release scenes:** 27 scenes from `/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v2` (`SCENES.csv`, `ANOMALIES.csv`, single and combined scenes).
- **LOD overlays:** `lod_r0500.usda`, `lod_r0250.usda`, `lod_r0100.usda` from `target_build_v1__20260928T192814Z__apmc5__26d016`.
- **Reference target:** `jwst_inspect_scene_v2.usda`.
- **Run modes:**
  - `test`: 2 diagnostic scenes (1 mirror crater, 1 sunshield tear/perforation).
  - `full`: all 27 anomaly scenes.
- **Capture:** every arm renders at the single capture sample count `CAPTURE_SPP` (default 64) and the inspector camera resolution from `inspector_spec.yaml`, with each scene's fixed exposure; the path-tracing sample ladder that sized the overlays belongs to the G1-17 LOD sweep, not to this protocol.
- **Execution:** independent arm launches render concurrently across `RENDER_WORKERS` Kit workers, each on its own shader cache lane warmed by one discarded launch before measured renders; the worker count is chosen from a measured worker ladder on the same code path.

## 3. Metrics

- **Mask IoU:** Intersection-over-Union of rendered/truth anomaly masks between LOD overlays and reference target.
- **Pixel Count Delta:** Change in detected anomaly pixel count (|N_lod - N_ref|).
- **Fault Deletion Count:** Number of required resolvable anomalies deleted or degraded below threshold.
- **Resolvability Status:** Binary flag per anomaly view: in frame, not saturated, footprint of at least `MIN_FOOTPRINT_PX` pixels, and at least two rendered mask pixels in the arm.
- **Host Retention:** point and face retention ratios of each anomaly's host prim on every LOD arm against reference.

## 4. Acceptance

- **Zero fault deletion:** Exactly 0 required resolvable anomalies deleted across all tested scenes and LOD overlays.
- **Protected geometry preservation:** 100% vertex and triangle retention on all optical mirror and sunshield host meshes.
- **Mask IoU floor:** Mean mask IoU >= 0.999 across all evaluated camera views and anomaly configurations.
- **Artifact integrity:** Every metric traces to parquet and csv artifacts with sha256 checksums, and every figure carries a valid JSON sidecar.

## 5. Evidence

- Metrics table: `reports/lod_anomaly_metrics.parquet` and `reports/lod_anomaly_metrics.csv`
- Summary report: `reports/lod_anomaly_summary.json`
- Sidecar-backed figures: `figures/lod_simplification_geometry.png`, `figures/anomaly_scene_locations.png`, `figures/lod_damage_comparison_gallery.png`, `figures/lod_fidelity_summary_charts.png`, `figures/lod_render_cost_per_arm.png`, `figures/compute_usage.png`
- Render throughput: `reports/render_throughput.csv` and `reports/render_throughput.json`
- Sealed under `records/runs/render_fidelity_regression/<attempt_id>/`.
