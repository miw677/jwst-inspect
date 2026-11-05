# Visual Direction Roadmap (Digital Twin)

Triage of the recommended NVIDIA visualization direction, staged with Phase 1 run 20260812T234513Z_full_scientific; the adopted items below shipped in this notebook, the deferred items carry their target windows.

## Adopted In Phase 1

- **Per-GPU-lane capture suite (`src/capture_suite.py`):** hero, turntables, multi-view multi-annotator mosaics, and the persistent render sweep through the pinned Isaac container, following the platform helper's validated 6.0.1 patterns (path-tracing warm step plus scene dirty; sun-only lighting under path tracing because textured domes black it out on this stack, so star backgrounds composite for hero frames and textured domes serve realtime panels). The camera solves distance from the target bounding sphere and the authored field of view, so occupancy is constant and nothing crops. Capture jobs checkpoint per frame (atomic writes, parameter-hashed state files, resume) and the sweep isolates samples per pixel: capture-on-play off, a fixed subframe count, zero-delta static steps, wait-for-complete inside the timed region, warm-up discarded, GPU clocks, power, and throttle reasons sampled throughout.
- **Semantics bridge:** Isaac semantics applied in-container from the authored `semantic:class` attributes of the semantics layer, making the segmentation annotators real on the model A scene.
- **USD overlay layer:** axes triad, ephemeris sun-vector arrow, thin translucent safety shells at the authored radii, and the hero-camera frustum as an annotation sublayer instead of Matplotlib 3D.
- **Regression triptychs:** reference, current, and difference panels with absolute-difference and SSIM heat maps for the warm determinism pair and the realtime-versus-path-traced pair.
- **Provenance graph:** run provenance edges in a faceted layered layout, one facet per lineage lane.
- **Validation versus hero presets:** hero settings never feed scientific difference metrics.

## Deferred With Target Windows

- **JWST Digital Twin Inspector Kit extension** (viewport, hierarchy panel, semantic coloring, epoch slider, live GPU metrics): weeks 3 to 6 interactive lane beside scene v2 authoring.
- **Kaolin plus Warp visualization environment:** separate pinned environment; Warp 1.12.1 is already installed for trajectory-tube and coverage-field USD generation when trajectories exist (week 7 onward).
- **cuxfilter interactive compute dashboard:** lives in that environment; the telemetry parquet from every run is already dashboard-ready.
- **NVIDIA USD Validation framework in the publish gate:** adopted in plan revision 4; the contract executes as registered rules on the Asset Validator engine.
- **Nsight Systems and Graphics profiles:** attach to the week 3 to 5 LOD sweep.
- **NanoVDB, fVDB, IndeX:** when the IFU volumetric lane begins.
- **ovrtx, ovstage, ovui prototypes:** pre-release parity experiments only, never the deliverable path.
