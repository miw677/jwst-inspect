# JWST-Inspect Implementation Plan MAX

This plan raises the ceiling of [implementation_plan.md](implementation_plan.md).
Everything in the base plan still holds: three independent teams, published
interfaces, hard gates, reproducibility discipline. What changes is the target
altitude. JWST-Inspect is not a class exercise; it is an NVIDIA-sponsored
research platform meant to produce a top-tier publication, a GTC 2027 showcase,
an open-source release, and a simulation capability credible enough that a NASA
or commercial operator could evaluate autonomous inspection procedures in it.
The workstation is dedicated to this project; multi-week runs are expected, not
exceptional. We do not cap scope, data, or compute to make something easier.

Grounding: [.cursor/rules/north_star.md](.cursor/rules/north_star.md) still
defines done/gates/interfaces. Where this plan expands scope, section 12 of this
file records the decision trail. Base infrastructure and datasets are validated
end-to-end as of 2026-07-02 (Isaac Sim 5.1.0 GUI + WebRTC streaming, Replicator
SDG with full annotators, Isaac Lab 2.3.2 training at ~155k fps on one GPU, USD
Composer 110.1.2 streaming, both RTX PRO 6000 GPUs on PyTorch cu130/sm_120).

## 1. What "max" means

The v1 targets in the base plan are now the floor, not the finish line. The max
targets add, per dimension:

| Dimension | v1 floor | Max target |
|---|---|---|
| Orbital context | static scene, sun as a fixed light | ephemeris-driven Sun-Earth L2 halo orbit, time-varying sun vector, mission-epoch lighting |
| Geometry | 54-mesh GLB-derived scene | NASA model A detailed CAD with real texture maps, articulated 18-segment mirror, layered sunshield |
| Materials | 4 MDL variants, plausible values | MDL grounded in measured n/k data (Au, Al, Si), wrinkle/seam maps from the NASA source textures |
| Environment | black void + dome fill | 16k HDR all-sky star maps, TSIS-1 measured solar spectrum, Earth/Moon phase from ephemeris |
| Sensors | RGB + depth + segmentation | + RTX LiDAR, IMU, star-tracker view, thermal-IR proxy, exposure/noise/latency models |
| Dataset | fixed-seed sample, 200-600 GB | multi-task benchmark at 1M+ frames / 1-2 TB with anomaly suite and SPEED+ transfer track |
| Autonomy | scripted + BC + PPO on state obs | + vision-in-the-loop policies, MPC baseline, fuel/delta-v budgets, comms-latency robustness, multi-seed at scale |
| Evaluation | R2P gap on held-out seeds | + statistical CIs, failure taxonomy grounded in the real C3 MMOD strike class, coverage-vs-fuel Pareto |
| Showcase | validation renders + short video | 4K path-traced mission film, live streamed demo, full mission rehearsal end-to-end |

## 2. Delimitations removed (response to Chapter 1)

The Digital Twin team's Chapter 1 delimited the work to inspection-scale
simulation and excluded full orbital mechanics, thermal dynamics, radiation
effects, and flight-readiness claims. Those exclusions were right for a first
chapter; they are no longer binding. The data and infrastructure to remove them
are now on the box:

1. Full orbital mechanics is IN scope. `/data/shared/raw/jwst_ephemeris/`
   holds 14,602 real JPL Horizons state vectors for JWST (object -170),
   sun-centered and earth-centered, 2022-2026 at 6-hour steps. Teams can drive
   the L2 halo orbit, the sun vector, Earth/Moon geometry, and relative-motion
   dynamics (CR3BP or Clohessy-Wiltshire local frames) from measured data. The
   claim upgrade: inspection episodes are embedded in the real mission
   geometry, not a floating void.
2. Sun and sky are physically grounded. TSIS-1 measured solar spectral
   irradiance plus NASA SVS Deep Star Maps (8k/16k EXR) are in
   `/data/shared/raw/env_lighting/`. Lighting variation across an episode
   follows the ephemeris, not an arbitrary randomization range.
3. Materials are measured, not eyeballed. refractiveindex.info n/k datasets
   for gold (mirror coating), aluminum and silicon (the actual JWST sunshield
   layer coatings) ground the MDL materials; the NASA model A source archive
   provides the real texture maps (gold reflectance, wrinkled sunshield).
4. Radiation/thermal enter as effects, not omissions. We do not run a thermal
   solver; we model what a camera and spacecraft experience: hot-side vs
   cold-side illumination asymmetry, sensor noise vs temperature proxy,
   MMOD-class surface damage. The real C3 segment micrometeoroid strike
   (documented in the commissioning report, staged at
   `/data/shared/raw/inspector_refs/`) becomes a grounded anomaly class.
5. Flight relevance is a design goal, stated carefully. The defensible claim
   remains simulation-based. But the simulation now carries the constraints a
   flight procedure would meet: approach corridors, keep-out, abort, delta-v
   budgets, comms latency at L2 scale, camera-only navigation options. The
   deliverable is a rehearsal and benchmarking environment an operator could
   load their own procedures into.

## 3. Physics and realism modules (cross-team foundations)

Each module is buildable now, has a data source on disk, and lands in a
published interface so any team can consume it.

- Orbital mechanics module (Digital Twin + Autonomous). Ephemeris loader
  (parquet from the Horizons CSVs), local-frame transforms (LVLH/Hill frame
  around JWST), sun-vector-at-epoch function, optional CR3BP propagation for
  long arcs, Clohessy-Wiltshire or full relative dynamics for the inspector.
  Interface: `orbital_frames_v1` (code + parquet + doc).
- Environment module (Digital Twin). Dome light from the 16k star map oriented
  by epoch; sun DistantLight with TSIS-1-derived intensity and correct angular
  size (0.53 deg); Earth/Moon as epoch-positioned distant bodies. Interface:
  scene layer `environment_epoch.usd` + generator script.
- Material module (Digital Twin). MDL library authored from measured n/k plus
  the model A texture maps: gold segments, aluminized kapton layers,
  doped-silicon hot-side layers, MLI foil, truss composites. Interface:
  `mdl_library_v1/` with per-material provenance sidecars.
- Sensor module (Benchmark + Autonomous). Camera intrinsics/exposure/noise
  models, depth noise, RTX LiDAR config, IMU noise, star-tracker camera preset,
  thermal-IR proxy render pass (emissive hot side). Interface: sensor config
  YAML + Replicator annotator set.
- Operations module (Autonomous). Delta-v accounting per episode, thruster
  saturation and minimum-impulse limits, comms-latency injection (one-way
  ~5 s at L2 scale; exact value from ephemeris distances), abort logic.
  Interface: env config + metrics columns.

## 4. Group 1 max roadmap - Digital Twin and Asset Benchmark

Phase A (floor, largely met): stub + v1 scene, labels, safety regions. Keep.

Phase B (fidelity):
- Rebuild the target from NASA model A (detailed CAD + real textures) with the
  18 primary segments as articulated, individually posed prims; five separate
  sunshield layer meshes; bus/ISIM/antenna/star trackers as labeled subtrees.
- Author the MDL library from measured optics (module above); validation
  renders must show glare behavior consistent with the reference imagery.
- Scene lighting at physical scale: the v1 scene's lights (intensity 8) render
  near-black under path tracing; replace with the environment module. Every
  validation render carries a sidecar with epoch, sun vector, and settings.
- Inspector microsat v2: sensor suite placements, thruster cluster geometry,
  articulating solar array, MLI materials from the same library.

Phase C (hero):
- Epoch-driven scene: load any mission time, get correct sun/star/Earth
  geometry from the ephemeris.
- Anomaly authoring: MMOD strike decals/geometry on segment C3 (grounded in
  the commissioning report), sunshield tear/deformation variants, missing or
  degraded MLI patches - each as a switchable USD variant with labels.
- 4K/8K path-traced hero renders and camera-path cinematics for GTC; every
  frame reproducible from a sidecar.
- Acceptance: the Chapter 2 test matrix (load, hierarchy, labels, frames,
  safety zones, materials resolve, path-traced render completes, manifest
  complete) automated as a validation script the team publishes.

## 5. Group 2 max roadmap - Synthetic Data and Perception Benchmark

Phase A (floor): schema freeze, stub scene SDG, fixed-seed sample. Unchanged.

Phase B (scale + realism):
- Replicator pipeline over the fidelity scene with the sensor module: RGB,
  depth, normals, motion vectors, semantic + instance segmentation, 2D/3D
  boxes, camera params, inspector state, lighting/epoch metadata, anomaly
  masks, episode seeds. Validated annotator set already runs on the box.
- Domain randomization driven by physical parameters (epoch, sun angle,
  exposure, sensor noise, material variant, anomaly variant), all as code.
- Scale to the full benchmark: episode-structured, multi-task (approach,
  survey, mirror inspection, anomaly detection), targeting 1M+ frames and
  1-2 TB on the `long` partition with checkpointed, resumable generation.
  Storage is budgeted (section 9); do not shrink resolution or count to fit -
  raise the budget instead.
- Data card, splits, and a data-quality report with per-dimension coverage
  statistics (sun angles, ranges, anomaly rates).

Phase C (benchmark science):
- Perception baselines at two tiers: a from-scratch segmentation/detection
  baseline and a modern pretrained backbone fine-tune; report both on fixed
  splits with CIs.
- SPEED+ transfer track: evaluate JWST-trained pose/detection models on
  SPEED+ (staged, CC BY 4.0, `/data/shared/raw/speed_plus/`) and vice versa;
  report the cross-domain gap next to our R2P gap. This positions the dataset
  against the public state of the art.
- Anomaly detection suite over the grounded anomaly classes with
  precision/recall/F1 and false-alarm analysis.
- Publish: dataset, generator, card, baselines, and a leaderboard-style
  results table in `/data/shared/datasets/`.

## 6. Group 3 max roadmap - Autonomous Inspection and R2P Evaluation

Phase A (floor): 6-DoF zero-g env + scripted baseline + BC + PPO on state
observations. The env and PPO loop are validated on the box (256 envs at
~150k steps/s on one GPU). Unchanged, plus: migrate the same task into an
Isaac Lab task config so GPU-parallel physics and the RL frameworks
(rl_games/rsl_rl/skrl) are available at scale.

Phase B (realism):
- Dynamics upgrades from the operations module: thruster minimum impulse,
  saturation, actuation latency, comms delay on observations/commands,
  fuel/delta-v accounting surfaced in the reward and metrics.
- Relative-motion dynamics in the ephemeris frame (Hill/CW terms) so approach
  and station-keeping behave like L2 proximity ops, not empty-space physics.
- Scripted baseline extended to a full mission profile: approach corridor,
  standoff hold, survey pattern over sunshield and mirror, anomaly close-up,
  retreat. This remains the credibility gate; no learned-policy claim until
  it passes on the fidelity scene.
- MPC or visual-servoing mid-tier baseline (design choice owned by the team).

Phase C (learning + evaluation at scale):
- Vision-in-the-loop policies: RGB/depth (and optionally LiDAR) observations
  rendered rasterized during training; multi-seed PPO/BC sweeps as multi-day
  `long` jobs across both GPUs with checkpoint/resume and MLflow logging.
- The R2P benchmark at scale: paired rasterized vs path-traced evaluation on
  identical seeds, now also swept over epoch/sun-angle and anomaly variants;
  coverage, standoff error, safety violations, abort rate, relative velocity,
  fuel used, and the R2P gap with confidence intervals.
- Failure taxonomy tied to physical causes (glare-driven perception loss,
  latency-induced overshoot, fuel-limited coverage) with example rollouts
  rendered for the paper and the film.

## 7. Cross-team showcase (opportunistic, never blocking)

- Mission rehearsal demo: fidelity scene + epoch lighting + learned policy +
  live streamed viewport; one continuous inspection mission from approach to
  anomaly report. This is the GTC centerpiece.
- The 60-90 s research video grows into a 4K path-traced mission film cut from
  Group 1 cinematics, Group 2 dataset visuals, and Group 3 rollouts.
- Integration happens only through the published interfaces in north_star
  section 6; a team that is behind never blocks a team that is ahead.

## 8. Data foundation (staged and verified on the box)

Everything below is in `/data/shared/raw/` with sha256 + source + retrieved-at
in `manifest.csv` (~27 GB raw as of 2026-07-02; details in
[data_plan.md](data_plan.md)):

- NASA model A detailed CAD (Maya source + real texture maps) + 3D-print STL
  kit + USDC/USDZ conversions (`jwst_geometry/`).
- JPL Horizons JWST ephemeris, sun- and earth-centered, 2022-2026 @ 6 h
  (`jwst_ephemeris/`).
- Deep Star Maps 2020 8k/16k EXR + galactic variant; TSIS-1 solar spectrum;
  Au/Al/Si measured optical constants (`env_lighting/`).
- JWST commissioning science-performance report incl. the C3 MMOD strike
  (`inspector_refs/`).
- 137 JWST FITS products: MIRI ERO + WR 140 + 24 new NIRCam I2D frames
  (NGC 3132, SMACS J0723, Stephan's Quintet) (`jwst_imagery_fits/`); 23 MIRI
  MRS IFU cubes (`ifu_cubes/`).
- SPEED+ v2 spacecraft pose benchmark, extracted (~33 GB, CC BY 4.0)
  (`speed_plus/`).

Gaps teams should flag early: converted PBR textures from the Maya IFF maps
(conversion is part of Group 1's pipeline), any additional NTRS PDFs for
inspector heritage, and more IFU targets if volumetrics need variety.

## 9. Compute, storage, and long-run discipline

- Two RTX PRO 6000 Blackwell GPUs (96 GB each) under Slurm; partitions
  `interactive` (8 h, 1 GPU), `batch` (3 d), `long` (28 d). Multi-week jobs
  are normal; use `long` and checkpoint on a cadence so preemption or restart
  never loses more than one interval.
- Storage budget: `/data` ZFS mirror 3.5 TB (45 GB used) + `/data/scratch`
  3.6 TB ext4 + NAS overflow. The 1-2 TB dataset target fits; coordinate with
  the admin before exceeding ~2.5 TB on `/data`.
- Experiment tracking: shared MLflow at `http://jwst-ws:5000` (tailnet-only)
  for every training/SDG run; TensorBoard per team for step curves. A
  multi-week run without tracking is a bug.
- GUI: `jwst-stream isaac` (full Isaac Sim) and `jwst-stream composer`
  (USD Composer) stream over WebRTC (TCP 49100 / UDP 47998, tailnet-only);
  the client is staged at `/data/shared/tools/`.
- Burst path unchanged: DGX Spark / DGX Cloud later without workflow changes.

## 10. Publication and showcase timeline

Dates verified 2026-07-02; re-verify at each milestone.

| When | What |
|---|---|
| Jul-Aug 2026 | Phase B builds in all three teams; first fidelity-scene SDG; first Isaac Lab-scale training runs |
| Sep 2026 | ICRA 2027 submission window (deadline unannounced; historically mid-September). Decision point: submit the R2P benchmark early, or hold for a stronger venue fit |
| Oct-Dec 2026 | Full-scale dataset generation + multi-seed training on `long`; hero renders; draft paper |
| Jan-Feb 2027 | Freeze benchmark v1; ablations + CIs; film cut; GTC materials |
| Mar 1, 2027 | IROS 2027 paper deadline (confirmed) - robotics-track option |
| Mar 14-18, 2027 | NVIDIA GTC, San Jose (confirmed) - sponsor showcase, live demo + film |
| ~May 2027 | NeurIPS 2027 Datasets & Benchmarks (deadline TBA, historically May) - primary target if the dataset/benchmark is the strongest asset |
| Mid 2027 | Open-source release: scene, generator, baselines, eval harness, data card |

## 11. Immediate next steps

Group 1: pull `jwst_geometry/model_a/`, convert the Maya IFF textures to
PNG/EXR, rebuild the target hierarchy from model A, adopt the environment
module design, and fix scene lighting to physical scale (the v1-style
lighting renders near-black under path tracing; see section 4 Phase B).

Group 2: freeze `synthetic_schema_v1` including epoch/sun metadata and anomaly
fields; stand up the Replicator pipeline on the current scene now (validated
annotators: RGB, depth, semantic/instance segmentation, 2D boxes) and swap the
fidelity scene in when Group 1 publishes it; start the SPEED+ transfer design.

Group 3: port the free-flyer task into an Isaac Lab task config; add the
operations-module constraints one at a time with metrics; keep the scripted
gate green on every scene upgrade; wire MLflow into the training loop from the
first run.

Admin (apmc5): infrastructure keeps pace with the teams; raise capacity,
access, or data needs directly with the admin.

## 12. Scope-change record

- 2026-07-02. Orbital mechanics, epoch lighting, measured-optics materials,
  expanded sensors, operations constraints, MMOD-grounded anomalies, SPEED+
  transfer, and the mission-rehearsal showcase added as max-plan scope; the
  Chapter 1 delimitations are lifted with data staged on-box. Simulation-only
  framing and all north_star hard gates unchanged.
