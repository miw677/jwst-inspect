import os
import sys
from pathlib import Path

# Resolve imports/configs from this checkout, independent of the operator's home.
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
from factory.config import ExperimentConfig


# --------------------------------------------------
# Configuration
#
# Usage:
#
#   python benchmark/src/generation/generate_dataset.py
#
# defaults to:
#
#   configs/jwst_advanced_engineering.yaml
#
# Or explicitly:
#
#   python benchmark/src/generation/generate_dataset.py \
#       configs/jwst_advanced_engineering.yaml
# --------------------------------------------------

if len(sys.argv) > 1:

    config_path = Path(
        sys.argv[1]
    )

    if not config_path.is_absolute():

        config_path = (
            PROJECT_ROOT.parents[1]
            /
            config_path
        )

else:

    config_path = (
        PROJECT_ROOT.parents[1]
        /
        "configs/jwst_advanced_engineering.yaml"
    )


if not config_path.exists():

    raise FileNotFoundError(
        f"Configuration file not found: "
        f"{config_path}"
    )


print(
    "\n========================================"
)

print(
    "Configuration"
)

print(
    "========================================"
)

print(
    f"Config file: {config_path}"
)


config = ExperimentConfig(
    config_path
)


from split_registry import check_binding, frame_lineage
check_binding(config.data)

# --------------------------------------------------
# Renderer selection from YAML
# --------------------------------------------------

renderer_cfg = config.get(
    "renderer",
    {}
)

renderer_mode = renderer_cfg.get(
    "mode",
    "realtime"
)


# --------------------------------------------------
# Real-Time mode
# --------------------------------------------------

if renderer_mode == "realtime":

    realtime_cfg = renderer_cfg.get(
        "realtime",
        {}
    )

    renderer_name = realtime_cfg.get(
        "renderer",
        "RealTimePathTracing"
    )

    simulation_config = {
        "headless": True,
        "renderer": renderer_name
    }


# --------------------------------------------------
# Path-Traced mode
# --------------------------------------------------

elif renderer_mode == "pathtraced":

    pathtraced_cfg = renderer_cfg.get(
        "pathtraced",
        {}
    )

    renderer_name = pathtraced_cfg.get(
        "renderer",
        "PathTracing"
    )

    pathtracing_spp = int(
        pathtraced_cfg.get(
            "samples_per_pixel",
            128
        )
    )

    pathtracing_denoiser = bool(
        pathtraced_cfg.get(
            "denoiser",
            False
        )
    )

    pathtracing_max_bounces = int(
        pathtraced_cfg.get(
            "max_bounces",
            4
        )
    )

    simulation_config = {
        "headless":
            True,

        "renderer":
            renderer_name,

        "samples_per_pixel_per_frame":
            pathtracing_spp,

        "denoiser":
            pathtracing_denoiser,

        "max_bounces":
            pathtracing_max_bounces
    }


# --------------------------------------------------
# Counterfactual mode
#
# Start Isaac Sim once using RTX Real-Time 2.0.
#
# ReplicatorManager later captures:
#
#   RealTimePathTracing
#           ↓
#       PathTracing
#
# from the SAME randomized/frozen frame state.
# --------------------------------------------------

elif renderer_mode == "counterfactual":

    realtime_cfg = renderer_cfg.get(
        "realtime",
        {}
    )

    pathtraced_cfg = renderer_cfg.get(
        "pathtraced",
        {}
    )

    renderer_name = realtime_cfg.get(
        "renderer",
        "RealTimePathTracing"
    )

    pathtracing_renderer_name = (
        pathtraced_cfg.get(
            "renderer",
            "PathTracing"
        )
    )

    pathtracing_spp = int(
        pathtraced_cfg.get(
            "samples_per_pixel",
            128
        )
    )

    pathtracing_denoiser = bool(
        pathtraced_cfg.get(
            "denoiser",
            False
        )
    )

    pathtracing_max_bounces = int(
        pathtraced_cfg.get(
            "max_bounces",
            4
        )
    )
    counterfactual_capture = renderer_cfg.get("capture", "viewport")

    # Start the application in Real-Time.
    #
    # The SAME SimulationApp instance is later
    # switched to PathTracing inside ReplicatorManager.
    simulation_config = {
        "headless": True,
        "renderer": renderer_name
    }


# --------------------------------------------------
# Unsupported renderer
# --------------------------------------------------

else:

    raise ValueError(
        f"Unsupported renderer mode: "
        f"{renderer_mode}"
    )


# --------------------------------------------------
# Renderer configuration report
# --------------------------------------------------

print(
    "\n========================================"
)

print(
    "Renderer Configuration"
)

print(
    "========================================"
)

print(
    f"Renderer mode   : {renderer_mode}"
)

print(
    f"Startup renderer: {renderer_name}"
)


if renderer_mode == "pathtraced":

    print(
        f"Samples/pixel   : {pathtracing_spp}"
    )

    print(
        f"Denoiser        : {pathtracing_denoiser}"
    )

    print(
        f"Max bounces     : {pathtracing_max_bounces}"
    )


elif renderer_mode == "counterfactual":

    print(
        f"Side A          : {renderer_name}"
    )

    print(
        f"Side B          : {pathtracing_renderer_name}"
    )

    print(
        f"PT samples      : {pathtracing_spp}"
    )

    print(
        f"PT denoiser     : {pathtracing_denoiser}"
    )

    print(
        f"PT max bounces  : {pathtracing_max_bounces}"
    )


# --------------------------------------------------
# Start Isaac Sim
#
# SimulationApp is created exactly ONCE.
# --------------------------------------------------

from isaacsim import SimulationApp


if config.get('dashboard_capture'):
    import faulthandler
    faulthandler.dump_traceback_later(180,repeat=True)
    simulation_config.update(multi_gpu=False,limit_cpu_threads=int(os.environ['SLURM_CPUS_PER_TASK']))

simulation_app = SimulationApp(
    simulation_config
)


# --------------------------------------------------
# Isaac / factory imports
#
# Isaac-dependent modules are imported only after
# SimulationApp has started.
# --------------------------------------------------

# Deterministic-capture lane. Multi-GPU path tracing partitions the image across devices
# and aggregates the results, which is scheduling we do not control; an exact-byte
# experiment should not carry it. Opt-in only: production behaviour is unchanged.
if os.environ.get('FACTORY_DETERMINISTIC_CAPTURE') == '1':
    import carb
    _settings = carb.settings.get_settings()
    _settings.set('/renderer/multiGpu/enabled', False)
    print('deterministic capture: multiGpu ->',
          _settings.get('/renderer/multiGpu/enabled'),
          'activeGpu ->', _settings.get('/renderer/activeGpu'), flush=True)

if config.get('dashboard_capture'):
    import omni.timeline
    _dashboard_timeline=omni.timeline.get_timeline_interface()
    _dashboard_timeline.stop();_dashboard_timeline.set_auto_update(False)

from factory.experiment import ExperimentManager

from factory.scene import SceneManager

from factory.semantics import SemanticManager

from factory.analyzer import AnalyzerManager

from factory.manifest import ManifestManager

from factory.randomization import RandomizationManager

from factory.replicator import ReplicatorManager


print(
    "\n========================================"
)

print(
    "Synthetic Data Factory"
)

print(
    "========================================"
)


# --------------------------------------------------
# Experiment identity
# --------------------------------------------------

experiment = ExperimentManager(
    config
)

experiment_id = (
    experiment.build_identity()
)

experiment.prepare_experiment()

experiment.save_experiment_manifest()

experiment.save_config_snapshot()

run_id = (
    experiment.create_run()
)

experiment.save_run_manifest()


print(
    "\n========================================"
)

print(
    "Active Experiment"
)

print(
    "========================================"
)

print(
    "Experiment ID:"
)

print(
    f"  {experiment_id}"
)

print(
    "Run ID:"
)

print(
    f"  {run_id}"
)

print(
    "Renderer mode:"
)

print(
    f"  {renderer_mode}"
)


# --------------------------------------------------
# Load Scene
# --------------------------------------------------

print(
    "\nLoading scene..."
)

scene = SceneManager(
    config
)

# Capture a plain-data reference before the live context opens the overlay.
ingestion_check = None
ingestion_settings = config.get("ingestion_check", {})
if ingestion_settings.get("enabled", False):
    from factory.ingestion_check import IngestionCheck
    if config.get("randomization", {}).get("materials", {}).get("enabled", False):
        raise ValueError("Nominal ingestion check requires material randomization disabled")
    ingestion_check = IngestionCheck(ingestion_settings, config.get("output")["directory"])

stage = scene.load()


# --------------------------------------------------
# Re-apply renderer settings after stage load
# --------------------------------------------------

print(
    "\nRe-applying render settings after stage load..."
)

simulation_app.reset_render_settings()

for _ in range(10):

    simulation_app.update()

print(
    "✓ Render settings re-applied"
)


# --------------------------------------------------
# Apply semantic labels
# --------------------------------------------------

print(
    "\nApplying semantic labels..."
)

semantic_manager = SemanticManager(
    config
)

semantic_manager.apply(
    stage
)

semantic_results = (
    semantic_manager.inspect(
        stage
    )
)


invalid_semantics = [

    result

    for result in semantic_results

    if not result.get(
        "valid",
        False
    )
]


if invalid_semantics:

    raise RuntimeError(
        "Semantic validation failed."
    )


print(
    "\n✓ Semantic labeling and validation complete"
)


# --------------------------------------------------
# Allow USD stage to initialize
# --------------------------------------------------

for _ in range(30):

    simulation_app.update()


# Check the actual live stage after Factory load and semantic application.
if ingestion_check is not None:
    ingestion_check.verify(stage)
    if ingestion_settings.get("only", False):
        simulation_app.close()
        raise SystemExit(0)


# --------------------------------------------------
# Analyze Scene
# --------------------------------------------------

print(
    "\nAnalyzing scene..."
)

analyzer = AnalyzerManager(
    config
)

report = analyzer.analyze()


# --------------------------------------------------
# Build Manifest
# --------------------------------------------------

print(
    "\nBuilding manifest..."
)

manifest_manager = ManifestManager(
    config
)

manifest = manifest_manager.build(
    report
)


# --------------------------------------------------
# Managers
# --------------------------------------------------

randomizer = RandomizationManager(
    config
)

replicator = ReplicatorManager(
    config
)


if config.get('dashboard_capture'):
    from dashboard.dataset_native import install as install_dashboard_capture
    import omni.kit.viewport.utility as _dashboard_viewport_utility
    _dashboard_overview=_dashboard_viewport_utility.get_active_viewport()
    if _dashboard_overview:_dashboard_overview.updates_enabled=False
    install_dashboard_capture(replicator, stage, config)


# --------------------------------------------------
# Dataset parameters
# --------------------------------------------------

frames = config.get(
    "dataset"
)["frames"]


# --------------------------------------------------
# Camera path
#
# Camera selection is now configuration-driven.
#
# This makes the factory scene-agnostic:
#
# Golden scene:
#   /World/Camera
#
# JWST scene:
#   /root/Camera/Camera
#
# Existing configurations without camera.path
# remain backward compatible with /World/Camera.
# --------------------------------------------------

camera_cfg = config.get(
    "camera",
    {}
)

camera_path = camera_cfg.get(
    "path",
    "/World/Camera"
)


# --------------------------------------------------
# Validate configured camera before rendering
# --------------------------------------------------

camera_prim = stage.GetPrimAtPath(
    camera_path
)

if not camera_prim.IsValid():

    raise RuntimeError(
        "Configured camera path is invalid: "
        f"{camera_path}"
    )


if camera_prim.GetTypeName() != "Camera":

    raise RuntimeError(
        "Configured camera prim is not a Camera: "
        f"{camera_path} "
        f"(type={camera_prim.GetTypeName()})"
    )


print(
    "\n========================================"
)

print(
    "Camera Configuration"
)

print(
    "========================================"
)

print(
    f"Camera path: {camera_path}"
)

print(
    "✓ Configured camera validated"
)


# --------------------------------------------------
# Dataset report
# --------------------------------------------------

print(
    "\n========================================"
)

print(
    "Generating Synthetic Dataset"
)

print(
    "========================================"
)

print(
    f"Experiment ID: {experiment_id}"
)

print(
    f"Run ID       : {run_id}"
)

print(
    f"Renderer mode: {renderer_mode}"
)

print(
    f"Camera path  : {camera_path}"
)

print(
    f"Total frames : {frames}"
)

print(
    "Dataset path:"
)

print(
    f"  {experiment.dataset_dir}"
)


# --------------------------------------------------
# Frame generation loop
# --------------------------------------------------

from factory.shards import frame_range, is_partial

frame_start, frame_stop = frame_range(frames)
if is_partial(frames):
    if not config.get('randomization', {}).get('frame_indexed_reseed'):
        raise ValueError('A frame range needs frame_indexed_reseed so every frame is independent of render order')
    if not os.environ.get('FACTORY_RUN_ID') and not os.environ.get('FACTORY_RESUME_RUN_ID'):
        raise ValueError('A frame range needs FACTORY_RUN_ID (or FACTORY_RESUME_RUN_ID) so the shards share one run')
    print(f"\nFrame range: {frame_start}..{frame_stop - 1} of {frames} (shard of a named run)")

for frame in range(
    frame_start,
    frame_stop
):

    print(
        "\n----------------------------------------"
    )

    print(
        f"FRAME {frame + 1}/{frames}"
    )

    print(
        "----------------------------------------"
    )


    # Only hashed, complete frame sets may be skipped. Old existence-only
    # markers do not qualify and are regenerated in this private run.
    if os.environ.get('FACTORY_RESUME_RUN_ID') or os.environ.get('FACTORY_RUN_ID'):
        from factory.checkpoints import complete_frame
        if complete_frame(experiment.dataset_dir, frame):
            print(f'Resume: verified frame {frame:04d}, skipping')
            continue

    # --------------------------------------------------
    # Randomize scene exactly once for this frame
    #
    # If randomization components are disabled in YAML,
    # RandomizationManager leaves those scene properties
    # unchanged.
    # --------------------------------------------------

    randomizer.randomize(
        stage,
        manifest,
        frame_index=frame
    )


    # --------------------------------------------------
    # Let Isaac Sim update transforms/materials/lights
    # --------------------------------------------------

    for _ in range(5):

        simulation_app.update()


    # --------------------------------------------------
    # Capture randomization metadata
    # --------------------------------------------------

    metadata = (
        randomizer.get_record()
    )


    # --------------------------------------------------
    # Add experiment identity
    # --------------------------------------------------

    metadata[
        "experiment"
    ] = {

        "experiment_id":
            experiment_id,

        "run_id":
            run_id,

        "seed":
            experiment.seed,

        "renderer_mode":
            renderer_mode,

        "startup_renderer":
            renderer_name,

        "camera_path":
            camera_path,
    }
    if renderer_mode == "counterfactual":
        metadata["experiment"]["counterfactual_capture"] = counterfactual_capture


    # --------------------------------------------------
    # Single PathTracing mode metadata
    # --------------------------------------------------

    if renderer_mode == "pathtraced":

        metadata[
            "experiment"
        ][
            "pathtracing"
        ] = {

            "renderer":
                renderer_name,

            "samples_per_pixel":
                pathtracing_spp,

            "denoiser":
                pathtracing_denoiser,

            "max_bounces":
                pathtracing_max_bounces,
        }


    # --------------------------------------------------
    # Counterfactual renderer metadata
    # --------------------------------------------------

    elif renderer_mode == "counterfactual":

        metadata[
            "experiment"
        ][
            "counterfactual"
        ] = {

            "realtime": {

                "renderer":
                    renderer_name,
            },

            "pathtraced": {

                "renderer":
                    pathtracing_renderer_name,

                "samples_per_pixel":
                    pathtracing_spp,

                "denoiser":
                    pathtracing_denoiser,

                "max_bounces":
                    pathtracing_max_bounces,
            }
        }


    lineage = frame_lineage(config.data, run_id, frame)
    if lineage is not None:
        metadata['lineage'] = lineage

    contract_record = config.get('dataset_contract')
    if contract_record:
        metadata['schema_version'] = 'synthetic_schema_v2'
        metadata['frame_id'] = frame
        metadata['dataset_contract'] = contract_record
        from factory.checkpoints import digest
        metadata['material_bindings'] = {
            'path': '../ingestion_live.json',
            'sha256': digest(Path(experiment.run_dir) / 'ingestion_live.json'),
            'scope': 'authored_materials_preserved_no_material_randomization',
        }

    # --------------------------------------------------
    # Generate frame
    #
    # In counterfactual mode ReplicatorManager produces
    # the paired RT/PT RGB captures from the same frozen
    # frame state.
    #
    # Camera selection now comes from configuration.
    # --------------------------------------------------

    replicator.generate_frame(

        camera_path=camera_path,

        frame_id=frame,

        metadata=metadata
    )
    if renderer_mode == 'counterfactual':
        from factory.checkpoints import mark_complete
        mark_complete(experiment.dataset_dir, frame)



# --------------------------------------------------
# Final updates
# --------------------------------------------------

for _ in range(20):

    simulation_app.update()


# --------------------------------------------------
# Optional refined bbox post-processing
#
# This operates only on completed dataset artifacts.
# Replicator/rendering remains unchanged.
# --------------------------------------------------

bbox_refinement_cfg = config.get(
    "bbox_refinement",
    {}
)


defer_refinement = os.environ.get('FACTORY_DEFER_BBOX_REFINEMENT') == '1'
if bbox_refinement_cfg.get("enabled", False) and defer_refinement:
    print(
        "\nRefined bbox generation deferred (FACTORY_DEFER_BBOX_REFINEMENT=1); "
        "finalize_run.py refines every frame once all shards are complete."
    )
if bbox_refinement_cfg.get("enabled", False) and not defer_refinement:

    from factory.bbox_refinement import (
        refine_semantic_bboxes,
        save_refined_bboxes,
        generate_refined_bbox_preview,
    )


    dataset_dir = Path(
        experiment.dataset_dir
    )

    min_component_pixels = int(
        bbox_refinement_cfg.get(
            "min_component_pixels",
            50
        )
    )


    print(
        "\n========================================"
    )

    print(
        "BATCH REFINED BBOX GENERATION"
    )

    print(
        "========================================"
    )

    print(
        "Dataset:"
    )

    print(
        f"  {dataset_dir}"
    )

    print(
        "Min component pixels:"
    )

    print(
        f"  {min_component_pixels}"
    )


    # --------------------------------------------------
    # Discover semantic segmentation frames
    # --------------------------------------------------

    segmentation_files = sorted(
        dataset_dir.glob(
            "semantic_segmentation_*.png"
        )
    )


    if not segmentation_files:

        raise RuntimeError(
            "No semantic segmentation files found."
        )


    print(
        f"\nFrames discovered: "
        f"{len(segmentation_files)}"
    )


    successful_frames = 0
    failed_frames = 0
    skipped_frames = 0


    # --------------------------------------------------
    # Process each frame
    # --------------------------------------------------

    for segmentation_path in segmentation_files:

        frame_id = (
            segmentation_path
            .stem
            .replace(
                "semantic_segmentation_",
                ""
            )
        )


        classes_path = (
            dataset_dir
            /
            f"segmentation_classes_{frame_id}.json"
        )

        rgb_path = (
            dataset_dir
            /
            f"rgb_rt_{frame_id}.png"
        )

        refined_json_path = (
            dataset_dir
            /
            f"refined_bbox_{frame_id}.json"
        )

        refined_preview_path = (
            dataset_dir
            /
            f"refined_bbox_preview_{frame_id}.png"
        )


        # A resumed or finalized run already holds these; redoing them costs
        # ~1 s per frame and produces the same bytes.
        if refined_json_path.exists() and refined_preview_path.exists():
            skipped_frames += 1
            continue

        print(
            "\n----------------------------------------"
        )

        print(
            f"REFINED BBOX FRAME {frame_id}"
        )

        print(
            "----------------------------------------"
        )


        # --------------------------------------------------
        # Validate required inputs
        # --------------------------------------------------

        missing_inputs = []


        if not segmentation_path.exists():

            missing_inputs.append(
                segmentation_path
            )


        if not classes_path.exists():

            missing_inputs.append(
                classes_path
            )


        if not rgb_path.exists():

            missing_inputs.append(
                rgb_path
            )


        if missing_inputs:

            print(
                "FAILED: missing required inputs"
            )

            for missing_path in missing_inputs:

                print(
                    f"  {missing_path}"
                )

            failed_frames += 1

            continue


        try:

            # --------------------------------------------------
            # Generate refined boxes
            # --------------------------------------------------

            result = refine_semantic_bboxes(
                segmentation_image=
                    segmentation_path,

                segmentation_classes_json=
                    classes_path,

                min_component_pixels=
                    min_component_pixels,
            )


            # --------------------------------------------------
            # Save refined bbox JSON
            # --------------------------------------------------

            save_refined_bboxes(
                result,
                refined_json_path,
            )


            # --------------------------------------------------
            # Save refined bbox preview
            # --------------------------------------------------

            generate_refined_bbox_preview(
                rgb_path,
                result,
                refined_preview_path,
            )


            # --------------------------------------------------
            # Frame summary
            # --------------------------------------------------

            print(
                f"Components discovered : "
                f"{result['components_discovered']}"
            )

            print(
                f"Components rejected   : "
                f"{result['components_rejected']}"
            )

            print(
                f"Refined boxes         : "
                f"{result['box_count']}"
            )

            print(
                f"Classes preserved     : "
                f"{len(result['classes_preserved'])}"
            )

            print(
                "Saved:"
            )

            print(
                f"  {refined_json_path.name}"
            )

            print(
                f"  {refined_preview_path.name}"
            )


            successful_frames += 1


        except Exception as error:

            print(
                f"FAILED: {error}"
            )

            failed_frames += 1


    # --------------------------------------------------
    # Final bbox refinement summary
    # --------------------------------------------------

    print(
        "\n========================================"
    )

    print(
        "BATCH REFINEMENT COMPLETE"
    )

    print(
        "========================================"
    )

    print(
        f"Frames discovered : "
        f"{len(segmentation_files)}"
    )

    print(
        f"Frames successful : "
        f"{successful_frames}"
    )

    print(
        f"Frames failed     : "
        f"{failed_frames}"
    )
    print(
        f"Frames skipped    : "
        f"{skipped_frames} (already refined)"
    )


    if failed_frames > 0:

        raise RuntimeError(
            f"{failed_frames} frame(s) failed "
            "bbox refinement."
        )


print(
    "\n========================================"
)

print(
    "Synthetic dataset completed"
)

print(
    "========================================"
)

print(
    "Experiment ID:"
)

print(
    f"  {experiment_id}"
)

print(
    "Run ID:"
)

print(
    f"  {run_id}"
)

print(
    "Renderer mode:"
)

print(
    f"  {renderer_mode}"
)

print(
    "Camera path:"
)

print(
    f"  {camera_path}"
)

print(
    "Dataset:"
)

print(
    f"  {experiment.dataset_dir}"
)


# --------------------------------------------------
# Intentionally no simulation_app.close()
#
# Isaac Sim headless Replicator jobs have previously
# shown shutdown instability during explicit close.
# --------------------------------------------------
