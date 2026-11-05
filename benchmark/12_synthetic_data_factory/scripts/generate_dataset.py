import os
import sys
from pathlib import Path

from factory.config import ExperimentConfig


# --------------------------------------------------
# Project
# --------------------------------------------------

PROJECT_ROOT = Path(
    os.environ.get(
        "FACTORY_PROJECT_ROOT",
        "/data/groups/benchmark/synthetic_data_factory"
    )
)


# --------------------------------------------------
# Run mode
#
# --prod <name> publishes to /data/shared/datasets/<name>,
# e.g. --prod jwst_synth_v0.1. Default (no --prod) writes to
# /data/groups/benchmark/runs. Strip both args before the
# config-path and Kit args below.
# --------------------------------------------------

PROD_NAME = None

if "--prod" in sys.argv:

    prod_index = sys.argv.index("--prod")

    if prod_index + 1 >= len(sys.argv):

        raise ValueError(
            "--prod requires a dataset name, "
            "e.g. --prod jwst_synth_v0.1"
        )

    PROD_NAME = sys.argv[prod_index + 1]

    del sys.argv[prod_index:prod_index + 2]

PROD_MODE = PROD_NAME is not None

print(
    f"Run mode: {'prod (' + PROD_NAME + ')' if PROD_MODE else 'dev'}"
)


# --------------------------------------------------
# Configuration
#
# Usage:
#
#   python scripts/generate_dataset.py
#
# defaults to:
#
#   configs/experiment001.yaml
#
# Or explicitly:
#
#   python scripts/generate_dataset.py \
#       configs/experiment_jwst001.yaml [--prod <name>]
# --------------------------------------------------

if len(sys.argv) > 1:

    config_path = Path(
        sys.argv[1]
    )

    if not config_path.is_absolute():

        config_path = (
            PROJECT_ROOT
            /
            config_path
        )

else:

    config_path = (
        PROJECT_ROOT
        /
        "configs/experiment001.yaml"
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
#
# This pipeline authors no physics APIs anywhere in
# factory/*.py; it is camera, lighting, and material
# domain randomization for image synthesis only. A
# source scene that ships PhysicsScene/collision APIs
# (e.g. Group 1's published scene, for Group 3's use)
# otherwise triggers Isaac Sim's automatic physics-scene
# parsing and convex-hull cooking on stage load, which
# this pipeline never needs and never queries.
# --------------------------------------------------

autocreate_physics_scene = os.environ.get(
    "FACTORY_AUTOCREATE_PHYSICS_SCENE",
    "true"
).lower() != "false"

print(
    f"Autocreate physics scene: {autocreate_physics_scene} "
    f"(FACTORY_AUTOCREATE_PHYSICS_SCENE)"
)

if not autocreate_physics_scene:

    simulation_config.setdefault(
        "extra_args",
        []
    ).append(
        "--/persistent/physics/autocreatePhysicsScene=false"
    )


from isaacsim import SimulationApp


simulation_app = SimulationApp(
    simulation_config
)


# --------------------------------------------------
# Isaac / factory imports
#
# Isaac-dependent modules are imported only after
# SimulationApp has started.
# --------------------------------------------------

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
    config,
    prod=PROD_MODE,
    prod_name=PROD_NAME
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


# --------------------------------------------------
# Dataset parameters
# --------------------------------------------------

# override lets the 1,000-frame drill run without editing the YAML config
frames = int(
    os.environ.get("FACTORY_FRAMES_OVERRIDE")
    or config.get("dataset")["frames"]
)

print(
    f"Frames: {frames}"
    + (
        " (FACTORY_FRAMES_OVERRIDE)"
        if os.environ.get("FACTORY_FRAMES_OVERRIDE")
        else " (config default)"
    )
)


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
#
# resume: a frame counts as already done if both its metadata
# sidecar and its RT capture exist, so a resumed run skips the
# expensive render instead of redoing it.
# --------------------------------------------------

dataset_dir_path = Path(experiment.dataset_dir)

done_frames = {
    i for i in range(frames)
    if (dataset_dir_path / f"frame_{i:04d}.json").exists()
    and (dataset_dir_path / f"rgb_rt_{i:04d}.png").exists()
}

if done_frames:
    print(f"Resume: {len(done_frames)}/{frames} frames already done, skipping those")

for frame in range(
    frames
):

    if frame in done_frames:
        print(f"Frame {frame + 1}/{frames} already done, skipping")
        continue

    print(
        "\n----------------------------------------"
    )

    print(
        f"FRAME {frame + 1}/{frames}"
    )

    print(
        "----------------------------------------"
    )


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
        frame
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


if bbox_refinement_cfg.get(
    "enabled",
    False
):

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
