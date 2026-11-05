import sys
from pathlib import Path

from factory.config import ExperimentConfig


# --------------------------------------------------
# Project
# --------------------------------------------------

PROJECT_ROOT = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory"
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
#       configs/experiment_jwst001.yaml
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
# --------------------------------------------------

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

for frame in range(
    frames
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


    # --------------------------------------------------
    # Randomize scene exactly once for this frame
    #
    # If randomization components are disabled in YAML,
    # RandomizationManager leaves those scene properties
    # unchanged.
    # --------------------------------------------------

    randomizer.randomize(
        stage,
        manifest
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
