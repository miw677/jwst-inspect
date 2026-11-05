from pathlib import Path
import json
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory"
)

CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "experiment001.yaml"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "output"
    / "counterfactual_twin_test"
)

STATE_DIR = OUTPUT_ROOT / "scene_states"
REALTIME_DIR = OUTPUT_ROOT / "realtime"
PATHTRACED_DIR = OUTPUT_ROOT / "pathtraced"
VALIDATION_DIR = OUTPUT_ROOT / "validation"

for directory in [
    STATE_DIR,
    REALTIME_DIR,
    PATHTRACED_DIR,
    VALIDATION_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# LOAD CONFIG BEFORE SIMULATIONAPP
# ============================================================

from factory.config import ExperimentConfig


config = ExperimentConfig(
    CONFIG_PATH
)

WIDTH = int(
    config.get("camera")["resolution"]["width"]
)

HEIGHT = int(
    config.get("camera")["resolution"]["height"]
)

RANDOM_SEED = (
    config.get(
        "randomization",
        {}
    ).get("seed")
)


# ============================================================
# START ISAAC SIM
# ============================================================

from isaacsim import SimulationApp


simulation_app = SimulationApp(
    {
        "headless": True,
        "renderer": "RealTimePathTracing",
        "denoiser": False,
        "samples_per_pixel_per_frame": 128,
        "max_bounces": 4,
    }
)


# ============================================================
# ISAAC IMPORTS AFTER SIMULATIONAPP
# ============================================================

import carb
import omni.kit.app
import omni.kit.viewport.utility as vp_utils
import omni.replicator.core as rep
import omni.usd

from pxr import UsdGeom, UsdRender

from factory.scene import SceneManager
from factory.semantics import SemanticManager
from factory.analyzer import AnalyzerManager
from factory.manifest import ManifestManager
from factory.randomization import RandomizationManager


settings = carb.settings.get_settings()


# ============================================================
# HELPERS
# ============================================================

def save_json(path, data):
    with open(path, "w") as file:
        json.dump(
            data,
            file,
            indent=4
        )


def load_rgb(path):
    return np.asarray(
        Image.open(path).convert("RGB")
    )


def clear_pngs(directory):
    for png in directory.glob("*.png"):
        png.unlink()


def wait_for_capture_done(
    capture,
    maximum_updates=1000
):
    for update_number in range(
        maximum_updates
    ):
        simulation_app.update()

        if capture.done:
            return update_number + 1

    raise RuntimeError(
        "Capture did not reach done state."
    )


def wait_for_png(
    directory,
    previous_files,
    maximum_updates=300
):
    for update_number in range(
        maximum_updates
    ):
        simulation_app.update()

        current_files = set(
            directory.glob("*.png")
        )

        new_files = (
            current_files
            -
            previous_files
        )

        if new_files:
            ordered = sorted(
                new_files,
                key=lambda item:
                    item.stat().st_mtime
            )

            return (
                ordered[-1],
                update_number + 1
            )

        time.sleep(0.01)

    return None, maximum_updates


def normalize_capture_file(
    source,
    destination
):
    if destination.exists():
        destination.unlink()

    shutil.copy2(
        source,
        destination
    )


def print_rgb_stats(
    label,
    image
):
    print(f"\n{label}")
    print("Shape:", image.shape)
    print("dtype:", image.dtype)
    print("Min:", int(image.min()))
    print("Max:", int(image.max()))
    print("Mean:", float(image.mean()))
    print(
        "Nonzero:",
        int(
            np.count_nonzero(image)
        )
    )


def force_resolution():
    settings.set(
        "/app/renderer/resolution/width",
        WIDTH
    )

    settings.set(
        "/app/renderer/resolution/height",
        HEIGHT
    )

    viewport = (
        vp_utils.get_active_viewport()
    )

    if viewport is None:
        raise RuntimeError(
            "No active viewport available."
        )

    viewport.set_texture_resolution(
        (
            WIDTH,
            HEIGHT
        )
    )

    for _ in range(10):
        simulation_app.update()

    return viewport


def lock_viewport_camera():
    viewport = (
        vp_utils.get_active_viewport()
    )

    if viewport is None:
        raise RuntimeError(
            "No active viewport available."
        )

    viewport.camera_path = (
        "/World/Camera"
    )

    for _ in range(20):
        simulation_app.update()

    return viewport


# ============================================================
# USD CAMERA SNAPSHOT
# ============================================================

def camera_snapshot(
    stage,
    label
):
    camera_prim = (
        stage.GetPrimAtPath(
            "/World/Camera"
        )
    )

    if not camera_prim.IsValid():
        raise RuntimeError(
            "/World/Camera is invalid."
        )

    xformable = UsdGeom.Xformable(
        camera_prim
    )

    matrix = (
        xformable.ComputeLocalToWorldTransform(
            0
        )
    )

    camera = UsdGeom.Camera(
        camera_prim
    )

    focal_length = (
        camera.GetFocalLengthAttr().Get()
    )

    horizontal_aperture = (
        camera.GetHorizontalApertureAttr().Get()
    )

    vertical_aperture = (
        camera.GetVerticalApertureAttr().Get()
    )

    clipping_range = (
        camera.GetClippingRangeAttr().Get()
    )

    projection = (
        camera.GetProjectionAttr().Get()
    )

    matrix_rows = []

    for row in range(4):
        matrix_rows.append(
            [
                float(
                    matrix[row][col]
                )
                for col in range(4)
            ]
        )

    snapshot = {
        "label":
            label,

        "matrix":
            matrix_rows,

        "focal_length":
            float(focal_length),

        "horizontal_aperture":
            float(horizontal_aperture),

        "vertical_aperture":
            float(vertical_aperture),

        "clipping_range":
            [
                float(clipping_range[0]),
                float(clipping_range[1]),
            ],

        "projection":
            str(projection),
    }

    print(
        "\n============================================================"
    )
    print(label)
    print(
        "============================================================"
    )

    print(
        "Camera matrix:"
    )

    for row in matrix_rows:
        print(row)

    print(
        "Focal length:",
        focal_length
    )

    print(
        "Horizontal aperture:",
        horizontal_aperture
    )

    print(
        "Vertical aperture:",
        vertical_aperture
    )

    print(
        "Clipping range:",
        clipping_range
    )

    print(
        "Projection:",
        projection
    )

    return snapshot


# ============================================================
# RENDER PRODUCT SNAPSHOT
# ============================================================

def render_product_snapshot(
    stage,
    render_product_path,
    label
):
    prim = stage.GetPrimAtPath(
        render_product_path
    )

    if not prim.IsValid():
        raise RuntimeError(
            "RenderProduct is invalid: "
            f"{render_product_path}"
        )

    product = UsdRender.Product(
        prim
    )

    camera_targets = (
        product
        .GetCameraRel()
        .GetTargets()
    )

    resolution = (
        product
        .GetResolutionAttr()
        .Get()
    )

    snapshot = {
        "label":
            label,

        "path":
            str(
                prim.GetPath()
            ),

        "type":
            prim.GetTypeName(),

        "camera_targets":
            [
                str(target)
                for target in camera_targets
            ],

        "resolution":
            (
                [
                    int(resolution[0]),
                    int(resolution[1]),
                ]
                if resolution is not None
                else None
            ),
    }

    print(
        "\n============================================================"
    )
    print(label)
    print(
        "============================================================"
    )

    print(
        "RenderProduct path:",
        snapshot["path"]
    )

    print(
        "RenderProduct type:",
        snapshot["type"]
    )

    print(
        "RenderProduct cameras:",
        snapshot["camera_targets"]
    )

    print(
        "RenderProduct resolution:",
        snapshot["resolution"]
    )

    return snapshot


# ============================================================
# CAMERA SNAPSHOT COMPARISON
# ============================================================

def snapshots_equal(
    snapshot_a,
    snapshot_b,
    tolerance=1e-9
):
    matrix_a = np.asarray(
        snapshot_a["matrix"],
        dtype=np.float64
    )

    matrix_b = np.asarray(
        snapshot_b["matrix"],
        dtype=np.float64
    )

    matrix_equal = np.allclose(
        matrix_a,
        matrix_b,
        atol=tolerance,
        rtol=0.0
    )

    properties_equal = (
        abs(
            snapshot_a["focal_length"]
            -
            snapshot_b["focal_length"]
        )
        <= tolerance

        and

        abs(
            snapshot_a["horizontal_aperture"]
            -
            snapshot_b["horizontal_aperture"]
        )
        <= tolerance

        and

        abs(
            snapshot_a["vertical_aperture"]
            -
            snapshot_b["vertical_aperture"]
        )
        <= tolerance

        and

        snapshot_a["projection"]
        ==
        snapshot_b["projection"]
    )

    return (
        matrix_equal
        and
        properties_equal
    )


# ============================================================
# RENDER PRODUCT SNAPSHOT COMPARISON
# ============================================================

def render_product_snapshots_equal(
    snapshot_a,
    snapshot_b
):
    return (
        snapshot_a["path"]
        ==
        snapshot_b["path"]

        and

        snapshot_a["type"]
        ==
        snapshot_b["type"]

        and

        snapshot_a["camera_targets"]
        ==
        snapshot_b["camera_targets"]

        and

        snapshot_a["resolution"]
        ==
        snapshot_b["resolution"]
    )


# ============================================================
# VALIDATION IMAGE HELPERS
# ============================================================

def save_side_by_side(
    realtime,
    pathtraced,
    output_path
):
    rt_image = Image.fromarray(
        realtime
    )

    pt_image = Image.fromarray(
        pathtraced
    )

    canvas = Image.new(
        "RGB",
        (
            WIDTH * 2,
            HEIGHT + 40
        ),
        (
            0,
            0,
            0
        )
    )

    canvas.paste(
        rt_image,
        (
            0,
            40
        )
    )

    canvas.paste(
        pt_image,
        (
            WIDTH,
            40
        )
    )

    draw = ImageDraw.Draw(
        canvas
    )

    draw.text(
        (
            10,
            10
        ),
        "Real-Time Kit Capture",
        fill=(
            255,
            255,
            255
        )
    )

    draw.text(
        (
            WIDTH + 10,
            10
        ),
        "PathTracing Kit Capture",
        fill=(
            255,
            255,
            255
        )
    )

    canvas.save(
        output_path
    )


def save_absolute_difference(
    realtime,
    pathtraced,
    output_path
):
    difference = np.abs(
        realtime.astype(
            np.int16
        )
        -
        pathtraced.astype(
            np.int16
        )
    ).astype(
        np.uint8
    )

    Image.fromarray(
        difference
    ).save(
        output_path
    )


# ============================================================
# ENABLE CAPTURE EXTENSION
# ============================================================

extension_manager = (
    omni.kit.app.get_app()
    .get_extension_manager()
)

CAPTURE_EXTENSION = (
    "omni.kit.capture.viewport"
)

extension_manager.set_extension_enabled_immediate(
    CAPTURE_EXTENSION,
    True
)

for _ in range(20):
    simulation_app.update()


from omni.kit.capture.viewport import (
    CaptureExtension,
    CaptureOptions,
    CaptureRenderPreset,
)


# ============================================================
# LOAD SCENE
# ============================================================

print(
    "\n============================================================"
)
print(
    "LOAD SCENE"
)
print(
    "============================================================"
)


scene_manager = SceneManager(
    config
)

stage = scene_manager.load()

if stage is None:
    raise RuntimeError(
        "SceneManager returned no stage."
    )

for _ in range(30):
    simulation_app.update()


# ============================================================
# SEMANTICS
# ============================================================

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


# ============================================================
# ANALYZER + MANIFEST
# ============================================================

analyzer = AnalyzerManager(
    config
)

report = analyzer.analyze()

manifest_manager = ManifestManager(
    config
)

manifest = manifest_manager.build(
    report
)


# ============================================================
# RANDOMIZE EXACTLY ONCE
# ============================================================

print(
    "\n============================================================"
)
print(
    "RANDOMIZE EXACTLY ONCE"
)
print(
    "============================================================"
)


randomizer = RandomizationManager(
    config
)

randomizer.randomize(
    stage,
    manifest,
    0  # standalone single-shot analysis, not a frame loop
)

for _ in range(20):
    simulation_app.update()

randomization_record = (
    randomizer.get_record()
)

print(
    json.dumps(
        randomization_record,
        indent=4
    )
)


# ============================================================
# FREEZE STATE
# ============================================================

state_json_path = (
    STATE_DIR
    / "frame_0000.json"
)

state_usd_path = (
    STATE_DIR
    / "frame_0000.usd"
)

stage.GetRootLayer().Export(
    str(
        state_usd_path
    )
)

print(
    "\nFrozen USD exported:"
)

print(
    state_usd_path
)


# ============================================================
# CREATE ONE SHARED RENDER PRODUCT
# ============================================================

print(
    "\n============================================================"
)
print(
    "CREATE SHARED RENDER PRODUCT"
)
print(
    "============================================================"
)


render_product = rep.create.render_product(
    "/World/Camera",
    (
        WIDTH,
        HEIGHT
    ),
    name="CounterfactualTwin"
)

for _ in range(20):
    simulation_app.update()


render_product_paths = []

for prim in stage.Traverse():
    if prim.GetTypeName() == "RenderProduct":
        render_product_paths.append(
            str(
                prim.GetPath()
            )
        )


print(
    "\nAll RenderProducts found:"
)

for discovered_path in render_product_paths:
    print(
        "  ",
        discovered_path
    )


if not render_product_paths:
    raise RuntimeError(
        "No RenderProduct found."
    )


render_product_path = (
    render_product_paths[-1]
)

print(
    "\nSelected RenderProduct:",
    render_product_path
)


# ============================================================
# INITIAL RENDER PRODUCT INSPECTION
# ============================================================

initial_render_product_snapshot = (
    render_product_snapshot(
        stage,
        render_product_path,
        "INITIAL SHARED RENDER PRODUCT"
    )
)


# ============================================================
# COMMON KIT CAPTURE FUNCTION
# ============================================================

def kit_capture(
    label,
    renderer_mode,
    capture_preset,
    output_directory,
    path_trace_spp=None
):
    print(
        "\n============================================================"
    )
    print(label)
    print(
        "============================================================"
    )

    clear_pngs(
        output_directory
    )

    # --------------------------------------------------------
    # SELECT RENDERER
    # --------------------------------------------------------

    settings.set(
        "/rtx/rendermode",
        renderer_mode
    )

    settings.set(
        "/renderer/multiGpu/enabled",
        False
    )

    if renderer_mode == "PathTracing":
        settings.set(
            "/rtx/pathtracing/optixDenoiser/enabled",
            False
        )

        settings.set(
            "/rtx/pathtracing/spp",
            128
        )

        settings.set(
            "/rtx/pathtracing/totalSpp",
            128
        )

        settings.set(
            "/rtx/pathtracing/maxBounces",
            4
        )

    # --------------------------------------------------------
    # FORCE COMMON RESOLUTION
    # --------------------------------------------------------

    viewport = force_resolution()

    # --------------------------------------------------------
    # FORCE VIEWPORT TO USD CAMERA
    # --------------------------------------------------------

    viewport = lock_viewport_camera()

    print(
        "\nRenderer:",
        settings.get(
            "/rtx/rendermode"
        )
    )

    print(
        "Viewport camera:",
        viewport.camera_path
    )

    print(
        "RenderProduct:",
        render_product_path
    )

    # --------------------------------------------------------
    # CAMERA STATE BEFORE CAPTURE
    # --------------------------------------------------------

    snapshot_before = (
        camera_snapshot(
            stage,
            f"{label} — CAMERA BEFORE"
        )
    )

    # --------------------------------------------------------
    # RENDER PRODUCT STATE BEFORE CAPTURE
    # --------------------------------------------------------

    render_product_before = (
        render_product_snapshot(
            stage,
            render_product_path,
            f"{label} — RENDER PRODUCT BEFORE"
        )
    )

    # --------------------------------------------------------
    # PREPARE KIT CAPTURE
    # --------------------------------------------------------

    capture = (
        CaptureExtension.get_instance()
    )

    options = CaptureOptions()

    options.camera = (
        "/World/Camera"
    )

    options.output_folder = str(
        output_directory
    )

    options.file_name = (
        "rgb_0000"
    )

    options.file_type = (
        ".png"
    )

    options.render_preset = (
        capture_preset
    )

    options.render_product = (
        render_product_path
    )

    options.res_width = (
        WIDTH
    )

    options.res_height = (
        HEIGHT
    )

    options.overwrite_existing_frames = (
        True
    )

    if path_trace_spp is not None:
        options.path_trace_spp = (
            path_trace_spp
        )

    capture.options = (
        options
    )

    previous_files = set(
        output_directory.glob(
            "*.png"
        )
    )

    # --------------------------------------------------------
    # START CAPTURE
    # --------------------------------------------------------

    started = capture.start()

    print(
        "\ncapture.start():",
        started
    )

    if not started:
        raise RuntimeError(
            f"{label}: capture.start() failed."
        )

    done_updates = (
        wait_for_capture_done(
            capture
        )
    )

    print(
        "capture.done after:",
        done_updates
    )

    # --------------------------------------------------------
    # WAIT FOR PNG
    # --------------------------------------------------------

    generated_path, flush_updates = (
        wait_for_png(
            output_directory,
            previous_files
        )
    )

    if generated_path is None:
        raise RuntimeError(
            f"{label}: PNG never appeared."
        )

    print(
        "PNG flush updates:",
        flush_updates
    )

    normalized_path = (
        output_directory
        / "rgb_0000.png"
    )

    normalize_capture_file(
        generated_path,
        normalized_path
    )

    for _ in range(10):
        simulation_app.update()

    # --------------------------------------------------------
    # CAMERA STATE AFTER CAPTURE
    # --------------------------------------------------------

    snapshot_after = (
        camera_snapshot(
            stage,
            f"{label} — CAMERA AFTER"
        )
    )

    # --------------------------------------------------------
    # RENDER PRODUCT STATE AFTER CAPTURE
    # --------------------------------------------------------

    render_product_after = (
        render_product_snapshot(
            stage,
            render_product_path,
            f"{label} — RENDER PRODUCT AFTER"
        )
    )

    # --------------------------------------------------------
    # LOAD IMAGE
    # --------------------------------------------------------

    image = load_rgb(
        normalized_path
    )

    print_rgb_stats(
        label,
        image
    )

    print(
        "Actual resolution:",
        f"{image.shape[1]} x {image.shape[0]}"
    )

    if (
        image.shape[1] != WIDTH
        or
        image.shape[0] != HEIGHT
    ):
        raise RuntimeError(
            f"{label}: invalid resolution."
        )

    # --------------------------------------------------------
    # VALIDATE CAMERA STABILITY
    # --------------------------------------------------------

    camera_stable = snapshots_equal(
        snapshot_before,
        snapshot_after
    )

    print(
        "\nCamera stable during capture:",
        camera_stable
    )

    if not camera_stable:
        raise RuntimeError(
            f"{label}: camera changed during capture."
        )

    # --------------------------------------------------------
    # VALIDATE RENDER PRODUCT STABILITY
    # --------------------------------------------------------

    render_product_stable = (
        render_product_snapshots_equal(
            render_product_before,
            render_product_after
        )
    )

    print(
        "RenderProduct stable during capture:",
        render_product_stable
    )

    if not render_product_stable:
        raise RuntimeError(
            f"{label}: RenderProduct changed "
            "during capture."
        )

    return {
        "image":
            image,

        "path":
            normalized_path,

        "camera_before":
            snapshot_before,

        "camera_after":
            snapshot_after,

        "render_product_before":
            render_product_before,

        "render_product_after":
            render_product_after,

        "viewport_camera":
            str(
                viewport.camera_path
            ),
    }


# ============================================================
# REAL-TIME KIT CAPTURE
# ============================================================

realtime_result = kit_capture(
    label=(
        "SIDE A — RTX REAL-TIME 2.0 / KIT"
    ),
    renderer_mode=(
        "RealTimePathTracing"
    ),
    capture_preset=(
        CaptureRenderPreset.REAL_TIME_PATHTRACING
    ),
    output_directory=(
        REALTIME_DIR
    ),
    path_trace_spp=None,
)


# ============================================================
# COUNTERFACTUAL LOCK
# ============================================================

print(
    "\n============================================================"
)
print(
    "COUNTERFACTUAL LOCK"
)
print(
    "============================================================"
)

print(
    "No randomization occurs below this point."
)

print(
    "The same live USD stage, camera, geometry, materials, "
    "lighting, resolution, and RenderProduct must now be used."
)


# ============================================================
# PATHTRACING KIT CAPTURE
# ============================================================

pathtraced_result = kit_capture(
    label=(
        "SIDE B — RTX INTERACTIVE PATHTRACING / KIT"
    ),
    renderer_mode=(
        "PathTracing"
    ),
    capture_preset=(
        CaptureRenderPreset.PATH_TRACE
    ),
    output_directory=(
        PATHTRACED_DIR
    ),
    path_trace_spp=128,
)


# ============================================================
# CROSS-CAPTURE CAMERA VALIDATION
# ============================================================

print(
    "\n============================================================"
)
print(
    "CROSS-CAPTURE CAMERA VALIDATION"
)
print(
    "============================================================"
)


rt_before = (
    realtime_result[
        "camera_before"
    ]
)

pt_before = (
    pathtraced_result[
        "camera_before"
    ]
)

cross_camera_equal = (
    snapshots_equal(
        rt_before,
        pt_before
    )
)

print(
    "RT camera == PT camera:",
    cross_camera_equal
)

print(
    "RT viewport camera:",
    realtime_result[
        "viewport_camera"
    ]
)

print(
    "PT viewport camera:",
    pathtraced_result[
        "viewport_camera"
    ]
)


if not cross_camera_equal:
    raise RuntimeError(
        "Counterfactual invalid: "
        "RT and PT USD camera state differ."
    )


# ============================================================
# CROSS-CAPTURE RENDER PRODUCT VALIDATION
# ============================================================

print(
    "\n============================================================"
)
print(
    "CROSS-CAPTURE RENDER PRODUCT VALIDATION"
)
print(
    "============================================================"
)


rt_render_product = (
    realtime_result[
        "render_product_before"
    ]
)

pt_render_product = (
    pathtraced_result[
        "render_product_before"
    ]
)

cross_render_product_equal = (
    render_product_snapshots_equal(
        rt_render_product,
        pt_render_product
    )
)

print(
    "RT RenderProduct == PT RenderProduct:",
    cross_render_product_equal
)

print(
    "RT RenderProduct camera targets:",
    rt_render_product[
        "camera_targets"
    ]
)

print(
    "PT RenderProduct camera targets:",
    pt_render_product[
        "camera_targets"
    ]
)

print(
    "RT RenderProduct resolution:",
    rt_render_product[
        "resolution"
    ]
)

print(
    "PT RenderProduct resolution:",
    pt_render_product[
        "resolution"
    ]
)


if not cross_render_product_equal:
    raise RuntimeError(
        "Counterfactual invalid: "
        "RT and PT RenderProduct state differ."
    )


# ============================================================
# EXPECTED CAMERA RELATIONSHIP
# ============================================================

expected_camera = (
    "/World/Camera"
)

rt_camera_targets = (
    rt_render_product[
        "camera_targets"
    ]
)

pt_camera_targets = (
    pt_render_product[
        "camera_targets"
    ]
)

rt_uses_expected_camera = (
    expected_camera
    in
    rt_camera_targets
)

pt_uses_expected_camera = (
    expected_camera
    in
    pt_camera_targets
)

print(
    "\nRT RenderProduct uses /World/Camera:",
    rt_uses_expected_camera
)

print(
    "PT RenderProduct uses /World/Camera:",
    pt_uses_expected_camera
)


if not rt_uses_expected_camera:
    raise RuntimeError(
        "Real-Time RenderProduct is not "
        "bound to /World/Camera."
    )

if not pt_uses_expected_camera:
    raise RuntimeError(
        "PathTracing RenderProduct is not "
        "bound to /World/Camera."
    )


# ============================================================
# IMAGE DIMENSION VALIDATION
# ============================================================

realtime_rgb = (
    realtime_result[
        "image"
    ]
)

pathtraced_rgb = (
    pathtraced_result[
        "image"
    ]
)


if (
    realtime_rgb.shape
    !=
    pathtraced_rgb.shape
):
    raise RuntimeError(
        "Counterfactual invalid: "
        "image dimensions differ."
    )


# ============================================================
# VALIDATION OUTPUTS
# ============================================================

side_by_side_path = (
    VALIDATION_DIR
    / "01_side_by_side.png"
)

absolute_difference_path = (
    VALIDATION_DIR
    / "02_absolute_difference.png"
)


save_side_by_side(
    realtime_rgb,
    pathtraced_rgb,
    side_by_side_path
)

save_absolute_difference(
    realtime_rgb,
    pathtraced_rgb,
    absolute_difference_path
)


# ============================================================
# METRICS
# ============================================================

difference = (
    realtime_rgb.astype(
        np.float32
    )
    -
    pathtraced_rgb.astype(
        np.float32
    )
)

absolute_difference = np.abs(
    difference
)

mae = float(
    np.mean(
        absolute_difference
    )
)

rmse = float(
    np.sqrt(
        np.mean(
            difference ** 2
        )
    )
)

normalized_rmse = (
    rmse
    /
    255.0
)


# ============================================================
# SAVE FINAL STATE / MANIFEST
# ============================================================

state_metadata = {
    "frame_id":
        0,

    "seed":
        RANDOM_SEED,

    "randomization_count":
        1,

    "randomization":
        randomization_record,

    "camera_validation": {
        "rt_before":
            rt_before,

        "pt_before":
            pt_before,

        "identical":
            cross_camera_equal,
    },

    "render_product_validation": {
        "initial":
            initial_render_product_snapshot,

        "rt_before":
            realtime_result[
                "render_product_before"
            ],

        "rt_after":
            realtime_result[
                "render_product_after"
            ],

        "pt_before":
            pathtraced_result[
                "render_product_before"
            ],

        "pt_after":
            pathtraced_result[
                "render_product_after"
            ],

        "identical_between_renderers":
            cross_render_product_equal,

        "rt_uses_world_camera":
            rt_uses_expected_camera,

        "pt_uses_world_camera":
            pt_uses_expected_camera,
    },
}

save_json(
    state_json_path,
    state_metadata
)


pair_manifest = {
    "frame_id":
        0,

    "same_camera":
        cross_camera_equal,

    "same_render_product":
        cross_render_product_equal,

    "same_capture_pipeline":
        True,

    "same_resolution":
        True,

    "same_randomized_state":
        True,

    "render_product":
        render_product_path,

    "render_product_camera_targets":
        rt_render_product[
            "camera_targets"
        ],

    "render_product_resolution":
        rt_render_product[
            "resolution"
        ],

    "realtime": {
        "renderer":
            "RealTimePathTracing",

        "file":
            str(
                realtime_result[
                    "path"
                ]
            ),
    },

    "pathtraced": {
        "renderer":
            "PathTracing",

        "spp":
            128,

        "denoiser":
            False,

        "file":
            str(
                pathtraced_result[
                    "path"
                ]
            ),
    },

    "metrics": {
        "mae":
            mae,

        "rmse":
            rmse,

        "normalized_rmse":
            normalized_rmse,
    },

    "validation": {
        "side_by_side":
            str(
                side_by_side_path
            ),

        "absolute_difference":
            str(
                absolute_difference_path
            ),
    },
}


save_json(
    OUTPUT_ROOT
    / "counterfactual_pair.json",
    pair_manifest
)


# ============================================================
# FINAL REPORT
# ============================================================

print(
    "\n============================================================"
)
print(
    "FINAL RESULT"
)
print(
    "============================================================"
)

print(
    "RT/PT USD camera identical:",
    cross_camera_equal
)

print(
    "RT/PT RenderProduct identical:",
    cross_render_product_equal
)

print(
    "RT RenderProduct uses /World/Camera:",
    rt_uses_expected_camera
)

print(
    "PT RenderProduct uses /World/Camera:",
    pt_uses_expected_camera
)

print(
    "Shared RenderProduct:",
    render_product_path
)

print(
    "RenderProduct camera targets:",
    rt_render_product[
        "camera_targets"
    ]
)

print(
    "RenderProduct resolution:",
    rt_render_product[
        "resolution"
    ]
)

print(
    "Image shape:",
    realtime_rgb.shape
)

print(
    "MAE:",
    mae
)

print(
    "RMSE:",
    rmse
)

print(
    "Normalized RMSE:",
    normalized_rmse
)

print(
    "\nSide-by-side:"
)

print(
    side_by_side_path
)

print(
    "\nAbsolute difference:"
)

print(
    absolute_difference_path
)


for _ in range(10):
    simulation_app.update()


# Intentionally no explicit simulation_app.close()
