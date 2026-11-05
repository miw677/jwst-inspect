from pathlib import Path

import numpy as np


# --------------------------------------------------
# Output
# --------------------------------------------------

OUTPUT_DIR = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory/"
    "output/pathtracing_kit_capture_test"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# Start Isaac Sim FIRST
# --------------------------------------------------

from isaacsim import SimulationApp


simulation_app = SimulationApp(
    {
        "headless": True,
        "renderer": "PathTracing",
        "samples_per_pixel_per_frame": 128,
        "denoiser": False,
        "max_bounces": 4,
    }
)


# --------------------------------------------------
# Isaac / Kit imports AFTER SimulationApp
# --------------------------------------------------

import carb
import omni.kit.app
import omni.usd
import omni.replicator.core as rep

from pxr import (
    Gf,
    Sdf,
    UsdGeom,
    UsdLux,
)


print("\n========================================")
print("Kit PathTracing Capture Diagnostic")
print("========================================")


# --------------------------------------------------
# Enable Capture extension
# --------------------------------------------------

extension_manager = (
    omni.kit.app.get_app()
    .get_extension_manager()
)

capture_extension_name = (
    "omni.kit.capture.viewport"
)


print("\n========================================")
print("ENABLE CAPTURE EXTENSION")
print("========================================")

print(
    "Before:",
    extension_manager.is_extension_enabled(
        capture_extension_name
    )
)


extension_manager.set_extension_enabled_immediate(
    capture_extension_name,
    True
)


for _ in range(20):

    simulation_app.update()


print(
    "After:",
    extension_manager.is_extension_enabled(
        capture_extension_name
    )
)


# --------------------------------------------------
# Import capture API only after enabling extension
# --------------------------------------------------

from omni.kit.capture.viewport import (
    CaptureExtension,
    CaptureOptions,
    CaptureRenderPreset,
)


# --------------------------------------------------
# Create stage
# --------------------------------------------------

omni.usd.get_context().new_stage()

stage = omni.usd.get_context().get_stage()


world = UsdGeom.Xform.Define(
    stage,
    Sdf.Path("/World")
)

stage.SetDefaultPrim(
    world.GetPrim()
)


# --------------------------------------------------
# Cube
# --------------------------------------------------

cube = UsdGeom.Cube.Define(
    stage,
    Sdf.Path("/World/Cube")
)

cube.CreateSizeAttr(
    2.0
)


# --------------------------------------------------
# Ground
# --------------------------------------------------

ground = UsdGeom.Cube.Define(
    stage,
    Sdf.Path("/World/Ground")
)

ground.CreateSizeAttr(
    1.0
)

ground.AddScaleOp().Set(
    Gf.Vec3f(
        20.0,
        20.0,
        0.2
    )
)

ground.AddTranslateOp().Set(
    Gf.Vec3d(
        0.0,
        0.0,
        -1.1
    )
)


# --------------------------------------------------
# Camera
# --------------------------------------------------

camera = UsdGeom.Camera.Define(
    stage,
    Sdf.Path("/World/Camera")
)

camera.AddTranslateOp().Set(
    Gf.Vec3d(
        0.0,
        -8.0,
        3.0
    )
)

camera.AddRotateXYZOp().Set(
    Gf.Vec3f(
        68.0,
        0.0,
        0.0
    )
)


# --------------------------------------------------
# Light
# --------------------------------------------------

light = UsdLux.SphereLight.Define(
    stage,
    Sdf.Path("/World/TestLight")
)

light.CreateIntensityAttr(
    30000.0
)

light.CreateRadiusAttr(
    2.0
)

light.AddTranslateOp().Set(
    Gf.Vec3d(
        2.0,
        -3.0,
        6.0
    )
)


# --------------------------------------------------
# Re-apply render settings
# --------------------------------------------------

simulation_app.reset_render_settings()


for _ in range(30):

    simulation_app.update()


# --------------------------------------------------
# Active settings
# --------------------------------------------------

settings = carb.settings.get_settings()


print("\n========================================")
print("ACTIVE RENDER SETTINGS")
print("========================================")


for path in [
    "/rtx/rendermode",
    "/rtx/pathtracing/spp",
    "/rtx/pathtracing/totalSpp",
    "/rtx/pathtracing/maxBounces",
    "/rtx/pathtracing/optixDenoiser/enabled",
    "/renderer/enabled",
    "/renderer/multiGpu/enabled",
]:

    print(
        f"{path}: "
        f"{settings.get(path)}"
    )


# --------------------------------------------------
# Render product
# --------------------------------------------------

render_product = rep.create.render_product(
    "/World/Camera",
    (
        512,
        512
    ),
    name="KitCaptureTest"
)


render_product_path = (
    "/Render/RenderProduct_KitCaptureTest"
)


print("\n========================================")
print("RENDER PRODUCT")
print("========================================")

print(
    render_product_path
)


# --------------------------------------------------
# RGB and depth control
# --------------------------------------------------

rgb_annotator = (
    rep.AnnotatorRegistry.get_annotator(
        "rgb"
    )
)

rgb_annotator.attach(
    [
        render_product
    ]
)


depth_annotator = (
    rep.AnnotatorRegistry.get_annotator(
        "distance_to_camera"
    )
)

depth_annotator.attach(
    [
        render_product
    ]
)


for _ in range(30):

    simulation_app.update()


print("\n========================================")
print("REPLICATOR CONTROL")
print("========================================")


rep.orchestrator.step(
    rt_subframes=32
)


for _ in range(20):

    simulation_app.update()


rgb_array = np.asarray(
    rgb_annotator.get_data()
)


print(
    "RGB shape:",
    rgb_array.shape
)

print(
    "RGB min:",
    int(
        rgb_array.min()
    )
)

print(
    "RGB max:",
    int(
        rgb_array.max()
    )
)

print(
    "RGB mean:",
    float(
        rgb_array.mean()
    )
)

print(
    "RGB nonzero:",
    int(
        np.count_nonzero(
            rgb_array
        )
    )
)


depth_array = np.asarray(
    depth_annotator.get_data()
)

finite = np.isfinite(
    depth_array
)


print(
    "Depth finite %:",
    float(
        finite.mean()
        *
        100.0
    )
)


# --------------------------------------------------
# Kit CaptureExtension
# --------------------------------------------------

print("\n========================================")
print("KIT CAPTURE")
print("========================================")


capture = CaptureExtension.get_instance()

options = CaptureOptions()


options.camera = (
    "/World/Camera"
)

options.output_folder = str(
    OUTPUT_DIR
)

options.file_name = (
    "kit_pathtraced"
)

options.file_type = ".png"

options.render_preset = (
    CaptureRenderPreset.PATH_TRACE
)

options.render_product = (
    render_product_path
)

options.overwrite_existing_frames = (
    True
)


# --------------------------------------------------
# Path Trace samples if supported
# --------------------------------------------------

try:

    options.path_trace_spp = 128

    print(
        "Capture path_trace_spp: 128"
    )

except Exception as error:

    print(
        "path_trace_spp unavailable:",
        error
    )


capture.options = options


started = capture.start()


print(
    "capture.start():",
    started
)


if not started:

    raise RuntimeError(
        "CaptureExtension failed to start."
    )


# --------------------------------------------------
# Bounded capture wait
# --------------------------------------------------

MAX_UPDATES = 600


for update_number in range(
    MAX_UPDATES
):

    simulation_app.update()

    if capture.done:

        print(
            "Capture completed after "
            f"{update_number + 1} updates"
        )

        break

else:

    print(
        "Capture did not complete within "
        f"{MAX_UPDATES} updates."
    )


# --------------------------------------------------
# Outputs
# --------------------------------------------------

print("\n========================================")
print("KIT CAPTURE RESULT")
print("========================================")

print(
    "Capture done:",
    capture.done
)


try:

    outputs = capture.get_outputs()

except Exception as error:

    outputs = []

    print(
        "get_outputs error:",
        error
    )


print(
    "Captured files:",
    outputs
)


print("\n========================================")
print("TEST COMPLETE")
print("========================================")

print(
    "Output directory:"
)

print(
    OUTPUT_DIR
)


# Intentionally no explicit simulation_app.close()
