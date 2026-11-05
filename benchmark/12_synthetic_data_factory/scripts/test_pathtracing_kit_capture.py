from pathlib import Path

import numpy as np


# --------------------------------------------------
# Output directory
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
        "samples_per_pixel_per_frame": 16,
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
# Enable capture extension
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
# Import capture API only after extension is enabled
# --------------------------------------------------

from omni.kit.capture.viewport import (
    CaptureExtension,
    CaptureOptions,
    CaptureRenderPreset,
)


# --------------------------------------------------
# Create clean stage
# --------------------------------------------------

omni.usd.get_context().new_stage()

stage = omni.usd.get_context().get_stage()


# --------------------------------------------------
# World
# --------------------------------------------------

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

print(
    "\nRe-applying render settings..."
)

simulation_app.reset_render_settings()


for _ in range(20):

    simulation_app.update()


# --------------------------------------------------
# Print active settings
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
# Verify stage
# --------------------------------------------------

print("\n========================================")
print("STAGE")
print("========================================")

print(
    "Stage valid:",
    stage is not None
)

print(
    "Camera valid:",
    stage.GetPrimAtPath(
        "/World/Camera"
    ).IsValid()
)

print(
    "Cube valid:",
    stage.GetPrimAtPath(
        "/World/Cube"
    ).IsValid()
)

print(
    "Ground valid:",
    stage.GetPrimAtPath(
        "/World/Ground"
    ).IsValid()
)

print(
    "Light valid:",
    stage.GetPrimAtPath(
        "/World/TestLight"
    ).IsValid()
)


# --------------------------------------------------
# Create Replicator render product
# --------------------------------------------------

print("\n========================================")
print("CREATE RENDER PRODUCT")
print("========================================")


render_product = rep.create.render_product(
    "/World/Camera",
    (
        512,
        512
    ),
    name="KitCaptureTest"
)


# Give Replicator/Kit time to create the USD prim
for _ in range(20):

    simulation_app.update()


# --------------------------------------------------
# Discover actual RenderProduct prim
# --------------------------------------------------

print("\n========================================")
print("DISCOVER RENDER PRODUCTS")
print("========================================")


actual_render_products = []


for prim in stage.Traverse():

    type_name = prim.GetTypeName()

    if type_name == "RenderProduct":

        path = str(
            prim.GetPath()
        )

        actual_render_products.append(
            path
        )

        print(
            "FOUND:",
            path
        )


if not actual_render_products:

    print(
        "No RenderProduct found using TypeName."
    )

    print(
        "Searching /Render subtree..."
    )

    for prim in stage.Traverse():

        path = str(
            prim.GetPath()
        )

        if path.startswith(
            "/Render"
        ):

            print(
                path,
                "type=",
                prim.GetTypeName()
            )


    raise RuntimeError(
        "No valid RenderProduct prim found."
    )


render_product_path = (
    actual_render_products[-1]
)


print(
    "\nUsing render product:"
)

print(
    render_product_path
)


render_product_prim = stage.GetPrimAtPath(
    render_product_path
)


print(
    "Render product valid:",
    render_product_prim.IsValid()
)

print(
    "Render product type:",
    render_product_prim.GetTypeName()
)


# --------------------------------------------------
# RGB annotator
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


# --------------------------------------------------
# Depth annotator
# --------------------------------------------------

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


print(
    "RGB annotator attached"
)

print(
    "Depth annotator attached"
)


for _ in range(20):

    simulation_app.update()


# --------------------------------------------------
# Replicator control render
# --------------------------------------------------

print("\n========================================")
print("REPLICATOR CONTROL")
print("========================================")


rep.orchestrator.step(
    rt_subframes=4
)


for _ in range(10):

    simulation_app.update()


# --------------------------------------------------
# RGB result
# --------------------------------------------------

rgb_array = np.asarray(
    rgb_annotator.get_data()
)


print("\nRGB RESULT")

print(
    "Shape:",
    rgb_array.shape
)

print(
    "dtype:",
    rgb_array.dtype
)

print(
    "Size:",
    rgb_array.size
)


if rgb_array.size > 0:

    print(
        "Min:",
        int(
            rgb_array.min()
        )
    )

    print(
        "Max:",
        int(
            rgb_array.max()
        )
    )

    print(
        "Mean:",
        float(
            rgb_array.mean()
        )
    )

    print(
        "Nonzero:",
        int(
            np.count_nonzero(
                rgb_array
            )
        )
    )

    print(
        "Nonzero %:",
        float(
            np.count_nonzero(
                rgb_array
            )
            /
            rgb_array.size
            *
            100.0
        )
    )


# --------------------------------------------------
# Depth result
# --------------------------------------------------

depth_array = np.asarray(
    depth_annotator.get_data()
)

finite = np.isfinite(
    depth_array
)


print("\nDEPTH RESULT")

print(
    "Shape:",
    depth_array.shape
)

print(
    "dtype:",
    depth_array.dtype
)

print(
    "Finite pixels:",
    int(
        finite.sum()
    )
)

print(
    "Finite %:",
    float(
        finite.mean()
        *
        100.0
    )
)


if finite.any():

    finite_depth = (
        depth_array[
            finite
        ]
    )

    print(
        "Min:",
        float(
            finite_depth.min()
        )
    )

    print(
        "Max:",
        float(
            finite_depth.max()
        )
    )

    print(
        "Mean:",
        float(
            finite_depth.mean()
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


options.file_type = (
    ".png"
)


options.render_preset = (
    CaptureRenderPreset.PATH_TRACE
)


# This time use the actual discovered path.
options.render_product = (
    render_product_path
)


options.overwrite_existing_frames = (
    True
)


# --------------------------------------------------
# Path tracing samples
# --------------------------------------------------

try:

    options.path_trace_spp = 16

    print(
        "Capture path_trace_spp: 16"
    )

except Exception as error:

    print(
        "path_trace_spp unavailable:"
    )

    print(
        error
    )


capture.options = options


# --------------------------------------------------
# Start Kit capture
# --------------------------------------------------

print(
    "Starting Kit capture..."
)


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

MAX_UPDATES = 300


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
        "\nWARNING:"
    )

    print(
        "Capture did not complete within "
        f"{MAX_UPDATES} updates."
    )


# --------------------------------------------------
# Capture results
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
        "get_outputs error:"
    )

    print(
        error
    )


print(
    "Captured files:",
    outputs
)


# --------------------------------------------------
# List files actually created
# --------------------------------------------------

print("\n========================================")
print("FILES CREATED")
print("========================================")


files_found = list(
    OUTPUT_DIR.glob(
        "*"
    )
)


if not files_found:

    print(
        "No files found."
    )

else:

    for file_path in files_found:

        print(
            file_path
        )


# --------------------------------------------------
# Final updates
# --------------------------------------------------

for _ in range(5):

    simulation_app.update()


print("\n========================================")
print("TEST COMPLETE")
print("========================================")

print(
    "Output directory:"
)

print(
    OUTPUT_DIR
)


# --------------------------------------------------
# Intentionally no explicit SimulationApp.close()
# --------------------------------------------------
