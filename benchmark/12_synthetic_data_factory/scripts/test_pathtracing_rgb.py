from pathlib import Path

import numpy as np


# --------------------------------------------------
# Output directory
# --------------------------------------------------

OUTPUT_DIR = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory/"
    "output/pathtracing_rgb_test"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# Start Isaac Sim in PathTracing mode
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
# Isaac / Omniverse imports
# --------------------------------------------------

import carb
import omni.replicator.core as rep
import omni.usd

from pxr import Gf, Sdf, UsdGeom, UsdLux


print("\n========================================")
print("Standalone PathTracing RGB Diagnostic")
print("========================================")


# --------------------------------------------------
# Create a completely new USD stage
# --------------------------------------------------

omni.usd.get_context().new_stage()

stage = omni.usd.get_context().get_stage()


# --------------------------------------------------
# Create /World
# --------------------------------------------------

world = UsdGeom.Xform.Define(
    stage,
    Sdf.Path("/World")
)

stage.SetDefaultPrim(
    world.GetPrim()
)


# --------------------------------------------------
# Create test cube
# --------------------------------------------------

cube = UsdGeom.Cube.Define(
    stage,
    Sdf.Path("/World/Cube")
)

cube.CreateSizeAttr(
    2.0
)

cube.AddTranslateOp().Set(
    Gf.Vec3d(
        0.0,
        0.0,
        0.0
    )
)


# --------------------------------------------------
# Create ground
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
# Create camera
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
# Create strong test light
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
# Re-apply SimulationApp renderer settings
# --------------------------------------------------

print(
    "\nRe-applying render settings..."
)

simulation_app.reset_render_settings()


for _ in range(30):

    simulation_app.update()


# --------------------------------------------------
# Print active renderer settings
# --------------------------------------------------

settings = carb.settings.get_settings()


print("\n========================================")
print("ACTIVE RENDER SETTINGS")
print("========================================")


settings_to_check = [

    "/rtx/rendermode",

    "/rtx/pathtracing/spp",

    "/rtx/pathtracing/totalSpp",

    "/rtx/pathtracing/maxBounces",

    "/rtx/pathtracing/optixDenoiser/enabled",

    "/renderer/enabled",

    "/renderer/multiGpu/enabled",

    "/app/renderer/resolution/width",

    "/app/renderer/resolution/height",
]


for setting_path in settings_to_check:

    try:

        value = settings.get(
            setting_path
        )

        print(
            f"{setting_path}: {value}"
        )

    except Exception as error:

        print(
            f"{setting_path}: "
            f"<ERROR: {error}>"
        )


# --------------------------------------------------
# Stage verification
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
# Create render product
# --------------------------------------------------

print("\n========================================")
print("REPLICATOR")
print("========================================")


render_product = rep.create.render_product(
    "/World/Camera",
    (
        512,
        512
    )
)


print(
    "Render product created"
)


# --------------------------------------------------
# Attach RGB annotator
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


print(
    "RGB annotator attached"
)


# --------------------------------------------------
# Attach depth annotator as control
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
    "Depth annotator attached"
)


# --------------------------------------------------
# BasicWriter RGB output
# --------------------------------------------------

writer = rep.WriterRegistry.get(
    "BasicWriter"
)

writer.initialize(
    output_dir=str(
        OUTPUT_DIR
    ),
    rgb=True
)

writer.attach(
    [
        render_product
    ]
)


print(
    "BasicWriter attached"
)


# --------------------------------------------------
# Give renderer additional initialization time
# --------------------------------------------------

print(
    "\nInitializing renderer..."
)


for _ in range(30):

    simulation_app.update()


# --------------------------------------------------
# Render
# --------------------------------------------------

print("\n========================================")
print("RENDER")
print("========================================")

print(
    "Rendering standalone PathTracing frame..."
)


# --------------------------------------------------
# Replicator status before step
# --------------------------------------------------

print(
    "\nReplicator status BEFORE step:"
)

print(
    rep.orchestrator.get_status()
)


rep.orchestrator.step(
    rt_subframes=32
)


# --------------------------------------------------
# Replicator status after step
# --------------------------------------------------

print(
    "\nReplicator status AFTER step:"
)

print(
    rep.orchestrator.get_status()
)


# --------------------------------------------------
# Let render products settle
# --------------------------------------------------

for _ in range(20):

    simulation_app.update()


# --------------------------------------------------
# Inspect RGB annotator
# --------------------------------------------------

rgb_data = (
    rgb_annotator.get_data()
)

rgb_array = np.asarray(
    rgb_data
)


print("\n========================================")
print("RGB ANNOTATOR RESULT")
print("========================================")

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
        "Nonzero values:",
        int(
            np.count_nonzero(
                rgb_array
            )
        )
    )

    print(
        "Nonzero percent:",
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
# Inspect depth as control
# --------------------------------------------------

depth_data = (
    depth_annotator.get_data()
)

depth_array = np.asarray(
    depth_data
)

finite_mask = np.isfinite(
    depth_array
)


print("\n========================================")
print("DEPTH CONTROL RESULT")
print("========================================")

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
        finite_mask.sum()
    )
)

print(
    "Finite percent:",
    float(
        finite_mask.mean()
        *
        100.0
    )
)


if finite_mask.any():

    finite_depth = (
        depth_array[
            finite_mask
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
# Output information
# --------------------------------------------------

print("\n========================================")
print("OUTPUT")
print("========================================")

print(
    OUTPUT_DIR
)


rgb_file = (
    OUTPUT_DIR
    /
    "rgb_0000.png"
)

print(
    "Expected RGB file:",
    rgb_file
)


# --------------------------------------------------
# Final updates
# --------------------------------------------------

for _ in range(10):

    simulation_app.update()


print("\n========================================")
print("TEST COMPLETE")
print("========================================")


# --------------------------------------------------
# Intentionally no explicit SimulationApp.close()
# --------------------------------------------------
