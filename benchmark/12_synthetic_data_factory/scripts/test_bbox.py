from isaacsim import SimulationApp

simulation_app = SimulationApp(
    {
        "headless": True
    }
)

from pathlib import Path

from pxr import Usd

import omni.replicator.core as rep


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory"
)

USD_PATH = (
    PROJECT_ROOT
    / "output"
    / "semantic_test.usd"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "output"
    / "bbox_test"
)


# ============================================================
# Test configuration
# ============================================================

CAMERA_PATH = "/World/Camera"

WIDTH = 1024
HEIGHT = 1024


print("\n========================================")
print("Bounding Box Test")
print("========================================")

print(f"USD         : {USD_PATH}")
print(f"Camera      : {CAMERA_PATH}")
print(f"Resolution  : {WIDTH}x{HEIGHT}")
print(f"Output      : {OUTPUT_DIR}")


# ============================================================
# Prepare output directory
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)



# ============================================================
# Open semantic USD in the active Omniverse USD context
# ============================================================

print("\nOpening semantic USD...")

import omni.usd

omni.usd.get_context().open_stage(
    str(USD_PATH)
)

# Allow the stage to load into the active Omniverse context.
for _ in range(30):

    simulation_app.update()


stage = omni.usd.get_context().get_stage()

if stage is None:

    raise RuntimeError(
        f"Failed to open USD:\n{USD_PATH}"
    )

print("✓ USD opened successfully")


# ============================================================
# Validate camera in active Omniverse stage
# ============================================================

camera_prim = stage.GetPrimAtPath(
    CAMERA_PATH
)

if not camera_prim.IsValid():

    raise RuntimeError(
        f"Camera not found in active USD stage:\n{CAMERA_PATH}"
    )

print(
    f"✓ Camera found: {CAMERA_PATH}"
)



# ============================================================
# Allow Isaac Sim / USD to initialize
# ============================================================

print("\nInitializing simulation...")

for _ in range(30):

    simulation_app.update()

print("✓ Simulation initialized")


# ============================================================
# Create Replicator render product
# ============================================================

print("\nCreating render product...")

render_product = rep.create.render_product(
    CAMERA_PATH,
    (
        WIDTH,
        HEIGHT
    )
)

print("✓ Render product created")


# ============================================================
# Create bounding-box annotator
# ============================================================

print("\nInitializing BoundingBox2DTight annotator...")

bbox_annotator = rep.AnnotatorRegistry.get_annotator(
    "bounding_box_2d_tight"
)

bbox_annotator.attach(
    [render_product]
)

print("✓ BoundingBox2DTight annotator attached")


# ============================================================
# Create RGB annotator
# ============================================================

print("\nInitializing RGB annotator...")

rgb_annotator = rep.AnnotatorRegistry.get_annotator(
    "rgb"
)

rgb_annotator.attach(
    [render_product]
)

print("✓ RGB annotator attached")


# ============================================================
# Render one frame
# ============================================================

print("\nRendering test frame...")

rep.orchestrator.step(
    rt_subframes=4
)

print("✓ Frame rendered")


# ============================================================
# Retrieve RGB data
# ============================================================

print("\nRetrieving RGB data...")

rgb_data = rgb_annotator.get_data()

if rgb_data is None:

    raise RuntimeError(
        "RGB annotator returned no data."
    )

print("✓ RGB data received")


# ============================================================
# Retrieve bounding boxes
# ============================================================

print("\nRetrieving bounding-box data...")

bbox_data = bbox_annotator.get_data()

if bbox_data is None:

    raise RuntimeError(
        "Bounding-box annotator returned no data."
    )

print("✓ Bounding-box data received")


# ============================================================
# Print annotation structure
# ============================================================

print("\n========================================")
print("Bounding Box Annotation")
print("========================================")

print(
    f"Annotation type: {type(bbox_data)}"
)

if hasattr(
    bbox_data,
    "dtype"
):

    print(
        f"Data type      : {bbox_data.dtype}"
    )

if hasattr(
    bbox_data,
    "shape"
):

    print(
        f"Data shape     : {bbox_data.shape}"
    )


# ============================================================
# Print available fields
# ============================================================

if isinstance(
    bbox_data,
    dict
):

    print("\nAvailable fields:")

    for key in bbox_data:

        value = bbox_data[key]

        print(
            f"  {key}: "
            f"type={type(value)}"
        )

        if hasattr(
            value,
            "shape"
        ):

            print(
                f"       shape={value.shape}"
            )


# ============================================================
# Save RGB image
# ============================================================

print("\nSaving RGB image...")

from PIL import Image

rgb_image = Image.fromarray(
    rgb_data
)

rgb_path = (
    OUTPUT_DIR
    / "rgb_bbox_test.png"
)

rgb_image.save(
    str(rgb_path)
)

print(
    f"✓ RGB saved:\n  {rgb_path}"
)


# ============================================================
# Save bounding-box data
# ============================================================

import json


def convert_to_json_serializable(value):

    if hasattr(
        value,
        "tolist"
    ):

        return value.tolist()

    if isinstance(
        value,
        dict
    ):

        return {
            key:
            convert_to_json_serializable(
                item
            )
            for key, item in value.items()
        }

    if isinstance(
        value,
        (list, tuple)
    ):

        return [
            convert_to_json_serializable(
                item
            )
            for item in value
        ]

    return value


bbox_json = (
    OUTPUT_DIR
    / "bbox_test.json"
)

with open(
    bbox_json,
    "w"
) as f:

    json.dump(
        convert_to_json_serializable(
            bbox_data
        ),
        f,
        indent=4
    )

print(
    f"✓ Bounding boxes saved:\n  {bbox_json}"
)


# ============================================================
# Summary
# ============================================================

print("\n========================================")
print("BOUNDING BOX TEST PASSED")
print("========================================")

print(
    f"RGB output : {rgb_path}"
)

print(
    f"BBox output: {bbox_json}"
)

print(
    "\nNext step: inspect the RGB image and "
    "bounding-box JSON before integrating "
    "this into the production pipeline."
)


# ============================================================
# Shutdown
# ============================================================

#simulation_app.close()
#```
