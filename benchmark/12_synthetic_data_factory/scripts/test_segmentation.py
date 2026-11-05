from isaacsim import SimulationApp

simulation_app = SimulationApp(
    {
        "headless": True
    }
)

from pathlib import Path
from PIL import Image
import json

import omni.usd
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
    / "segmentation_test"
)

CAMERA_PATH = "/World/Camera"

WIDTH = 1024
HEIGHT = 1024


print("\n========================================")
print("Semantic Segmentation Test")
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
# Open semantic USD in active Omniverse USD context
# ============================================================

print("\nOpening semantic USD...")

omni.usd.get_context().open_stage(
    str(USD_PATH)
)

for _ in range(30):
    simulation_app.update()

stage = omni.usd.get_context().get_stage()

if stage is None:
    raise RuntimeError(
        f"Failed to open USD:\n{USD_PATH}"
    )

print("✓ USD opened successfully")


# ============================================================
# Validate camera
# ============================================================

camera_prim = stage.GetPrimAtPath(
    CAMERA_PATH
)

if not camera_prim.IsValid():
    raise RuntimeError(
        f"Camera not found:\n{CAMERA_PATH}"
    )

print(
    f"✓ Camera found: {CAMERA_PATH}"
)


# ============================================================
# Initialize simulation
# ============================================================

print("\nInitializing simulation...")

for _ in range(30):
    simulation_app.update()

print("✓ Simulation initialized")


# ============================================================
# Create render product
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
# Semantic segmentation annotator
# ============================================================

print(
    "\nInitializing semantic segmentation annotator..."
)

seg_annotator = rep.AnnotatorRegistry.get_annotator(
    "semantic_segmentation",
    init_params={
        "colorize": True
    }
)

seg_annotator.attach(
    [render_product]
)

print(
    "✓ Semantic segmentation annotator attached"
)


# ============================================================
# RGB annotator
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
# Render
# ============================================================

print("\nRendering test frame...")

rep.orchestrator.step(
    rt_subframes=4
)

print("✓ Frame rendered")


# ============================================================
# Retrieve RGB
# ============================================================

print("\nRetrieving RGB data...")

rgb_data = rgb_annotator.get_data()

if rgb_data is None:
    raise RuntimeError(
        "RGB annotator returned no data."
    )

print("✓ RGB data received")


# ============================================================
# Retrieve segmentation
# ============================================================

print(
    "\nRetrieving semantic segmentation data..."
)

seg_data = seg_annotator.get_data()

if seg_data is None:
    raise RuntimeError(
        "Semantic segmentation annotator "
        "returned no data."
    )

print(
    "✓ Semantic segmentation data received"
)


# ============================================================
# Inspect annotation structure
# ============================================================

print("\n========================================")
print("Semantic Segmentation Annotation")
print("========================================")

print(
    f"Annotation type: {type(seg_data)}"
)

if not isinstance(seg_data, dict):
    raise RuntimeError(
        "Unexpected semantic segmentation "
        "annotation format."
    )

print("\nAvailable fields:")

for key, value in seg_data.items():

    print(
        f"  {key}: type={type(value)}"
    )

    if hasattr(value, "shape"):
        print(
            f"       shape={value.shape}"
        )

    if hasattr(value, "dtype"):
        print(
            f"       dtype={value.dtype}"
        )


# ============================================================
# Save RGB image
# ============================================================

print("\nSaving RGB image...")

rgb_image = Image.fromarray(
    rgb_data
)

rgb_path = (
    OUTPUT_DIR
    / "rgb_segmentation_test.png"
)

rgb_image.save(
    str(rgb_path)
)

print(
    f"✓ RGB saved:\n  {rgb_path}"
)


# ============================================================
# Save colorized semantic segmentation
# ============================================================

if "data" not in seg_data:

    raise RuntimeError(
        "Semantic segmentation annotation "
        "does not contain 'data'."
    )

segmentation = seg_data["data"]

print(
    f"\nSegmentation array shape: "
    f"{segmentation.shape}"
)

print(
    f"Segmentation array dtype: "
    f"{segmentation.dtype}"
)

segmentation_image = Image.fromarray(
    segmentation
)

segmentation_path = (
    OUTPUT_DIR
    / "semantic_segmentation.png"
)

segmentation_image.save(
    str(segmentation_path)
)

print(
    f"✓ Segmentation image saved:\n"
    f"  {segmentation_path}"
)


# ============================================================
# Build SMALL semantic class mapping
# ============================================================

print("\n========================================")
print("Semantic Class Mapping")
print("========================================")

info = seg_data.get(
    "info",
    {}
)

id_to_labels = info.get(
    "idToLabels",
    {}
)

id_to_colors = info.get(
    "idToColors",
    {}
)


class_mapping = {}

for semantic_id, label_info in id_to_labels.items():

    if isinstance(label_info, dict):

        class_name = label_info.get(
            "class",
            "UNKNOWN"
        )

    else:

        class_name = str(
            label_info
        )

    entry = {
        "class": class_name
    }

    # Replicator versions may expose
    # a color mapping in the annotation info.
    if id_to_colors:

        color = id_to_colors.get(
            str(semantic_id)
        )

        if color is not None:

            if hasattr(
                color,
                "tolist"
            ):
                color = color.tolist()

            entry["color"] = color

    class_mapping[str(semantic_id)] = entry


print("\nDetected semantic classes:")

for semantic_id, entry in class_mapping.items():

    print(
        f"  ID {semantic_id}: "
        f"{entry}"
    )


# ============================================================
# Save SMALL class mapping JSON
# ============================================================

mapping_path = (
    OUTPUT_DIR
    / "segmentation_classes.json"
)

mapping_output = {
    "resolution": {
        "width": WIDTH,
        "height": HEIGHT
    },
    "colorized": True,
    "classes": class_mapping
}

with open(
    mapping_path,
    "w"
) as f:

    json.dump(
        mapping_output,
        f,
        indent=4
    )


print(
    f"\n✓ Class mapping saved:\n"
    f"  {mapping_path}"
)


# ============================================================
# Validate expected classes
# ============================================================

expected_classes = {
    "BACKGROUND",
    "UNLABELLED",
    "ground",
    "cube",
    "sphere"
}

detected_classes = {
    entry["class"]
    for entry in class_mapping.values()
}

missing_classes = (
    expected_classes
    - detected_classes
)

if missing_classes:

    raise RuntimeError(
        "Semantic segmentation validation failed.\n"
        f"Missing classes: {sorted(missing_classes)}"
    )


print(
    "\n✓ All expected semantic classes detected:"
)

for class_name in sorted(
    detected_classes
):

    print(
        f"  ✓ {class_name}"
    )


# ============================================================
# Summary
# ============================================================

print("\n========================================")
print("SEMANTIC SEGMENTATION TEST PASSED")
print("========================================")

print(
    f"RGB output          : {rgb_path}"
)

print(
    f"Segmentation output : {segmentation_path}"
)

print(
    f"Class mapping       : {mapping_path}"
)

print(
    "\nThe large per-pixel segmentation "
    "JSON was intentionally NOT created."
)

print(
    "\nNext step: inspect segmentation_classes.json "
    "and verify the file is small."
)


# ============================================================
# Shutdown
# ============================================================

simulation_app.close()

