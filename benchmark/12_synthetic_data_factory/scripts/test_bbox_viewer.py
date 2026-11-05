from pathlib import Path
import json

from PIL import Image, ImageDraw, ImageFont


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory"
)

RGB_PATH = (
    PROJECT_ROOT
    / "output"
    / "bbox_test"
    / "rgb_bbox_test.png"
)

BBOX_PATH = (
    PROJECT_ROOT
    / "output"
    / "bbox_test"
    / "bbox_test.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "output"
    / "bbox_test"
    / "bbox_overlay.png"
)


# ============================================================
# Load RGB
# ============================================================

print("\n========================================")
print("Bounding Box Visual QA")
print("========================================")

print(f"RGB input : {RGB_PATH}")
print(f"BBox input: {BBOX_PATH}")
print(f"Output    : {OUTPUT_PATH}")

image = Image.open(
    RGB_PATH
).convert("RGB")

draw = ImageDraw.Draw(image)


# ============================================================
# Load bounding-box JSON
# ============================================================

with open(
    BBOX_PATH,
    "r"
) as f:

    bbox_json = json.load(f)


data = bbox_json["data"]

id_to_labels = (
    bbox_json["info"]["idToLabels"]
)

prim_paths = (
    bbox_json["info"]["primPaths"]
)


# ============================================================
# Draw bounding boxes
# ============================================================

print("\nDrawing bounding boxes...")

for record in data:

    bbox_id = int(record[0])

    x_min = int(record[1])
    y_min = int(record[2])
    x_max = int(record[3])
    y_max = int(record[4])

    labels = id_to_labels[
        str(bbox_id)
    ]

    class_name = labels.get(
        "class",
        "unknown"
    )

    prim_path = prim_paths[
        bbox_id
    ]

    print(
        f"✓ ID={bbox_id} "
        f"class={class_name} "
        f"prim={prim_path} "
        f"bbox=({x_min}, {y_min}, "
        f"{x_max}, {y_max})"
    )

    # Draw rectangle
    draw.rectangle(
        [
            x_min,
            y_min,
            x_max,
            y_max
        ],
        outline="red",
        width=4
    )

    # Label text
    label = (
        f"{class_name} "
        f"[{bbox_id}]"
    )

    # Background for text
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            24
        )
    except Exception:
        font = None

    text_bbox = draw.textbbox(
        (x_min, y_min),
        label,
        font=font
    )

    draw.rectangle(
        text_bbox,
        fill="black"
    )

    draw.text(
        (x_min, y_min),
        label,
        fill="white",
        font=font
    )


# ============================================================
# Save result
# ============================================================

image.save(
    OUTPUT_PATH
)

print("\n========================================")
print("BBOX VISUAL QA COMPLETE")
print("========================================")

print(
    f"Annotated image:\n{OUTPUT_PATH}"
)
