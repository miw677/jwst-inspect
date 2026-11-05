from pathlib import Path
import json
import numpy as np
from PIL import Image
from collections import Counter

RUN = Path(
    "/home/agamboa/omniverse-learning/"
    "12_synthetic_data_factory/output/experiments/"
    "experiment_jwst020_f5ba616f1722/runs/"
    "run_20260817T234640Z_04675b"
)

DATASET = RUN / "dataset"

seg_json = DATASET / "segmentation_classes_0000.json"
seg_png = DATASET / "semantic_segmentation_0000.png"
bbox_json = DATASET / "bbox_0000.json"

print("\n========================================")
print("SEMANTIC CLASS ANALYSIS")
print("========================================")

print(f"Dataset: {DATASET}")
print(f"Segmentation JSON exists: {seg_json.exists()}")
print(f"Segmentation PNG exists : {seg_png.exists()}")
print(f"BBox JSON exists        : {bbox_json.exists()}")

with open(seg_json, "r") as f:
    seg_meta = json.load(f)

classes = seg_meta.get("classes", {})

print("\nClasses present:")

for color, info in classes.items():
    label = info.get("class", "UNKNOWN")
    print(f"{color:24s} -> {label}")

# --------------------------------------------------
# Pixel distribution
# --------------------------------------------------

img = np.array(
    Image.open(seg_png).convert("RGBA")
)

pixels = img.reshape(-1, 4)

pixel_counts = Counter(
    map(tuple, pixels.tolist())
)

total_pixels = len(pixels)

print("\n========================================")
print("PIXEL DISTRIBUTION")
print("========================================")

rows = []

for color_string, info in classes.items():

    color_tuple = tuple(
        int(x.strip())
        for x in color_string.strip("()").split(",")
    )

    count = pixel_counts.get(
        color_tuple,
        0
    )

    percentage = (
        100.0 * count / total_pixels
    )

    label = info.get(
        "class",
        "UNKNOWN"
    )

    rows.append(
        (
            label,
            count,
            percentage,
            color_tuple
        )
    )

for label, count, percentage, color in sorted(
    rows,
    key=lambda x: x[1],
    reverse=True
):

    print(
        f"{label:24s} "
        f"{count:10d} pixels "
        f"{percentage:7.3f}% "
        f"{color}"
    )

# --------------------------------------------------
# Telescope-only percentage
# Exclude background / unlabelled pixels
# --------------------------------------------------

foreground_rows = [
    row
    for row in rows
    if row[0] not in {
        "BACKGROUND",
        "UNLABELLED"
    }
]

foreground_pixels = sum(
    row[1]
    for row in foreground_rows
)

print("\n========================================")
print("VISIBLE SUBSYSTEM DISTRIBUTION")
print("========================================")

for label, count, _, color in sorted(
    foreground_rows,
    key=lambda x: x[1],
    reverse=True
):

    if foreground_pixels > 0:
        foreground_pct = (
            100.0 * count / foreground_pixels
        )
    else:
        foreground_pct = 0.0

    print(
        f"{label:24s} "
        f"{count:10d} pixels "
        f"{foreground_pct:7.3f}% of labeled object pixels"
    )

print(
    f"\nTotal labeled object pixels: "
    f"{foreground_pixels}"
)

# --------------------------------------------------
# Bounding box metadata
# --------------------------------------------------

print("\n========================================")
print("BOUNDING BOX ANALYSIS")
print("========================================")

if bbox_json.exists():

    with open(bbox_json, "r") as f:
        bbox_data = json.load(f)

    print(
        json.dumps(
            bbox_data,
            indent=2
        )
    )

else:

    print("bbox_0000.json not found")

    print("\nAvailable bbox-related files:")

    for path in sorted(
        DATASET.glob("*bbox*")
    ):
        print(f"  {path.name}")
