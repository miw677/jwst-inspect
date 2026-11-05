from pathlib import Path
import json
import numpy as np


root = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory/"
    "output/experiments/experiment001_b89f2b2eb897/"
    "runs/run_20260811T195955Z_c44242/dataset"
)


# --------------------------------------------------
# RGB file verification
# --------------------------------------------------

rgb_path = root / "rgb_0000.png"

print("\n========================================")
print("RGB FILE")
print("========================================")

print("Path:", rgb_path)
print("Exists:", rgb_path.exists())

if rgb_path.exists():

    print(
        "Size bytes:",
        rgb_path.stat().st_size
    )


# --------------------------------------------------
# Bounding boxes
# --------------------------------------------------

bbox_path = root / "bbox_0000.json"

with open(bbox_path) as f:

    bbox = json.load(f)

boxes = bbox.get(
    "data",
    []
)

labels = (
    bbox.get(
        "info",
        {}
    ).get(
        "idToLabels",
        {}
    )
)

print("\n========================================")
print("BOUNDING BOXES")
print("========================================")

print(
    "Number of boxes:",
    len(boxes)
)

print(
    "Labels:",
    labels
)

for index, box in enumerate(boxes):

    print(
        f"Box {index}:",
        box
    )


# --------------------------------------------------
# Depth
# --------------------------------------------------

depth_path = root / "depth_0000.npy"

depth = np.load(
    depth_path
)

finite = np.isfinite(
    depth
)

print("\n========================================")
print("DEPTH")
print("========================================")

print(
    "Shape:",
    depth.shape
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
        * 100.0
    )
)

if finite.any():

    finite_depth = depth[
        finite
    ]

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

    print(
        "Median:",
        float(
            np.median(
                finite_depth
            )
        )
    )


# --------------------------------------------------
# Segmentation
# --------------------------------------------------

seg_path = (
    root
    /
    "segmentation_classes_0000.json"
)

with open(seg_path) as f:

    seg = json.load(f)

print("\n========================================")
print("SEGMENTATION CLASSES")
print("========================================")

for semantic_id, info in (
    seg.get(
        "classes",
        {}
    ).items()
):

    print(
        semantic_id,
        "->",
        info
    )


# --------------------------------------------------
# Frame metadata
# --------------------------------------------------

metadata_path = (
    root
    /
    "frame_0000.json"
)

with open(metadata_path) as f:

    metadata = json.load(f)

print("\n========================================")
print("EXPERIMENT / RENDERER")
print("========================================")

print(
    json.dumps(
        metadata.get(
            "experiment",
            {}
        ),
        indent=4
    )
)
