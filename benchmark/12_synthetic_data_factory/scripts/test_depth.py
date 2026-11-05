from isaacsim import SimulationApp

simulation_app = SimulationApp(
    {
        "headless": True
    }
)

from pathlib import Path
import json
import numpy as np
from PIL import Image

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
    / "depth_test"
)

CAMERA_PATH = "/World/Camera"

WIDTH = 1024
HEIGHT = 1024


print("\n========================================")
print("Depth Test")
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
# Open semantic USD in active Omniverse context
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
# Create depth annotator
# ============================================================

print("\nInitializing depth annotator...")

depth_annotator = rep.AnnotatorRegistry.get_annotator(
    "distance_to_camera"
)

depth_annotator.attach(
    [render_product]
)

print("✓ Depth annotator attached")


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
# Retrieve depth
# ============================================================

print("\nRetrieving depth data...")

depth_data = depth_annotator.get_data()

if depth_data is None:
    raise RuntimeError(
        "Depth annotator returned no data."
    )

print("✓ Depth data received")


# ============================================================
# Inspect depth structure
# ============================================================

print("\n========================================")
print("Depth Annotation")
print("========================================")

print(
    f"Depth type : {type(depth_data)}"
)

print(
    f"Depth shape: {depth_data.shape}"
)

print(
    f"Depth dtype: {depth_data.dtype}"
)


# ============================================================
# Numerical validation
# ============================================================

depth = np.asarray(
    depth_data
)

finite_depth = depth[
    np.isfinite(depth)
]

if finite_depth.size == 0:
    raise RuntimeError(
        "No finite depth values detected."
    )

print("\nDepth statistics:")

print(
    f"  Minimum : {finite_depth.min():.4f}"
)

print(
    f"  Maximum : {finite_depth.max():.4f}"
)

print(
    f"  Mean    : {finite_depth.mean():.4f}"
)

print(
    f"  Median  : {np.median(finite_depth):.4f}"
)


# ============================================================
# Validate depth values
# ============================================================

if np.all(
    finite_depth <= 0
):
    raise RuntimeError(
        "Depth values are not positive."
    )

print(
    "✓ Positive depth values detected"
)


# ============================================================
# Save RGB
# ============================================================

print("\nSaving RGB image...")

rgb_image = Image.fromarray(
    rgb_data
)

rgb_path = (
    OUTPUT_DIR
    / "rgb_depth_test.png"
)

rgb_image.save(
    str(rgb_path)
)

print(
    f"✓ RGB saved:\n  {rgb_path}"
)


# ============================================================
# Create normalized depth visualization
# ============================================================

print("\nCreating depth visualization...")

depth_min = finite_depth.min()
depth_max = finite_depth.max()

normalized = (
    (depth - depth_min)
    /
    (depth_max - depth_min)
)

normalized = np.clip(
    normalized,
    0.0,
    1.0
)

depth_image = (
    normalized * 255
).astype(
    np.uint8
)

depth_path = (
    OUTPUT_DIR
    / "depth_visualization.png"
)

Image.fromarray(
    depth_image
).save(
    str(depth_path)
)

print(
    f"✓ Depth visualization saved:\n  {depth_path}"
)


# ============================================================
# Save raw depth data
# ============================================================

print("\nSaving raw depth data...")

depth_npy_path = (
    OUTPUT_DIR
    / "depth.npy"
)

np.save(
    str(depth_npy_path),
    depth
)

print(
    f"✓ Raw depth saved:\n  {depth_npy_path}"
)


# ============================================================
# Save depth statistics
# ============================================================

stats = {
    "shape": list(depth.shape),
    "dtype": str(depth.dtype),
    "minimum": float(finite_depth.min()),
    "maximum": float(finite_depth.max()),
    "mean": float(finite_depth.mean()),
    "median": float(np.median(finite_depth))
}

stats_path = (
    OUTPUT_DIR
    / "depth_statistics.json"
)

with open(
    stats_path,
    "w"
) as f:

    json.dump(
        stats,
        f,
        indent=4
    )

print(
    f"✓ Statistics saved:\n  {stats_path}"
)


# ============================================================
# Final summary
# ============================================================

print("\n========================================")
print("DEPTH TEST PASSED")
print("========================================")

print(
    f"RGB output       : {rgb_path}"
)

print(
    f"Depth image      : {depth_path}"
)

print(
    f"Raw depth        : {depth_npy_path}"
)

print(
    f"Statistics       : {stats_path}"
)

print(
    "\nNext step: inspect the depth visualization "
    "and numerical values in JupyterHub."
)


# ============================================================
# Shutdown
# ============================================================

# simulation_app.close()
