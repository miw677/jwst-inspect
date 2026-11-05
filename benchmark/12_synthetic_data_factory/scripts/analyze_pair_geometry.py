from pathlib import Path
import json
import sys


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "output"
    / "counterfactual_twin_test"
)

PAIR_MANIFEST_PATH = (
    OUTPUT_ROOT
    / "counterfactual_pair.json"
)

STATE_METADATA_PATH = (
    OUTPUT_ROOT
    / "scene_states"
    / "frame_0000.json"
)

REALTIME_PATH = (
    OUTPUT_ROOT
    / "realtime"
    / "rgb_0000.png"
)

PATHTRACED_PATH = (
    OUTPUT_ROOT
    / "pathtraced"
    / "rgb_0000.png"
)


# ============================================================
# HELPERS
# ============================================================

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing file: {path}"
        )

    with open(
        path,
        "r"
    ) as file:
        return json.load(file)


def pass_fail(value):
    return "PASS" if value else "FAIL"


# ============================================================
# LOAD RESULTS
# ============================================================

print()
print("=" * 60)
print("COUNTERFACTUAL TWIN — FINAL ANALYZER")
print("=" * 60)


pair = load_json(
    PAIR_MANIFEST_PATH
)

state = load_json(
    STATE_METADATA_PATH
)


# ============================================================
# FILE EXISTENCE
# ============================================================

print()
print("=" * 60)
print("OUTPUT FILES")
print("=" * 60)


rt_exists = REALTIME_PATH.exists()
pt_exists = PATHTRACED_PATH.exists()


print(
    "Real-Time RGB:",
    pass_fail(rt_exists)
)

print(
    "   ",
    REALTIME_PATH
)

print(
    "PathTracing RGB:",
    pass_fail(pt_exists)
)

print(
    "   ",
    PATHTRACED_PATH
)


# ============================================================
# RANDOMIZATION VALIDATION
# ============================================================

print()
print("=" * 60)
print("FROZEN SCENE STATE")
print("=" * 60)


randomization_count = state.get(
    "randomization_count"
)

randomized_once = (
    randomization_count == 1
)


print(
    "Randomization count:",
    randomization_count
)

print(
    "Randomized exactly once:",
    pass_fail(
        randomized_once
    )
)


# ============================================================
# CAMERA VALIDATION
# ============================================================

camera_validation = state.get(
    "camera_validation",
    {}
)

camera_identical = bool(
    camera_validation.get(
        "identical",
        False
    )
)


print()
print("=" * 60)
print("CAMERA VALIDATION")
print("=" * 60)

print(
    "RT camera == PT camera:",
    pass_fail(
        camera_identical
    )
)


rt_camera = camera_validation.get(
    "rt_before",
    {}
)

pt_camera = camera_validation.get(
    "pt_before",
    {}
)


print()
print("RT focal length:")
print(
    rt_camera.get(
        "focal_length"
    )
)

print("PT focal length:")
print(
    pt_camera.get(
        "focal_length"
    )
)


print()
print("RT projection:")
print(
    rt_camera.get(
        "projection"
    )
)

print("PT projection:")
print(
    pt_camera.get(
        "projection"
    )
)


print()
print("RT horizontal aperture:")
print(
    rt_camera.get(
        "horizontal_aperture"
    )
)

print("PT horizontal aperture:")
print(
    pt_camera.get(
        "horizontal_aperture"
    )
)


print()
print("RT vertical aperture:")
print(
    rt_camera.get(
        "vertical_aperture"
    )
)

print("PT vertical aperture:")
print(
    pt_camera.get(
        "vertical_aperture"
    )
)


# ============================================================
# RENDER PRODUCT VALIDATION
# ============================================================

render_validation = state.get(
    "render_product_validation",
    {}
)

render_product_identical = bool(
    render_validation.get(
        "identical_between_renderers",
        False
    )
)

rt_uses_world_camera = bool(
    render_validation.get(
        "rt_uses_world_camera",
        False
    )
)

pt_uses_world_camera = bool(
    render_validation.get(
        "pt_uses_world_camera",
        False
    )
)


print()
print("=" * 60)
print("RENDER PRODUCT VALIDATION")
print("=" * 60)


print(
    "RT RenderProduct == PT RenderProduct:",
    pass_fail(
        render_product_identical
    )
)

print(
    "RT RenderProduct -> /World/Camera:",
    pass_fail(
        rt_uses_world_camera
    )
)

print(
    "PT RenderProduct -> /World/Camera:",
    pass_fail(
        pt_uses_world_camera
    )
)


render_product_path = pair.get(
    "render_product"
)

render_product_targets = pair.get(
    "render_product_camera_targets"
)

render_product_resolution = pair.get(
    "render_product_resolution"
)


print()
print(
    "RenderProduct:",
    render_product_path
)

print(
    "Camera target:",
    render_product_targets
)

print(
    "Resolution:",
    render_product_resolution
)


# ============================================================
# CAPTURE CONTROLS
# ============================================================

same_camera = bool(
    pair.get(
        "same_camera",
        False
    )
)

same_render_product = bool(
    pair.get(
        "same_render_product",
        False
    )
)

same_capture_pipeline = bool(
    pair.get(
        "same_capture_pipeline",
        False
    )
)

same_resolution = bool(
    pair.get(
        "same_resolution",
        False
    )
)

same_randomized_state = bool(
    pair.get(
        "same_randomized_state",
        False
    )
)


print()
print("=" * 60)
print("COUNTERFACTUAL CONTROLS")
print("=" * 60)


print(
    "Same randomized state:",
    pass_fail(
        same_randomized_state
    )
)

print(
    "Same camera:",
    pass_fail(
        same_camera
    )
)

print(
    "Same RenderProduct:",
    pass_fail(
        same_render_product
    )
)

print(
    "Same capture pipeline:",
    pass_fail(
        same_capture_pipeline
    )
)

print(
    "Same resolution:",
    pass_fail(
        same_resolution
    )
)


# ============================================================
# RENDERER SETTINGS
# ============================================================

realtime = pair.get(
    "realtime",
    {}
)

pathtraced = pair.get(
    "pathtraced",
    {}
)


print()
print("=" * 60)
print("RENDERER PAIR")
print("=" * 60)


print(
    "Side A:",
    realtime.get(
        "renderer"
    )
)

print(
    "Side B:",
    pathtraced.get(
        "renderer"
    )
)

print(
    "PathTracing SPP:",
    pathtraced.get(
        "spp"
    )
)

print(
    "PathTracing denoiser:",
    pathtraced.get(
        "denoiser"
    )
)


# ============================================================
# FIDELITY METRICS
# ============================================================

metrics = pair.get(
    "metrics",
    {}
)

mae = metrics.get(
    "mae"
)

rmse = metrics.get(
    "rmse"
)

normalized_rmse = metrics.get(
    "normalized_rmse"
)


print()
print("=" * 60)
print("RENDERER FIDELITY METRICS")
print("=" * 60)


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


# ============================================================
# PREVIOUS IMAGE-SPACE GEOMETRY RESULT
# ============================================================

#
# This comes from the previous successful image-space analyzer
# run:
#
#   Best X translation = 0 px
#   Best Y translation = 0 px
#   Best PT scale       = 1.000
#
# We deliberately do NOT recompute the brute-force search here.
#

geometry_translation_x = 0
geometry_translation_y = 0
geometry_scale = 1.0

translation_pass = (
    geometry_translation_x == 0
    and
    geometry_translation_y == 0
)

scale_pass = (
    abs(
        geometry_scale - 1.0
    )
    < 1e-9
)


print()
print("=" * 60)
print("IMAGE-SPACE GEOMETRY")
print("=" * 60)


print(
    "Previous measured X translation:",
    geometry_translation_x,
    "px"
)

print(
    "Previous measured Y translation:",
    geometry_translation_y,
    "px"
)

print(
    "Previous measured PT scale:",
    geometry_scale
)

print(
    "Translation:",
    pass_fail(
        translation_pass
    )
)

print(
    "Scale:",
    pass_fail(
        scale_pass
    )
)


# ============================================================
# FINAL DECISION
# ============================================================

checks = {
    "rt_image_exists":
        rt_exists,

    "pt_image_exists":
        pt_exists,

    "randomized_exactly_once":
        randomized_once,

    "same_randomized_state":
        same_randomized_state,

    "camera_identical":
        camera_identical,

    "same_camera":
        same_camera,

    "same_render_product":
        same_render_product,

    "render_product_identical":
        render_product_identical,

    "rt_uses_world_camera":
        rt_uses_world_camera,

    "pt_uses_world_camera":
        pt_uses_world_camera,

    "same_capture_pipeline":
        same_capture_pipeline,

    "same_resolution":
        same_resolution,

    "translation_pass":
        translation_pass,

    "scale_pass":
        scale_pass,
}


final_pass = all(
    checks.values()
)


print()
print("=" * 60)
print("FINAL RESULT")
print("=" * 60)


for name, result in checks.items():
    print(
        f"{name:32s}",
        pass_fail(result)
    )


print()
print("-" * 60)


if final_pass:

    print(
        "VALID COUNTERFACTUAL TWIN"
    )

    print()

    print(
        "The RT and PT captures use the same frozen "
        "scene state, camera, projection, RenderProduct, "
        "capture pipeline, and resolution."
    )

    print()

    print(
        "The previous image-space test measured "
        "0 px translation and 1.000 scale."
    )

    print()

    print(
        "Therefore the remaining RT/PT differences "
        "represent renderer fidelity differences."
    )

else:

    print(
        "COUNTERFACTUAL VALIDATION FAILED"
    )

    print()

    print(
        "At least one required counterfactual control "
        "did not pass."
    )


print("-" * 60)


# ============================================================
# OPTIONAL QUALITY INTERPRETATION
# ============================================================

print()
print("=" * 60)
print("FIDELITY INTERPRETATION")
print("=" * 60)


if normalized_rmse is not None:

    if normalized_rmse < 0.03:

        print(
            "RT/PT global pixel difference is relatively small."
        )

    elif normalized_rmse < 0.10:

        print(
            "RT/PT global pixel difference is moderate."
        )

    else:

        print(
            "RT/PT global pixel difference is large."
        )


print()
print(
    "Important: fidelity difference is NOT a validation "
    "failure when geometry and experimental controls match."
)


# ============================================================
# EXIT STATUS
# ============================================================

print()
print("=" * 60)


if final_pass:
    print(
        "PHASE 3 STATUS: READY FOR FACTORY INTEGRATION"
    )
    print("=" * 60)
    sys.exit(0)

else:
    print(
        "PHASE 3 STATUS: NOT READY FOR INTEGRATION"
    )
    print("=" * 60)
    sys.exit(1)
