from pathlib import Path

from factory.bbox_refinement import (
    refine_semantic_bboxes,
    save_refined_bboxes,
    generate_refined_bbox_preview,
)


DATASET = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory/"
    "output/experiments/experiment_jwst020_a101f7070091/"
    "runs/run_20260819T180845Z_c28699/dataset"
)

MIN_COMPONENT_PIXELS = 50


print("\n========================================")
print("BATCH REFINED BBOX GENERATION")
print("========================================")

print("Dataset:")
print(f"  {DATASET}")

print("Min component pixels:")
print(f"  {MIN_COMPONENT_PIXELS}")


# --------------------------------------------------
# Discover frames from semantic segmentation outputs
# --------------------------------------------------

segmentation_files = sorted(
    DATASET.glob(
        "semantic_segmentation_*.png"
    )
)

if not segmentation_files:

    raise RuntimeError(
        "No semantic segmentation files found."
    )


print(
    f"\nFrames discovered: "
    f"{len(segmentation_files)}"
)


successful_frames = 0
failed_frames = 0


# --------------------------------------------------
# Process each frame
# --------------------------------------------------

for segmentation_path in segmentation_files:

    frame_id = (
        segmentation_path
        .stem
        .replace(
            "semantic_segmentation_",
            ""
        )
    )

    classes_path = (
        DATASET
        /
        f"segmentation_classes_{frame_id}.json"
    )

    rgb_path = (
        DATASET
        /
        f"rgb_rt_{frame_id}.png"
    )

    refined_json_path = (
        DATASET
        /
        f"refined_bbox_{frame_id}.json"
    )

    refined_preview_path = (
        DATASET
        /
        f"refined_bbox_preview_{frame_id}.png"
    )


    print(
        "\n----------------------------------------"
    )

    print(
        f"FRAME {frame_id}"
    )

    print(
        "----------------------------------------"
    )


    # --------------------------------------------------
    # Validate required inputs
    # --------------------------------------------------

    missing_inputs = []

    if not segmentation_path.exists():

        missing_inputs.append(
            segmentation_path
        )

    if not classes_path.exists():

        missing_inputs.append(
            classes_path
        )

    if not rgb_path.exists():

        missing_inputs.append(
            rgb_path
        )


    if missing_inputs:

        print(
            "FAILED: missing required inputs"
        )

        for missing_path in missing_inputs:

            print(
                f"  {missing_path}"
            )

        failed_frames += 1

        continue


    try:

        # --------------------------------------------------
        # Generate refined boxes
        # --------------------------------------------------

        result = refine_semantic_bboxes(
            segmentation_image=segmentation_path,
            segmentation_classes_json=classes_path,
            min_component_pixels=MIN_COMPONENT_PIXELS,
        )


        # --------------------------------------------------
        # Save refined bbox JSON
        # --------------------------------------------------

        save_refined_bboxes(
            result,
            refined_json_path,
        )


        # --------------------------------------------------
        # Save refined bbox preview
        # --------------------------------------------------

        generate_refined_bbox_preview(
            rgb_path,
            result,
            refined_preview_path,
        )


        # --------------------------------------------------
        # Frame summary
        # --------------------------------------------------

        print(
            f"Components discovered : "
            f"{result['components_discovered']}"
        )

        print(
            f"Components rejected   : "
            f"{result['components_rejected']}"
        )

        print(
            f"Refined boxes         : "
            f"{result['box_count']}"
        )

        print(
            f"Classes preserved     : "
            f"{len(result['classes_preserved'])}"
        )

        print(
            "Saved:"
        )

        print(
            f"  {refined_json_path.name}"
        )

        print(
            f"  {refined_preview_path.name}"
        )


        successful_frames += 1


    except Exception as error:

        print(
            f"FAILED: {error}"
        )

        failed_frames += 1


# --------------------------------------------------
# Final summary
# --------------------------------------------------

print("\n========================================")
print("BATCH REFINEMENT COMPLETE")
print("========================================")

print(
    f"Frames discovered : "
    f"{len(segmentation_files)}"
)

print(
    f"Frames successful : "
    f"{successful_frames}"
)

print(
    f"Frames failed     : "
    f"{failed_frames}"
)


if failed_frames > 0:

    raise RuntimeError(
        f"{failed_frames} frame(s) failed "
        "bbox refinement."
    )
