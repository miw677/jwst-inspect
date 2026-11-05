from pathlib import Path

from factory.bbox_refinement import (
    refine_semantic_bboxes,
    save_refined_bboxes,
    generate_refined_bbox_preview,
)

DATASET = Path(
    "output/experiments/experiment_jwst020_a101f7070091/"
    "runs/run_20260818T002237Z_3a9ac6/dataset"
)

SEGMENTATION = DATASET / "semantic_segmentation_0000.png"
CLASSES = DATASET / "segmentation_classes_0000.json"
RGB = DATASET / "rgb_rt_0000.png"

print("Dataset      :", DATASET)
print("Segmentation :", SEGMENTATION)
print("Classes      :", CLASSES)
print("RGB          :", RGB)

result = refine_semantic_bboxes(
    segmentation_image=SEGMENTATION,
    segmentation_classes_json=CLASSES,
    min_component_pixels=50,
)

print("\n========================================")
print("REFINED BBOX TEST")
print("========================================")

print("Components discovered :", result["components_discovered"])
print("Components rejected   :", result["components_rejected"])
print("Refined boxes         :", result["box_count"])
print("Classes preserved     :", len(result["classes_preserved"]))

print("\nBoxes by class:")

for semantic_class, count in result["counts_by_class"].items():
    print(f"{semantic_class:24s} {count}")

save_refined_bboxes(
    result,
    DATASET / "refined_bbox_0000_module_test.json",
)

generate_refined_bbox_preview(
    RGB,
    result,
    DATASET / "refined_bbox_preview_0000_module_test.png",
)

print("\nSaved JSON   :", DATASET / "refined_bbox_0000_module_test.json")
print("Saved Preview:", DATASET / "refined_bbox_preview_0000_module_test.png")
