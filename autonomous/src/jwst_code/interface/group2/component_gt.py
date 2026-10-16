"""Same-camera semantic truth and a stable Group 2 family-ID mask, independent of planning decisions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from autonomous.environment.segment_nbv_planner import SEGMENT_CLASSES, SEGMENT_REGIONS, TAXONOMY_VERSION


GT_FIELDS = {"semantic_gt": "semantic_segmentation.png", "semantic_labels": "class_mapping.json",
             "component_gt": "component_ids.png", "component_labels": "component_labels.json"}
FAMILY_IDS = {"background": 0, **{name: i + 1 for i, name in enumerate(SEGMENT_REGIONS)}, "inspector": 9}
IGNORE_ID = 255
FINE_TO_FAMILY = {label: family for family, labels in SEGMENT_CLASSES.items() for label in labels}
FINE_TO_FAMILY["inspector_body"] = "inspector"


def write_component_gt(output, segmentation, mapping, *, frame_id, resolution):
    """Write canonical Factory colors plus lossless family IDs; unmapped visible classes fail explicitly."""
    from PIL import Image

    pixels = np.asarray(segmentation)
    if pixels.dtype != np.uint8 or pixels.shape != (resolution[1], resolution[0], 4):
        raise ValueError("Semantic GT dimensions must match the captured RGB camera")
    ids = np.full(pixels.shape[:2], IGNORE_ID, dtype=np.uint8)
    assigned = np.zeros(ids.shape, dtype=bool)
    enriched = {}
    for color, entry in mapping.items():
        rgba = tuple(int(part.strip()) for part in color.strip("()[] ").split(","))
        if len(rgba) != 4 or any(value < 0 or value > 255 for value in rgba):
            raise ValueError("Invalid semantic RGBA mapping")
        label = entry["class"]
        if label in {"BACKGROUND", "background"}:
            family, family_id = "background", 0
        elif label in {"UNLABELLED", "unlabelled"}:
            family, family_id = None, IGNORE_ID
        elif label in FINE_TO_FAMILY:
            family = FINE_TO_FAMILY[label]
            family_id = FAMILY_IDS[family]
        else:
            raise ValueError(f"Unmapped semantic class in component GT: {label}")
        selected = np.all(pixels == np.array(rgba, dtype=np.uint8), axis=2)
        ids[selected] = family_id
        assigned |= selected
        enriched[color] = {**entry, "group2_mask": family, "component_id": family_id}
    if not assigned.all():
        raise ValueError("Semantic GT contains pixels missing from its class mapping")
    output = Path(output)
    files = {key: output / name for key, name in GT_FIELDS.items()}
    Image.fromarray(pixels).save(files["semantic_gt"])
    Image.fromarray(ids).save(files["component_gt"])
    # Match the Factory sidecar reader; IDs remain a separate, explicitly named taxonomy.
    files["semantic_labels"].write_text(json.dumps({"frame_id": frame_id, "colorized": True, "classes": enriched}, indent=2))
    counts = {name: int(np.count_nonzero(ids == value)) for name, value in FAMILY_IDS.items()}
    files["component_labels"].write_text(json.dumps({
        "schema": "group3-component-gt-v1", "taxonomy_version": TAXONOMY_VERSION,
        "class_ids": FAMILY_IDS, "ignore_id": IGNORE_ID, "fine_to_family": FINE_TO_FAMILY,
        "frame_id": frame_id, "resolution": list(resolution), "visible_pixel_count": counts,
        "pixel_coverage_is_not_surface_coverage": True,
    }, indent=2))
    return {"files": files, "taxonomy_version": TAXONOMY_VERSION, "visible_pixel_count": counts,
            "ignore_pixel_count": int(np.count_nonzero(ids == IGNORE_ID))}


class ComponentSemanticLayer:
    """Expose existing G1 labels to Replicator in an owned session layer; never edit published USD files."""

    def __init__(self, stage, mount_path):
        from pxr import Sdf, Usd, UsdGeom, UsdSemantics

        self.stage = stage
        self.layer = Sdf.Layer.CreateAnonymous("group3_component_gt.usda")
        self.session = stage.GetSessionLayer()
        self.session.subLayerPaths.insert(0, self.layer.identifier)
        try:
            with Usd.EditContext(stage, self.layer):
                mount = stage.GetPrimAtPath(mount_path)
                for prim in Usd.PrimRange(mount):
                    if not prim.IsA(UsdGeom.Mesh):
                        continue
                    ancestor, label = prim, None
                    while ancestor and ancestor != mount:
                        label = ancestor.GetAttribute("semantic:class").Get()
                        if label:
                            break
                        ancestor = ancestor.GetParent()
                    if label not in FINE_TO_FAMILY:
                        continue
                    labels = UsdSemantics.LabelsAPI.Apply(prim, "class")
                    labels.CreateLabelsAttr().Set([label])
        except BaseException:
            self.close()
            raise

    def close(self):
        """Remove only this capture adapter's in-memory semantic opinions."""
        if self.layer.identifier in self.session.subLayerPaths:
            self.session.subLayerPaths.remove(self.layer.identifier)


def capture_file_fields(record):
    """Keep historical RGB pairs readable; new GT records must contain the complete four-file set."""
    from interface.group2.group2_storage import RGB_FIELDS
    fields = dict(RGB_FIELDS)
    present = set(GT_FIELDS) & record.keys()
    if present and present != set(GT_FIELDS):
        raise ValueError("A semantic capture requires both masks and both label tables")
    if present:
        fields.update(GT_FIELDS)
    return fields


def export_factory(episode_dirs, destination, *, dataset_role="development"):
    """Preserve the Factory export API while sharing manual captures, identities and portable role handling."""
    from interface.group2.delivery_export import export_delivery

    return export_delivery(episode_dirs, destination, option="optionB", dataset_role=dataset_role)


def main():
    """Create a new portable development dataset; existing exports are never overwritten."""
    import argparse
    parser = argparse.ArgumentParser(description="Export retained RGB/semantic GT pairs for Group 2")
    parser.add_argument("--episode-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--option", choices=("optionA", "optionB"), default="optionB")
    parser.add_argument("--dataset-role", choices=("development", "train", "validation", "test"), default="development")
    parser.add_argument("--u2-package", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    try:
        from interface.group2.delivery_export import export_delivery

        print(export_delivery(args.episode_dir, args.output, option=args.option, dataset_role=args.dataset_role,
                              u2_packages=args.u2_package))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Factory GT export: {exc}\n")


if __name__ == "__main__":
    main()
