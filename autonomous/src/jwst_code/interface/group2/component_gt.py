"""Same-camera semantic truth and a stable Group 2 family-ID mask, independent of planning decisions."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import shutil
import tempfile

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


def export_factory(episode_dirs, destination):
    """Export stopped GT archives in the current G2 Factory layout with seed-disjoint, paired splits.

    Only retained frames can be exported. This creates a development dataset, never a registered G2 release.
    Published frames retain camera/state/task provenance; neither selected regions nor visible pixels filter GT.
    """
    from PIL import Image
    from interface.group2.group2_storage import validate_storage_path

    destination = Path(destination).expanduser().absolute()
    if destination.exists():
        raise FileExistsError(destination)
    records, identities = [], set()
    for directory in episode_dirs:
        directory = Path(directory).expanduser().resolve()
        episode = json.loads((directory / "episode.json").read_text())
        if episode["status"] not in ("completed", "interrupted"):
            raise ValueError("Stop the episode writer before exporting retained frames")
        for frame in sorted(directory.glob("step_*/frame.json")):
            validate_storage_path(directory, frame)
            record = json.loads(frame.read_text())
            if (record.get("schema_version") != "group3-live-capture-v3"
                    or record.get("semantic_gt_verified") is not True or record.get("freeze_check") != "passed"):
                raise ValueError(f"Frame has no verified same-camera semantic GT: {frame}")
            fields = capture_file_fields(record)
            if not GT_FIELDS.keys() <= fields.keys():
                raise ValueError(f"Missing GT files: {frame}")
            for key in ("episode_id", "seed", "run_id", "episode_key"):
                if record.get(key) != episode[key]:
                    raise ValueError(f"Frame/episode identity mismatch: {frame}")
            identity = (episode["run_id"], episode["episode_key"], record["control_step"])
            if identity in identities:
                raise ValueError("Duplicate retained frame in export")
            identities.add(identity)
            files = {key: validate_storage_path(directory, frame.parent / name) for key, name in fields.items()}
            sizes = []
            for key, path in files.items():
                if not path.is_file() or not path.stat().st_size:
                    raise ValueError(f"Incomplete GT capture: {path}")
                if path.suffix == ".png":
                    with Image.open(path) as image:
                        image.load()
                        sizes.append(image.size)
            if len(set(sizes)) != 1:
                raise ValueError("RGB and semantic GT dimensions disagree")
            table = json.loads(files["component_labels"].read_text())
            if table["frame_id"] != record["frame_id"] or table["class_ids"] != FAMILY_IDS:
                raise ValueError("Component label table identity or taxonomy mismatch")
            frame_key = "f" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
            group = f"seed:{episode['seed']}"
            fraction = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 2**32
            split = "train" if fraction < .7 else "val" if fraction < .85 else "test"
            records.append((frame_key, split, group, record, files))
    if not records:
        raise ValueError("No retained GT frames to export")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".factory_export_", dir=destination.parent) as temporary:
        pending = Path(temporary)
        manifest = {"schema": "group3-factory-gt-export-v1", "development_only": True,
                    "taxonomy_version": TAXONOMY_VERSION, "split_unit": "initial_state_seed",
                    "pixel_coverage_is_not_surface_coverage": True, "frames": []}
        splits = {}
        for key, split, group, record, sources in records:
            names = {"realtime_rgb": f"rgb_rt_{key}.png", "pathtraced_rgb": f"rgb_pt_{key}.png",
                     "semantic_gt": f"semantic_segmentation_{key}.png", "semantic_labels": f"segmentation_classes_{key}.json",
                     "component_gt": f"component_ids_{key}.png", "component_labels": f"component_labels_{key}.json"}
            hashes = {}
            for field, name in names.items():
                shutil.copyfile(sources[field], pending / name)
                hashes[name] = hashlib.sha256((pending / name).read_bytes()).hexdigest()
            frame_metadata = f"frame_{key}.json"
            (pending / frame_metadata).write_text(json.dumps({**record, **names}, indent=2, allow_nan=False))
            hashes[frame_metadata] = hashlib.sha256((pending / frame_metadata).read_bytes()).hexdigest()
            manifest["frames"].append({"frame_key": key, "split": split, "split_group": group,
                                       "metadata": frame_metadata, "files": names, "sha256": hashes})
            splits[key] = split
        (pending / "splits.json").write_text(json.dumps(splits, indent=2))
        (pending / "manifest.json").write_text(json.dumps(manifest, indent=2))
        pending.rename(destination)
    return destination / "manifest.json"


def main():
    """Create a new portable development dataset; existing exports are never overwritten."""
    import argparse
    parser = argparse.ArgumentParser(description="Export retained RGB/semantic GT pairs for Group 2")
    parser.add_argument("--episode-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(export_factory(args.episode_dir, args.output))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Factory GT export: {exc}\n")


if __name__ == "__main__":
    main()
