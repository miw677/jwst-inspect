import numpy as np
import json
from pathlib import Path
GT_FIELDS={'semantic_gt': 'semantic_segmentation.png', 'semantic_labels': 'class_mapping.json', 'component_gt': 'component_ids.png', 'component_labels': 'component_labels.json'}
FAMILY_IDS={'background': 0, 'mirror': 1, 'structure': 2, 'sunshield': 3, 'bus': 4, 'solar_array': 5, 'antenna': 6, 'sensor': 7, 'mli': 8, 'inspector': 9}
FINE_TO_FAMILY={'primary_mirror_segment': 'mirror', 'secondary_mirror': 'mirror', 'secondary_support_strut': 'structure', 'unclassified_structure': 'structure', 'mirror_backplane_support': 'structure', 'deployment_tower': 'structure', 'stray_light_baffle': 'structure', 'sunshield_membrane': 'sunshield', 'sunshield_boom': 'sunshield', 'spacecraft_bus': 'bus', 'isim_enclosure': 'bus', 'propulsion_component': 'bus', 'solar_array_panel': 'solar_array', 'antenna_dish': 'antenna', 'star_tracker': 'sensor', 'thermal_blanket': 'mli', 'inspector_body': 'inspector'}
TAXONOMY_VERSION="jwst-component-families-v1"
IGNORE_ID=255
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
