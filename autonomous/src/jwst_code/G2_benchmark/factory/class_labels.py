"""Stable serialization of Replicator's semantic labels and color masks."""

import hashlib

import numpy as np


def canonical_class_label(value):
    if not isinstance(value, str) or "," not in value:
        return value
    return ",".join(sorted(part.strip() for part in value.split(",")))


def class_mapping_from_labels(id_to_labels):
    return {
        str(color): {
            "class": canonical_class_label(
                str(info.get("class", "UNKNOWN")) if isinstance(info, dict) else str(info)
            )
        }
        for color, info in id_to_labels.items()
    }


def _rgba_key(value):
    if isinstance(value, str):
        value = tuple(int(part.strip()) for part in value.strip("()[] ").split(","))
    else:
        value = tuple(int(part) for part in value)
    if len(value) != 4 or any(part < 0 or part > 255 for part in value):
        raise ValueError(f"Invalid semantic RGBA key: {value!r}")
    return value


def canonicalize_colorized_mask(segmentation, id_to_labels):
    """Return a stable RGBA mask and sidecar mapping for equivalent class pixels."""
    pixels = np.ascontiguousarray(segmentation)
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 4:
        raise ValueError("Expected a uint8 RGBA semantic mask")

    source_classes = {}
    for color, info in id_to_labels.items():
        label = str(info.get("class", "UNKNOWN")) if isinstance(info, dict) else str(info)
        source_classes[_rgba_key(color)] = canonical_class_label(label)

    palette = {"BACKGROUND": (0, 0, 0, 0), "UNLABELLED": (0, 0, 0, 255)}
    used = set(palette.values())
    for label in sorted(set(source_classes.values()) - set(palette)):
        salt = 0
        while True:
            digest = hashlib.sha256(f"{label}#{salt}".encode()).digest()
            color = (digest[0], digest[1], digest[2], 255)
            if color not in used:
                break
            salt += 1
        palette[label] = color
        used.add(color)

    output = np.empty_like(pixels)
    packed_pixels = pixels.view(np.uint32).reshape(pixels.shape[:2])
    packed_output = output.view(np.uint32).reshape(output.shape[:2])
    covered = np.zeros(pixels.shape[:2], dtype=bool)
    for source_color, label in source_classes.items():
        old = np.asarray(source_color, dtype=np.uint8).view(np.uint32)[0]
        new = np.asarray(palette[label], dtype=np.uint8).view(np.uint32)[0]
        selection = packed_pixels == old
        packed_output[selection] = new
        covered |= selection
    if not covered.all():
        raise ValueError("Semantic mask contains colors absent from idToLabels")

    mapping = {
        str(color): {"class": label}
        for label, color in sorted(palette.items())
        if label in source_classes.values()
    }
    return output, mapping
