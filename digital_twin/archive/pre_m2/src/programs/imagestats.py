"""Pure-numpy image statistics shared by the container programs and the host analysis: luminance, subject masks, exposure metrics, id packing, ladder choice."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Rec. 709 luma weights on linear-light rgb in [0, 1].
LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)
# Eight-bit quantisation: a pixel at or above 254/255 has clipped, one at or below 1/255 is black.
CLIP_LEVEL = 1.0 - 1.0 / 255.0
BLACK_LEVEL = 1.0 / 255.0
BACKGROUND_LABEL = "BACKGROUND"
UNLABELLED_LABEL = "UNLABELLED"
ID_PNG_GRAY16 = "gray16"
ID_PNG_RGBA8_LE = "rgba8_le_uint32"
SEGMENTATION_PNG_ENCODINGS = (ID_PNG_GRAY16, ID_PNG_RGBA8_LE)
GRAY16_MAX_ID = 65535
NORMALS_PNG_ENCODING = "normals_rgb8_unit"
# Shorter vectors than this are background, not normals; a genuine unit normal can never encode to exact black.
NORMAL_MIN_LENGTH = 1e-6


def flatten_alpha(rgba: np.ndarray) -> np.ndarray:
    """Premultiply alpha onto black and return rgb uint8; a three-channel input is returned as uint8 unchanged."""
    array = np.asarray(rgba)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"expected HxWx3 or HxWx4, got shape {array.shape}")
    if array.shape[2] == 3:
        return array.astype(np.uint8, copy=False)
    rgb = array[..., :3].astype(np.float64)
    alpha = array[..., 3:4].astype(np.float64) / 255.0
    return np.clip(np.rint(rgb * alpha), 0, 255).astype(np.uint8)


def luminance(rgb_u8: np.ndarray) -> np.ndarray:
    """Rec. 709 luma in [0, 1] from uint8 rgb or rgba, alpha premultiplied onto black."""
    flat = flatten_alpha(rgb_u8).astype(np.float64) / 255.0
    return flat[..., 0] * LUMA_WEIGHTS[0] + flat[..., 1] * LUMA_WEIGHTS[1] + flat[..., 2] * LUMA_WEIGHTS[2]


def subject_mask(depth: np.ndarray, background_cut_m: float) -> np.ndarray:
    """Pixels whose finite depth is positive and nearer than the background cut."""
    depth_array = np.asarray(depth, dtype=np.float64)
    if depth_array.ndim == 3:
        depth_array = depth_array[..., 0]
    return np.isfinite(depth_array) & (depth_array > 0.0) & (depth_array < float(background_cut_m))


def exposure_metrics(rgb: np.ndarray, depth: np.ndarray, background_cut_m: float) -> dict[str, float]:
    """Subject-pixel luminance statistics: the evidence an exposure bar is written in."""
    luma = luminance(rgb)
    subject = subject_mask(depth, background_cut_m)
    if luma.shape != subject.shape:
        raise ValueError(f"rgb {luma.shape} and depth {subject.shape} disagree in size")
    values = luma[subject]
    if values.size == 0:
        return {"subject_fraction": 0.0, "median": 0.0, "mean": 0.0, "clipped_fraction": 0.0, "p01": 0.0, "p99": 0.0, "black_fraction": 0.0}
    return {
        "subject_fraction": float(subject.mean()),
        "median": float(np.median(values)),
        "mean": float(values.mean()),
        "clipped_fraction": float((values >= CLIP_LEVEL).mean()),
        "p01": float(np.percentile(values, 1)),
        "p99": float(np.percentile(values, 99)),
        "black_fraction": float((values <= BLACK_LEVEL).mean()),
    }


def _class_labels(label_text: str, semantic_type: str) -> list[str]:
    """Split a Replicator label string such as 'class:a,b' or a mapping-like text into the class labels it carries."""
    labels: list[str] = []
    for part in str(label_text).split(";"):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            kind, _, value = part.partition(":")
            if kind.strip() != semantic_type:
                continue
            part = value
        labels.extend(p.strip() for p in part.split(",") if p.strip())
    return labels


def _labels_of(entry: Any, semantic_type: str) -> list[str]:
    """Normalise one idToLabels value (dict {type: label} or string) into class labels."""
    if isinstance(entry, dict):
        found: list[str] = []
        for kind, value in entry.items():
            if str(kind) == semantic_type:
                found.extend(p.strip() for p in str(value).split(",") if p.strip())
        return found
    return _class_labels(str(entry), semantic_type)


def semantic_summary(ids: np.ndarray, id_to_labels: dict[Any, Any], semantic_type: str = "class") -> dict[str, Any]:
    """Which ids and class labels a segmentation buffer carries, with the unlabelled and background shares."""
    id_array = np.asarray(ids)
    if id_array.ndim == 3:
        id_array = id_array[..., 0]
    total = int(id_array.size)
    present, counts = np.unique(id_array, return_counts=True)
    pixels_per_id = {int(i): int(c) for i, c in zip(present.tolist(), counts.tolist(), strict=True)}
    lookup = {int(k): v for k, v in id_to_labels.items()}
    classes: set[str] = set()
    unlabelled_pixels = 0
    background_pixels = 0
    for ident, count in pixels_per_id.items():
        entry = lookup.get(ident)
        if entry is None:
            unlabelled_pixels += count
            continue
        labels = _labels_of(entry, semantic_type)
        names = {name for name in labels if name}
        if UNLABELLED_LABEL in names or (not names and UNLABELLED_LABEL in str(entry)):
            unlabelled_pixels += count
        if BACKGROUND_LABEL in names or (not names and BACKGROUND_LABEL in str(entry)):
            background_pixels += count
        classes.update(name for name in names if name not in (BACKGROUND_LABEL, UNLABELLED_LABEL))
    return {
        "ids_present": [int(i) for i in present.tolist()],
        "pixels_per_id": pixels_per_id,
        "classes_present": sorted(classes),
        "unlabelled_fraction": unlabelled_pixels / total if total else 0.0,
        "background_fraction": background_pixels / total if total else 0.0,
    }


def encode_ids_png(ids: np.ndarray) -> tuple[np.ndarray, str]:
    """Pack an id buffer losslessly into a PNG-able array: 16-bit grayscale when it fits, else RGBA8 little-endian uint32."""
    id_array = np.asarray(ids)
    if id_array.ndim == 3:
        id_array = id_array[..., 0]
    if id_array.ndim != 2:
        raise ValueError(f"expected a 2-d id buffer, got shape {id_array.shape}")
    if np.issubdtype(id_array.dtype, np.signedinteger) and id_array.size and int(id_array.min()) < 0:
        raise ValueError("negative ids cannot be packed")
    as_u32 = id_array.astype(np.uint32)
    max_id = int(as_u32.max()) if as_u32.size else 0
    if max_id <= GRAY16_MAX_ID:
        return as_u32.astype(np.uint16), ID_PNG_GRAY16
    packed = np.ascontiguousarray(as_u32.astype("<u4")).view(np.uint8).reshape(*as_u32.shape, 4)
    return packed, ID_PNG_RGBA8_LE


def decode_ids_png(array: np.ndarray, encoding: str) -> np.ndarray:
    """Invert encode_ids_png back to a uint32 id buffer."""
    data = np.asarray(array)
    if encoding == ID_PNG_GRAY16:
        if data.ndim != 2:
            raise ValueError(f"gray16 encoding expects a 2-d array, got shape {data.shape}")
        return data.astype(np.uint32)
    if encoding == ID_PNG_RGBA8_LE:
        if data.ndim != 3 or data.shape[2] != 4:
            raise ValueError(f"rgba8 encoding expects HxWx4, got shape {data.shape}")
        return np.ascontiguousarray(data.astype(np.uint8)).view("<u4").reshape(data.shape[0], data.shape[1]).astype(np.uint32)
    raise ValueError(f"unknown id png encoding {encoding!r}")


def encode_normals_png(normals: np.ndarray) -> tuple[np.ndarray, str]:
    """Map unit world normals from [-1, 1] to rgb8; pixels without a finite non-zero vector encode to exact black."""
    array = np.asarray(normals, dtype=np.float64)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError(f"expected HxWx3+ normals, got shape {array.shape}")
    vectors = array[..., :3]
    length = np.linalg.norm(vectors, axis=-1)
    valid = np.isfinite(length) & (length > NORMAL_MIN_LENGTH)
    unit = np.zeros_like(vectors)
    np.divide(vectors, length[..., None], out=unit, where=valid[..., None])
    packed = np.clip(np.rint((unit + 1.0) / 2.0 * 255.0), 0, 255).astype(np.uint8)
    packed[~valid] = 0
    return packed, NORMALS_PNG_ENCODING


def decode_normals_png(array: np.ndarray) -> np.ndarray:
    """Invert encode_normals_png; exact-black pixels decode to the zero vector."""
    data = np.asarray(array)
    if data.ndim != 3 or data.shape[2] != 3:
        raise ValueError(f"normals png expects HxWx3, got shape {data.shape}")
    vectors = data.astype(np.float64) / 255.0 * 2.0 - 1.0
    vectors[~data.any(axis=-1)] = 0.0
    return vectors.astype(np.float32)


def boundary_edges(ids: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels whose id differs from the neighbour right or below: the wireframe of an id buffer."""
    id_array = np.asarray(ids)
    if id_array.ndim == 3:
        id_array = id_array[..., 0]
    if id_array.ndim != 2:
        raise ValueError(f"expected a 2-d id buffer, got shape {id_array.shape}")
    edges = np.zeros(id_array.shape, dtype=bool)
    edges[:, :-1] |= id_array[:, :-1] != id_array[:, 1:]
    edges[:-1, :] |= id_array[:-1, :] != id_array[1:, :]
    return edges


def ladder_points(max_s: float, min_s: float, stops_step: float) -> list[float]:
    """Exposure times descending geometrically from max_s to min_s in steps of stops_step stops."""
    if max_s <= 0 or min_s <= 0 or max_s < min_s:
        raise ValueError(f"ladder needs 0 < min_s <= max_s, got max_s={max_s} min_s={min_s}")
    if stops_step <= 0:
        raise ValueError(f"stops_step must be positive, got {stops_step}")
    points: list[float] = []
    current = float(max_s)
    ratio = 2.0 ** float(stops_step)
    while current >= float(min_s) * (1.0 - 1e-12):
        points.append(current)
        current = current / ratio
    return points


def band_choice(points: list[dict[str, Any]], band: tuple[float, float], target_median: float, clipped_max: float, subject_min_fraction: float) -> dict[str, Any]:
    """Choose the ladder point inside the band, under the clipped ceiling and with enough subject, closest in log space to the target median."""
    low, high = float(band[0]), float(band[1])
    if not (0.0 < low < high <= 1.0):
        raise ValueError(f"band must satisfy 0 < low < high <= 1, got {band}")
    if not points:
        return {"chosen": None, "reached_band": False, "reason": "no ladder points"}
    admissible = []
    for point in points:
        median = float(point["median"])
        inside = low <= median <= high
        clip_ok = float(point["clipped_fraction"]) <= float(clipped_max)
        subject_ok = float(point["subject_fraction"]) >= float(subject_min_fraction)
        if inside and clip_ok and subject_ok and median > 0.0:
            admissible.append(point)
    if not admissible:
        medians = [float(p["median"]) for p in points]
        return {
            "chosen": None,
            "reached_band": False,
            "reason": f"no point inside band [{low},{high}] with clipped<={clipped_max} and subject>={subject_min_fraction}; medians span {min(medians):.4g}..{max(medians):.4g} over {len(points)} points",
        }
    chosen = min(admissible, key=lambda p: abs(math.log(float(p["median"])) - math.log(float(target_median))))
    return {
        "chosen": chosen,
        "reached_band": True,
        "reason": f"{len(admissible)}/{len(points)} points admissible; chosen exposure_time_s={chosen['exposure_time_s']} median={float(chosen['median']):.4f} target={target_median}",
    }
