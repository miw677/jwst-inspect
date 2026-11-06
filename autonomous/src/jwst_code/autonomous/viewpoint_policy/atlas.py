"""The viewpoint atlas: candidate camera poses on the safe shell, the surface samples each one truly sees, and the image
features each perception model extracts from each rendering of each pose.

The atlas is data, built once on the workstation: the truth from the flights' survey geometry, the images from the
Raster (nominal and randomized), RTX real-time and path-traced renderers, the features from segmentation models.
Training and evaluation read it through this module; nothing in this package renders, segments or reads USD.

Feature contract (mask_features, the single owner): for each of the eight scored component families, the fraction of
the frame's pixels the model labels with it and the normalized centroid (x, y in [-1, 1], 0 when absent; x grows to
the image's right, y downward). Variant names: "raster" (the nominal Raster render), "rt", "pt" and the randomized
training images "dr<k>". camera_axes holds each pose's camera right and up (target frame), which place an image
centroid in the world: image x along right, image y along minus up.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np


SCHEMA = "jwst-viewpoint-atlas-v1"
CLASSES = ("mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli")
FEATURE_SIZE = 3 * len(CLASSES)
RASTER, RT, PT = "raster", "rt", "pt"


def clean_mask(mask, min_patch_px: int) -> np.ndarray:
    """The mask with every connected patch of one id smaller than min_patch_px pixels given the most common other id
    around it (counted in a window sized to the limit, from pixels outside such patches), so specks and islands of a
    wrong family vanish while everything larger keeps its place; 0 returns the mask unchanged."""
    mask = np.asarray(mask)
    if min_patch_px <= 0:
        return mask
    from scipy import ndimage

    small = np.zeros(mask.shape, dtype=bool)
    for label in np.unique(mask):
        patches, count = ndimage.label(mask == label)
        if count:
            sizes = np.bincount(patches.ravel())
            tiny = sizes < min_patch_px
            tiny[0] = False
            small |= tiny[patches]
    if not small.any():
        return mask
    window = 2 * int(np.ceil(np.sqrt(min_patch_px))) + 1
    best = np.full(mask.shape, -1.0, dtype=np.float32)
    fill = mask.copy()
    for label in np.unique(mask[~small]):
        share = ndimage.uniform_filter(((mask == label) & ~small).astype(np.float32), size=window, mode="nearest")
        better = share > best
        fill[better], best[better] = label, share[better]
    return np.where(small, fill, mask).astype(mask.dtype)


def mask_features(mask, min_patch_px: int = 0) -> np.ndarray:
    """(24,) float32 features of one family-id mask (ids 1..8 are the scored families; other ids are ignored), after
    clean_mask with min_patch_px (0, the default: as segmented)."""
    mask = clean_mask(mask, min_patch_px)
    if mask.ndim != 2 or not mask.size:
        raise ValueError("A feature mask must be a non-empty 2-D array of family ids")
    height, width = mask.shape
    out = np.zeros(FEATURE_SIZE, dtype=np.float32)
    counts = np.bincount(mask.reshape(-1).astype(np.int64), minlength=256)
    ys, xs = np.indices(mask.shape)
    for c in range(1, len(CLASSES) + 1):
        count = int(counts[c])
        if not count:
            continue
        hit = mask == c
        out[3 * (c - 1)] = count / mask.size
        out[3 * (c - 1) + 1] = 2.0 * (xs[hit].mean() + 0.5) / width - 1.0
        out[3 * (c - 1) + 2] = 2.0 * (ys[hit].mean() + 0.5) / height - 1.0
    return out


def default_camera_axes(directions) -> np.ndarray:
    """(D, 2, 3) camera right and up of views aimed at the origin with the aim solver's default up (target z, or y
    near the poles), ignoring the small camera-mount offset: the axes of an atlas built without its body rotations."""
    directions = np.asarray(directions, dtype=float)
    forward = -directions
    reference = np.where((np.abs(forward[:, 2]) < .9)[:, None], [0., 0., 1.], [0., 1., 0.])
    right = np.cross(forward, reference)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    return np.stack([right, np.cross(right, forward)], axis=1)


def truth_camera_axes(rotations, camera_rotation) -> np.ndarray:
    """(D, 2, 3) camera right and up of body rotations with the survey camera mount (optical = body @ mount)."""
    optical = np.asarray(rotations, dtype=float) @ np.asarray(camera_rotation, dtype=float)
    return np.stack([optical[:, :, 0], optical[:, :, 1]], axis=1)


@dataclass(frozen=True)
class Atlas:
    """D candidate poses, S surface samples and the image features of every (model, variant, pose)."""

    directions: np.ndarray            # (D, 3) unit vectors, target frame
    standoff_m: float
    visible: np.ndarray               # (D, S) bool: samples the camera at pose d truly sees
    sample_region: np.ndarray         # (S,) family index of each sample
    features: dict = field(default_factory=dict)   # {model: {variant: (D, FEATURE_SIZE) float32}}
    provenance: dict = field(default_factory=dict)
    camera_axes: np.ndarray | None = None          # (D, 2, 3) camera right and up; default_camera_axes when None

    def __post_init__(self):
        directions, visible = np.asarray(self.directions), np.asarray(self.visible)
        if directions.ndim != 2 or directions.shape[1] != 3 or not np.allclose(np.linalg.norm(directions, axis=1), 1,
                                                                                 atol=1e-6):
            raise ValueError("Atlas directions must be (D, 3) unit vectors")
        if self.camera_axes is None:
            object.__setattr__(self, "camera_axes", default_camera_axes(directions))
        axes = np.asarray(self.camera_axes, dtype=float)
        if (axes.shape != (len(directions), 2, 3) or not np.allclose(np.linalg.norm(axes, axis=2), 1, atol=1e-6)
                or not np.allclose((axes[:, 0] * axes[:, 1]).sum(1), 0, atol=1e-6)):
            raise ValueError("Atlas camera axes must be (D, 2, 3) orthonormal right and up vectors")
        if visible.dtype != bool or visible.shape[0] != len(directions):
            raise ValueError("Atlas visibility must be a (D, S) boolean array")
        regions = np.asarray(self.sample_region)
        if regions.shape != (visible.shape[1],) or not np.isin(regions, range(len(CLASSES))).all():
            raise ValueError(f"Every sample needs a family index in 0..{len(CLASSES) - 1}")
        if not self.standoff_m > 0:
            raise ValueError("The standoff must be positive")
        for model, variants in self.features.items():
            for variant, values in variants.items():
                if np.asarray(values).shape != (len(directions), FEATURE_SIZE):
                    raise ValueError(f"Features {model}/{variant} must be (D, {FEATURE_SIZE})")

    @property
    def size(self) -> int:
        return len(self.directions)

    def region_counts(self) -> np.ndarray:
        return np.bincount(self.sample_region, minlength=len(CLASSES))

    def ceiling(self) -> np.ndarray:
        """Per-family fraction of samples any atlas pose sees: the best coverage the atlas allows."""
        seen = self.visible.any(0)
        return np.array([seen[self.sample_region == r].mean() for r in range(len(CLASSES))])

    def save(self, path) -> str:
        arrays = {"directions": self.directions, "standoff_m": np.float64(self.standoff_m), "visible": self.visible,
                  "sample_region": self.sample_region, "camera_axes": np.asarray(self.camera_axes, dtype=float)}
        for model, variants in self.features.items():
            for variant, values in variants.items():
                arrays[f"features__{model}__{variant}"] = np.asarray(values, dtype=np.float32)
        arrays["meta"] = np.frombuffer(json.dumps({"schema": SCHEMA, "provenance": self.provenance}).encode("utf-8"),
                                       dtype=np.uint8)
        np.savez_compressed(path, **arrays)
        return file_sha256(path)

    @classmethod
    def load(cls, path) -> "Atlas":
        with np.load(path) as data:
            meta = json.loads(bytes(data["meta"]).decode("utf-8"))
            if meta.get("schema") != SCHEMA:
                raise ValueError(f"{path}: not a {SCHEMA} atlas")
            features = {}
            for key in data.files:
                if key.startswith("features__"):
                    _, model, variant = key.split("__")
                    features.setdefault(model, {})[variant] = data[key]
            return cls(data["directions"], float(data["standoff_m"]), data["visible"], data["sample_region"],
                       features, {**meta["provenance"], "file": str(path), "sha256": file_sha256(path)},
                       data["camera_axes"] if "camera_axes" in data.files else None)


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
