"""Our DR images of Christian's views: the photometric part of a G2_benchmark training run's randomization, applied
to whole rendered views, so the viewpoint policy can train on randomized images of his task (as the flights' student
arm trains on randomized atlas images).

From the run's config.json (aug "sensor"; G2_benchmark.training.data, PR #335) and in the trainer's order:
reflections on the named parts, stars and speckle on the empty space, then per-part brightness, contrast and shadow,
then the camera effects. Flips, quarter turns, shifts, zooms and turns are left out: the policy reads where each part
sits in the frame, so a moved image would describe another view. A strength ramp, copy-paste and scene-randomized
Raster variants are refused (the distilled student's recipe has none of them). Draw k of view v uses the trainer's
generators seeded (seed, k, v) in place of (seed, epoch, view), so every image is reproducible. The trainer applies
these to 1,024-pixel crops of the same renders; sizes set in pixels (blur, noise, stars per megapixel) mean the same
here, while the reflection blobs and bands scale with the whole frame instead of the crop.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

PART_NAMES = ("mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli")
OTHER = 9                       # the inspector and unlabelled pixels: neither empty space nor a part


class Randomizer:
    """randomize(rgb, ids, draw, view) -> one uint8 HxWx3 draw of a run's photometric randomization."""

    def __init__(self, config_path: Path, seed: int = 50):
        from G2_benchmark.training import data as T

        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if config.get("aug") != "sensor":
            raise ValueError(f"only runs with aug 'sensor' are supported, not {config.get('aug')!r}")
        for key in ("ramp", "copy_paste", "raster_variants"):
            if config.get(key) is not None:
                raise ValueError(f"{key} is not supported for whole-view randomization: {config[key]!r}")
        if tuple(T.PART_NAMES) != PART_NAMES:
            raise ValueError(f"the trainer's part order changed: {T.PART_NAMES}")
        self.T, self.seed = T, int(seed)
        self.sensor = T.load_sensor(config.get("sensor"))
        self.parts = None if config.get("parts") is None else T.load_parts(config["parts"])
        self.background = None if config.get("background") is None else T.load_background(config["background"])
        self.reflection = None if config.get("reflection") is None else T.load_reflection(config["reflection"])
        self.config_path = str(config_path)
        self.config_sha256 = hashlib.sha256(Path(config_path).read_bytes()).hexdigest()

    def randomize(self, rgb: np.ndarray, ids: np.ndarray, draw: int, view: int) -> np.ndarray:
        T = self.T
        if rgb.shape[:2] != ids.shape:
            raise ValueError(f"image {rgb.shape[:2]} and ids {ids.shape} differ in size")
        images = np.ascontiguousarray(rgb, dtype=np.uint8)[None]
        if self.reflection is not None:
            images = T._reflections(images, ids, np.random.default_rng([self.seed, draw, view, T.REFLECTION_STREAM]),
                                    self.reflection)
        if self.background is not None:
            images = T._background(images, ids, np.random.default_rng([self.seed, draw, view, T.BACKGROUND_STREAM]),
                                   self.background)
        rng = np.random.default_rng([self.seed, draw, view])
        image = images[0]
        if self.parts is not None:
            image = T._parts(image, ids, rng, self.parts)
        return T._sensor(image, rng, self.sensor)

    def record(self) -> dict:
        return {"config": self.config_path, "config_sha256": self.config_sha256, "seed": self.seed,
                "order": [name for name, on in (("reflection", self.reflection), ("background", self.background),
                                                ("parts", self.parts), ("sensor", self.sensor)) if on is not None]}


def family_ids(frame_dir: Path) -> np.ndarray:
    """The trainer's ids of one rendered view (component_ids.png with component_labels.json beside it), mapped by
    name: 0 empty space, 1..8 the families in PART_NAMES order, OTHER for the inspector and unlabelled pixels."""
    labels = json.loads((frame_dir / "component_labels.json").read_text(encoding="utf-8"))["class_ids"]
    ids = np.asarray(Image.open(frame_dir / "component_ids.png"))
    out = np.full(ids.shape, OTHER, dtype=np.uint8)
    out[ids == labels["background"]] = 0
    for k, name in enumerate(PART_NAMES, start=1):
        out[ids == labels[name]] = k
    return out
