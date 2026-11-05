"""Create documented overview texture levels while retaining every full-resolution input."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, input_directory, knob, sha256

p = argparse.ArgumentParser()
p.add_argument("--attempt", type=Path, required=True)
a = p.parse_args()
root = a.attempt
out = root / "outputs/textures"
out.mkdir(parents=True, exist_ok=True)
Image.MAX_IMAGE_PIXELS = None
width = knob("OBS_OVERVIEW_TEXTURE_WIDTH", 8192)
manifest = []
moon = input_directory(root, "surfaces") / "moon_color.tif"
with Image.open(moon) as im:
    size = im.size
    print(f"Preparing lunar overview from full source {moon}: {size}", flush=True)
    im.resize((width, width // 2), Image.Resampling.LANCZOS).convert("RGB").save(out / "Moon.png")
manifest.append(
    {
        "body": "Moon",
        "source": str(moon),
        "source_size": size,
        "level_size": [width, width // 2],
        "source_sha256": sha256(moon),
        "output_sha256": sha256(out / "Moon.png"),
        "processing": "overview resampling, full source retained for surface tiles",
    }
)
month = knob("OBS_EARTH_IMAGERY_MONTH", 9)
canvas = Image.new("RGB", (width, width // 2))
for i, column in enumerate("ABCD"):
    for j, row in enumerate("12"):
        candidates = list((input_directory(root, "surfaces") / "earth").glob(f"world.2004{month:02d}.3x21600x21600.{column}{row}_geo.tif"))
        if len(candidates) != 1:
            raise ValueError(f"expected one Earth tile {column}{row}, found {candidates}")
        file = candidates[0]
        with Image.open(file) as im:
            size = im.size
            print(f"Preparing Earth overview tile {file}: {size}", flush=True)
            tile = im.resize((width // 4, width // 4), Image.Resampling.LANCZOS).convert("RGB")
        canvas.paste(tile, (i * width // 4, j * width // 4))
        manifest.append(
            {
                "body": "Earth",
                "source": str(file),
                "source_size": size,
                "source_sha256": sha256(file),
                "observation_month": f"2004-{month:02d}",
                "processing": "unshaded Blue Marble Next Generation, overview level; observation date does not follow simulation date",
            }
        )
canvas.save(out / "Earth.png")
for body, name, factor in [("Earth", "earth_global_height_m.tif", 1.0), ("Moon", "moon_height_km.tif", 1000.0)]:
    source = input_directory(root, "surfaces") / name
    with Image.open(source) as im:
        print(f"Inspecting measured elevation {body}: mode={im.mode} size={im.size}", flush=True)
        grid = (
            np.asarray(im.resize((knob("OBS_GLOBE_LON_SEGMENTS", 256) + 1, knob("OBS_GLOBE_LAT_SEGMENTS", 128) + 1), Image.Resampling.BILINEAR), dtype=float)
            * factor
        )
    np.save(out / (body + "_height_m.npy"), grid)
    atomic_json(
        out / (body + "_height_m.json"),
        {
            "source": str(source),
            "sha256": sha256(source),
            "source_to_m_factor": factor,
            "orientation": "north to south, west to east",
            "min_m": float(np.nanmin(grid)),
            "max_m": float(np.nanmax(grid)),
            "exaggeration": 1.0,
            "status": "overview displacement; local terrain tiles pending",
        },
    )
atomic_json(out / "overview_manifest.json", manifest)
print(f"Overview assets complete: {out}", flush=True)
