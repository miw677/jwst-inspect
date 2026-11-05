"""Retain the NASA cloud and night-light composites named in config/observatory/earth_layers.json, check their bytes against the pins, and write the textures the scene binds with a recipe manifest."""

import argparse
import json
import os
import time
from datetime import date, datetime
from datetime import time as utc_time
from pathlib import Path

import numpy as np
from PIL import Image

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, knob, sha256, utc
from observatory.inputs import fetch
from observatory.planet_appearance import earth_surface_statistics, read_image

Image.MAX_IMAGE_PIXELS = None


def cloud_opacity(fraction, floor, gamma):
    """Map a monthly cloud fraction to the shell's opacity: fractions below the floor read as clear sky and the remainder follows a power law, so persistent cloud systems stay opaque while the thin haze that covers most of the composite does not grey the oceans."""
    if not 0 <= floor < 1 or gamma <= 0:
        raise ValueError("cloud opacity floor must lie in [0, 1) and gamma must be positive")
    return np.clip((np.asarray(fraction, dtype=float) - floor) / (1.0 - floor), 0.0, 1.0) ** gamma


def cloud_texture(source, destination):
    """Read the cloud composite as one grayscale channel, remap it to opacity, and write the 8-bit PNG the cloud shell reads."""
    with Image.open(source) as image:
        print(f"Cloud composite mode={image.mode} size={image.size}", flush=True)
        array = np.asarray(image.convert("L"))
    if array.ndim != 2 or array.shape[0] * 2 != array.shape[1]:
        raise ValueError(f"cloud composite is not an equirectangular map: shape {array.shape}")
    floor = knob("OBS_CLOUD_OPACITY_FLOOR", 0.35)
    gamma = knob("OBS_CLOUD_OPACITY_GAMMA", 1.6)
    opacity = cloud_opacity(array / 255.0, floor, gamma)
    encoded = np.round(opacity * 255.0).astype(np.uint8)
    temporary = destination.with_name(destination.name + ".partial.png")
    Image.fromarray(encoded).save(temporary)
    temporary.replace(destination)
    return {
        "shape": list(array.shape),
        "source_mean_fraction": float(array.mean() / 255.0),
        "source_covered_fraction": float(np.mean(array > knob("OBS_CLOUD_TEXTURE_LEVEL", 64))),
        "opacity_floor": float(floor),
        "opacity_gamma": float(gamma),
        "mean_opacity": float(opacity.mean()),
        "opaque_fraction": float(np.mean(opacity > 0.5)),
        "mapping": "appearance calibration of a monthly cloud-fraction composite to shell opacity; not a radiative cloud model",
        "sha256": sha256(destination),
    }


def night_texture(source, destination):
    """Keep the night composite's own bytes as the texture; the tile factory crops it and the recipe records its statistics."""
    with Image.open(source) as image:
        print(f"Night composite mode={image.mode} size={image.size}", flush=True)
        if image.size[0] != image.size[1] * 2:
            raise ValueError(f"night composite is not an equirectangular map: size {image.size}")
        array = np.asarray(image.convert("L"))
    lit = float(np.mean(array > knob("OBS_NIGHT_TEXTURE_LEVEL", 16)))
    destination.write_bytes(Path(source).read_bytes())
    return {"shape": [int(image.size[1]), int(image.size[0])], "mean_over_255": float(array.mean() / 255.0), "lit_fraction": lit, "sha256": sha256(destination)}


def fetch_epic_reference(root, reference_date, hour=None):
    """Retain a full-resolution NASA EPIC natural-colour reference selected nearest a parameterized UTC hour."""
    requested_day = date.fromisoformat(reference_date)
    hour = float(knob("OBS_EPIC_REFERENCE_HOUR_UTC", 12.0) if hour is None else hour)
    if not 0 <= hour < 24:
        raise ValueError("EPIC reference hour must be in [0, 24)")
    base = "https://epic.gsfc.nasa.gov"
    available = root / "inputs/earth_layers/epic" / f"available_{utc()[:10]}.json"
    available_record = fetch(f"{base}/api/natural/all", available, {"role": "EPIC available natural-colour dates"})
    dates = [date.fromisoformat(row["date"]) for row in json.loads(available.read_text())]
    if not dates or len(set(dates)) != len(dates):
        raise ValueError("EPIC available dates are empty or duplicated")
    day = min(dates, key=lambda value: (abs((value - requested_day).days), value))
    print(f"EPIC reference requested_date={requested_day} selected_available_date={day} available_dates={len(dates)}", flush=True)
    directory = root / "inputs/earth_layers/epic" / day.isoformat()
    catalog = directory / "natural.json"
    catalog_record = fetch(f"{base}/api/natural/date/{day.isoformat()}", catalog, {"role": "EPIC natural-colour reference catalog", "documentation": f"{base}/about/api"})
    rows = json.loads(catalog.read_text())
    if not rows or not isinstance(rows, list):
        raise ValueError(f"EPIC returned no reference images for {day}")
    identifiers = [row["image"] for row in rows]
    times = [datetime.fromisoformat(row["date"]) for row in rows]
    if len(set(identifiers)) != len(rows) or any(Path(name).name != name for name in identifiers) or any(stamp.date() != day for stamp in times):
        raise ValueError("EPIC catalog contains duplicate, invalid or out-of-date image records")
    origin = datetime.combine(day, utc_time())
    index = min(range(len(rows)), key=lambda i: (abs((times[i] - origin).total_seconds() - hour * 3600), rows[i]["image"]))
    selected = rows[index]
    image = directory / (selected["image"] + ".png")
    image_record = fetch(f"{base}/archive/natural/{day:%Y/%m/%d}/png/{image.name}", image, {"role": "EPIC full-disc appearance reference", "license": "NASA", "metadata": selected})
    statistics = earth_surface_statistics(read_image(image))
    manifest = {
        "schema": "observatory-epic-reference-v1", "available_dates": available_record, "catalog": catalog_record, "image": image_record,
        "selection": {"rule": "nearest available date then nearest UTC hour; earlier date and image name break ties", "requested_date": requested_day.isoformat(), "date": day.isoformat(), "hour_utc": hour},
        "audit": {"available_dates": len(dates), "raw_rows": len(rows), "unique_images": len(set(identifiers)), "missing_required_fields": 0, "wrong_date_rows": 0, "selected_rows": 1},
        "statistics": statistics, "created_at": utc(), "implementation_sha256": sha256(__file__),
        "qualification": "Natural-colour full-disc appearance reference only; cloud epoch, view and camera response differ from the simulation, so RGB is not a radiometric or pixelwise accuracy target",
    }
    out = root / "outputs/earth_layers/epic_reference" / day.isoformat()
    atomic_json(out / "manifest.json", manifest)
    atomic_json(out.parent / "latest.json", {"manifest": str(out / "manifest.json"), "sha256": sha256(out / "manifest.json")})
    print(f"EPIC reference catalog_rows={len(rows)} selected={selected['image']} utc={selected['date']} statistics={statistics} manifest={out / 'manifest.json'}", flush=True)
    return manifest


def main(root, epic_reference_date=None):
    if epic_reference_date is not None:
        return fetch_epic_reference(root, epic_reference_date)
    started = time.perf_counter()
    config_path = study / "config/observatory/earth_layers.json"
    config = json.loads(config_path.read_text())
    directory = root / "inputs/earth_layers"
    textures = root / "outputs/textures"
    textures.mkdir(parents=True, exist_ok=True)
    layers = {}
    for name, layer in config["layers"].items():
        target = directory / Path(layer["url"]).name
        record = fetch(layer["url"], target, {"role": layer["role"], "product": layer["product"], "license": layer["license"]})
        if layer["sha256"] != "pending first retrieval" and record["sha256"] != layer["sha256"]:
            raise ValueError(f"{name}: retrieved bytes {record['sha256']} differ from the pin {layer['sha256']}")
        destination = textures / layer["texture"]
        statistics = cloud_texture(target, destination) if name == "clouds" else night_texture(target, destination)
        layers[name] = {**layer, "record": record, "texture_path": str(destination), "statistics": statistics}
        print(f"Earth layer {name} retained source_sha256={record['sha256'][:12]} texture={destination} statistics={statistics}", flush=True)
    manifest = {
        "schema": "observatory-earth-layers-manifest-v1",
        "status": "complete",
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "layers": layers,
        "qualification": "reference appearance composites (MODIS cloud fraction, VIIRS 2016 night lights); not measurements at the simulation epoch",
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "implementation_sha256": sha256(__file__),
        "created_at": utc(),
        "elapsed_s": time.perf_counter() - started,
    }
    out = root / "outputs/earth_layers"
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "manifest.json", manifest)
    atomic_json(out / "latest.json", {"directory": str(out), "sha256": sha256(out / "manifest.json"), "created_at": manifest["created_at"]})
    print(f"Earth layers manifest {out / 'manifest.json'} layers={list(layers)} elapsed_s={manifest['elapsed_s']:.1f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--epic-reference-date", help="fetch a natural-colour EPIC reference nearest YYYY-MM-DD instead of rebuilding cloud/night layers")
    args = parser.parse_args()
    main(args.attempt, args.epic_reference_date)
