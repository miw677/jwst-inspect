"""Build a provenance-preserving Carrington continuum contrast map from complete HMI observations."""

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import OpenEXR
from astropy.io import fits
from scipy.ndimage import map_coordinates
from scipy.stats import binned_statistic
from tqdm import tqdm

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, knob, sha256, utc
from observatory.solar_observations import SolarObservation


def radial_profile(record, directory, parameters):
    source = Path(record["source"]["path"])
    digest = sha256(source)
    if digest != record["source"]["sha256"]:
        raise ValueError(f"solar source changed: {source}")
    path = directory / (digest + ".csv")
    sidecar = path.with_suffix(".json")
    if path.is_file() and sidecar.is_file():
        retained = json.loads(sidecar.read_text())
        if retained["sha256"] != sha256(path):
            raise ValueError(f"profile cache corrupted: {path}")
        print(f"Solar profile cache hit path={path} retrieved_at={retained['created_utc']} age_s={time.time() - path.stat().st_mtime}", flush=True)
        return np.loadtxt(path, delimiter=",", skiprows=1), retained
    print(f"Solar profile start source={source} sha256={digest}", flush=True)
    model = SolarObservation(record["metadata"])
    cosines = []
    values = []
    invalid = 0
    outside = 0
    with fits.open(source) as hdus:
        image = hdus[1].data
        height, width = image.shape
        for start in range(0, height, parameters["row_chunk"]):
            end = min(height, start + parameters["row_chunk"])
            x, y = np.meshgrid(np.arange(width), np.arange(start, end))
            geometry = model.pixels_to_surface(x, y)
            valid = geometry["visible"] & (geometry["mu"] >= parameters["min_cosine"])
            finite = np.isfinite(image[start:end]) & (image[start:end] > 0)
            invalid += int((valid & ~finite).sum())
            outside += int((~geometry["visible"]).sum())
            valid &= finite
            cosines.append(geometry["mu"][valid])
            values.append(image[start:end][valid])
        mu = np.concatenate(cosines)
        data = np.concatenate(values)
        edges = np.linspace(parameters["min_cosine"], 1.0, parameters["profile_bins"] + 1)
        median = binned_statistic(mu, data, statistic="median", bins=edges).statistic
        mean_mu = binned_statistic(mu, mu, statistic="mean", bins=edges).statistic
        counts = np.histogram(mu, bins=edges)[0]
        lower = binned_statistic(mu, data, statistic=lambda a: np.quantile(a, 0.16), bins=edges).statistic
        upper = binned_statistic(mu, data, statistic=lambda a: np.quantile(a, 0.84), bins=edges).statistic
        if not np.isfinite(median).all() or np.any(median <= 0) or np.any(counts == 0):
            raise ValueError("solar radial profile has unsupported or empty bins")
        table = np.column_stack([mean_mu, median, lower, upper, counts])
        temporary = path.with_suffix(".tmp")
        np.savetxt(temporary, table, delimiter=",", header="mean_mu,median_dn_s,p16_dn_s,p84_dn_s,source_pixels", comments="")
        temporary.replace(path)
        retained = {
            "sha256": sha256(path),
            "source_sha256": digest,
            "created_utc": utc(),
            "source_shape": list(image.shape),
            "accepted_pixels": len(data),
            "invalid_on_disk_pixels": invalid,
            "off_disk_pixels": outside,
            "profile": "radial median of positive finite continuum samples; percentile range describes observed spatial scatter, not calibration uncertainty",
            "parameters": parameters,
        }
        atomic_json(sidecar, retained)
    print(f"Solar profile complete path={path} accepted_pixels={len(data)} invalid_on_disk_pixels={invalid}", flush=True)
    return table, retained


def main(args):
    started = time.perf_counter()
    source = json.loads(args.manifest.read_text())
    if source["status"] != "complete":
        raise ValueError("solar observations must finish downloading before processing")
    records = [row for row in source["records"] if row["accepted"]]
    for record in tqdm(records, desc="Original solar source identity"):
        if sha256(record["source"]["path"]) != record["source"]["sha256"]:
            raise ValueError(f"original solar source changed: {record['source']['path']}")
    parameters = {
        "row_chunk": knob("OBS_SOLAR_MAP_ROW_CHUNK", 64),
        "profile_bins": knob("OBS_SOLAR_PROFILE_BINS", 256),
        "min_cosine": knob("OBS_SOLAR_MAP_MIN_COSINE", 0.2),
        "pixels_per_source_pixel": knob("OBS_SOLAR_MAP_SAMPLING_FACTOR", 1.0),
    }
    if parameters["pixels_per_source_pixel"] < 1 or parameters["row_chunk"] < 1 or parameters["profile_bins"] < 2 or not 0 < parameters["min_cosine"] < 1:
        raise ValueError("invalid solar sampling parameters")
    identity = {
        "manifest_sha256": sha256(args.manifest),
        "script_sha256": sha256(__file__),
        "projection_sha256": sha256(study / "src/observatory/solar_observations.py"),
        "parameters": parameters,
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "OpenEXR", "scipy", "astropy")},
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = args.attempt / "outputs/solar/surface" / key
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.json"
    lock = (directory / "processing.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("another process owns this solar surface identity")
    if manifest.is_file():
        retained = json.loads(manifest.read_text())
        if retained["status"] == "complete":
            for artifact in retained["artifacts"]:
                if sha256(directory / artifact["path"]) != artifact["sha256"]:
                    raise ValueError("solar surface cache failed checksum verification")
            print(f"Solar surface cache hit path={manifest} retrieved_at={retained['created_utc']} age_s={time.time() - manifest.stat().st_mtime}", flush=True)
            atomic_json(args.attempt / "outputs/solar/surface/latest.json", {"directory": str(directory), "manifest_sha256": sha256(manifest)})
            return
    print(f"Solar surface cache miss key={key} directory={directory} source_manifest={args.manifest}", flush=True)
    profiles_dir = directory / "profiles"
    profiles_dir.mkdir(exist_ok=True)
    profiles = [radial_profile(record, profiles_dir, parameters) for record in tqdm(records, desc="Solar radial profiles")]
    models = [SolarObservation(record["metadata"]) for record in records]
    source_sampling = max(
        float(row["metadata"]["RSUN_OBS"]) / min(abs(float(row["metadata"]["CDELT1"])), abs(float(row["metadata"]["CDELT2"]))) for row in records
    )
    height = int(np.ceil(np.pi * source_sampling * parameters["pixels_per_source_pixel"]))
    width = 2 * height
    shape = (height, width)
    arrays = {}
    progress_path = directory / "progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.is_file() else None
    resume = bool(progress and all((directory / (name + ".npy.tmp")).is_file() for name in ("contrast", "source_index", "source_cosine")))
    for name, dtype in [("contrast", "float32"), ("source_index", "int16"), ("source_cosine", "float32")]:
        arrays[name] = np.lib.format.open_memmap(directory / (name + ".npy.tmp"), mode="r+" if resume else "w+", dtype=dtype, shape=shape)
        if arrays[name].shape != shape:
            raise ValueError("solar checkpoint has a different shape")
    images = []
    for record in records:
        with fits.open(record["source"]["path"]) as hdus:
            images.append(hdus[1].data.astype(np.float32))
    longitudes = (np.arange(width) + 0.5) * 2 * np.pi / width
    observer_axes = np.stack([model.radial for model in models])
    distances = np.array([model.distance for model in models])
    radii = np.array([model.radius for model in models])
    covered = progress["covered_pixels"] if resume else 0
    areas = progress["covered_area_sum"] if resume else 0.0
    total_area = progress["total_area_sum"] if resume else 0.0
    contributors = np.asarray(progress["contributors"], dtype=np.int64) if resume else np.zeros(len(records), dtype=np.int64)
    first = progress["rows_complete"] if resume else 0
    print(f"Solar map checkpoint mode={'resume' if resume else 'new'} row={first} shape={shape}", flush=True)
    for start in tqdm(range(first, height, parameters["row_chunk"]), desc="Source resolution solar map"):
        end = min(height, start + parameters["row_chunk"])
        latitudes = np.pi / 2 - (np.arange(start, end) + 0.5) * np.pi / height
        unit = SolarObservation.directions(longitudes[None, :], latitudes[:, None])
        flat = unit.reshape(-1, 3)
        projection = flat @ observer_axes.T
        cosine = (projection * distances - radii) / np.sqrt(distances**2 + radii**2 - 2 * projection * distances * radii)
        choice = cosine.argmax(axis=1)
        best = cosine[np.arange(len(flat)), choice]
        eligible = best >= parameters["min_cosine"]
        contrast = np.full(len(flat), np.nan, dtype=np.float32)
        index = np.full(len(flat), -1, dtype=np.int16)
        for number, model in enumerate(models):
            selected = np.flatnonzero(eligible & (choice == number))
            if not len(selected):
                continue
            x, y, mu = model.surface_to_pixels(flat[selected])
            sample = map_coordinates(images[number], [y, x], order=1, mode="constant", cval=np.nan, prefilter=False)
            profile = profiles[number][0]
            baseline = np.interp(mu, profile[:, 0], profile[:, 1])
            valid = np.isfinite(sample) & (sample > 0)
            target = selected[valid]
            contrast[target] = sample[valid] / baseline[valid]
            index[target] = number
            contributors[number] += len(target)
        slab = contrast.reshape(end - start, width)
        valid = np.isfinite(slab)
        weights = np.cos(latitudes)[:, None]
        covered += int(valid.sum())
        areas += float((valid * weights).sum())
        total_area += float(weights.sum() * width)
        arrays["contrast"][start:end] = slab
        arrays["source_index"][start:end] = index.reshape(end - start, width)
        arrays["source_cosine"][start:end] = np.where(index >= 0, best, np.nan).reshape(end - start, width)
        for array in arrays.values():
            array.flush()
        atomic_json(
            progress_path,
            {
                "utc": utc(),
                "rows_complete": end,
                "rows_total": height,
                "covered_pixels": covered,
                "covered_area_sum": areas,
                "total_area_sum": total_area,
                "contributors": contributors.tolist(),
                "elapsed_s": time.perf_counter() - started,
            },
        )
        print(f"Solar map progress rows={end}/{height} covered_pixels={covered} elapsed_s={time.perf_counter() - started:.3f}", flush=True)
    arrays.clear()
    for name in ("contrast", "source_index", "source_cosine"):
        (directory / (name + ".npy.tmp")).replace(directory / (name + ".npy"))
    contrast = np.load(directory / "contrast.npy", mmap_mode="r")
    valid = np.isfinite(contrast)
    texture = directory / "continuum_contrast.exr"
    temporary = texture.with_suffix(".exr.tmp")
    OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION}, {"R": np.where(valid, contrast, 1.0).astype(np.float32), "A": valid.astype(np.float32)}).write(
        str(temporary)
    )
    temporary.replace(texture)
    record_path = directory / "observation_index.csv"
    with record_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "observation_utc", "source_sha256", "selected_texels"])
        writer.writeheader()
        for number, record in enumerate(records):
            writer.writerow(
                {
                    "index": number,
                    "observation_utc": record["metadata"]["DATE-OBS"],
                    "source_sha256": record["source"]["sha256"],
                    "selected_texels": int(contributors[number]),
                }
            )
    artifacts = [
        {"path": str(path.relative_to(directory)), "bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name not in ("manifest.json", "progress.json", "processing.lock")
    ]
    result = {
        "status": "complete",
        "created_utc": utc(),
        "identity": identity,
        "source_manifest": str(args.manifest),
        "shape": list(shape),
        "source_central_pixels_per_radian": source_sampling,
        "covered_pixels": covered,
        "covered_area_fraction": areas / total_area,
        "elapsed_s": time.perf_counter() - started,
        "coordinates": "IAU solar body-fixed east-positive Carrington longitude; first image row north, first column longitude half a texel east of zero; source apparent longitudes use their observation-time light-travel convention",
        "selection": "maximum source emission-angle cosine per texel, retaining only positive finite bilinear samples; rejected or unseen pixels remain NaN with source index -1",
        "radiometry": "HMI near-6173 Angstrom relative continuum divided by each observation radial median; neither broadband radiance nor a prediction of activity at simulation time",
        "missing_rendering": "EXR alpha zero with neutral contrast one; scientific arrays preserve missing values and no surface features are invented",
        "time": "multi-date reference mosaic; per-texel source index resolves to its observation date",
        "artifacts": artifacts,
    }
    atomic_json(manifest, result)
    atomic_json(args.attempt / "outputs/solar/surface/latest.json", {"directory": str(directory), "manifest_sha256": sha256(manifest)})
    print(
        f"Solar surface complete shape={shape} covered_area_fraction={result['covered_area_fraction']} elapsed_s={result['elapsed_s']} manifest={manifest}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("--candidate-stage", type=Path)
    parser.add_argument("--candidate-output", type=Path)
    args = parser.parse_args()
    if args.candidate_stage or args.candidate_output:
        if not args.candidate_stage or not args.candidate_output or args.manifest:
            parser.error("candidate preparation requires both candidate paths and uses existing retained observations")
        from observatory.solar import prepare_appearance

        prepare_appearance(args.attempt, args.candidate_stage, args.candidate_output)
    elif args.manifest:
        main(args)
    else:
        parser.error("provide an original observation manifest or both candidate paths")
