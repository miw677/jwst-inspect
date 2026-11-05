"""Measure finite-emitter irradiance accuracy and Monte Carlo convergence separately."""

import argparse
import json
from pathlib import Path

import numpy as np
import OpenEXR

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, knob, sha256
from observatory.solar import analyze_camera_probe

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
args = parser.parse_args()
manifest = json.loads((args.directory / "manifest.json").read_text())
rows = []
if manifest.get("schema") == "observatory-solar-camera-probe-v1":
    result = analyze_camera_probe(args.directory)
    atomic_json(args.directory / "analysis.json", result)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["energy_and_occultation_status"] == "passed" else 1)
if (args.directory / "interruption.json").is_file():
    raise ValueError("irradiance calibration was interrupted; inspect the retained interruption record")
if manifest["status"] != "captures complete":
    raise ValueError("irradiance captures are incomplete")
for capture in manifest["captures"]:
    if sha256(capture["path"]) != capture["sha256"]:
        raise ValueError("irradiance capture changed")
    with OpenEXR.File(capture["path"]) as f:
        rgb = f.channels()["RGBA"].pixels[:, :, :3].astype(float)
    height, width = rgb.shape[:2]
    fraction = knob("OBS_SOLAR_IRRADIANCE_REGION", 0.4)
    y0, y1 = int(height * (1 - fraction) / 2), int(height * (1 + fraction) / 2)
    x0, x1 = int(width * (1 - fraction) / 2), int(width * (1 + fraction) / 2)
    measured = rgb[y0:y1, x0:x1] @ np.asarray(capture["luminance_weights"])
    expected = capture["expected_center_illuminance_lux"] * capture["reflectance"] / np.pi * capture["linear_exposure_scale"]
    ratio = measured / expected
    blocks = knob("OBS_SOLAR_IRRADIANCE_BLOCK_GRID", 16)
    means = np.array([column.mean() for row in np.array_split(ratio, blocks, axis=0) for column in np.array_split(row, blocks, axis=1)])
    error = float(abs(ratio.mean() - 1))
    stderr = float(means.std(ddof=1) / np.sqrt(len(means)))
    tolerance = knob("OBS_SOLAR_IRRADIANCE_MEAN_REL_TOL", 0.03)
    confidence = knob("OBS_SOLAR_IRRADIANCE_CONFIDENCE_SIGMAS", 3.0)
    pixel_rms = float(np.sqrt(np.mean((ratio - 1) ** 2)))
    noise_tolerance = knob("OBS_SOLAR_IRRADIANCE_PIXEL_RMS_TOL", 0.1)
    row = {
        "distance_m": capture["distance_m"],
        "limb_coefficient": capture["model"]["limb_coefficient"],
        "emitter": capture.get("emitter", "custom"),
        "expected_exposed_luminance": expected,
        "measured_mean": float(measured.mean()),
        "mean_relative_error": error,
        "block_standard_error": stderr,
        "mean_error_bound": error + confidence * stderr,
        "mean_relative_tolerance": tolerance,
        "pixel_relative_rms": pixel_rms,
        "pixel_rms_tolerance": noise_tolerance,
        "zero_fraction": float(np.mean(measured == 0)),
        "passed": error + confidence * stderr <= tolerance and pixel_rms <= noise_tolerance,
        "capture": capture["path"],
    }
    rows.append(row)
result = {
    "status": "passed" if rows and all(row["passed"] for row in rows) else "failed",
    "cases": rows,
    "manifest_sha256": sha256(args.directory / "manifest.json"),
    "scope": "mean irradiance with spatial-block uncertainty and independent per-pixel convergence; unclipped native HDR from a Lambertian test target",
}
atomic_json(args.directory / "analysis.json", result)
print(json.dumps(result, indent=2))
if result["status"] != "passed":
    raise SystemExit(1)
