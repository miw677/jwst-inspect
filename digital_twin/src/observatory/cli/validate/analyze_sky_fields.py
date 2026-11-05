"""Compare native field centroids and integrated radiance against ERFA and catalog flux."""

import argparse
import csv
import json
import os
import sys
import uuid
from pathlib import Path

import numpy as np
import OpenEXR
from scipy.spatial import cKDTree

from observatory.layout import package_root

study = package_root()
from observatory.astrometry import geometric_directions
from observatory.colorimetry import Colorimetry
from observatory.common import atomic_json, knob, sha256

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_background_transfer import native_pixels


def validate_manifest(manifest):
    if (
        manifest.get("schema") != "observatory-native-sky-fields-v2"
        or manifest.get("status") != "captures complete"
        or not manifest.get("restored_at")
        or manifest.get("interrupted")
        or manifest.get("physical_snapshot_preserved") is not True
        or manifest.get("restoration_error")
        or manifest.get("primary_error")
    ):
        raise ValueError("sky field capture is incomplete, interrupted or unrestored")
    if not manifest.get("restoration", {}).get("property_specs_verified") or not manifest.get("restoration_readback", {}).get("settings_verified"):
        raise ValueError("sky field restoration is unverified")
    plan = manifest.get("plan", [])
    cases = manifest.get("cases", [])
    keys = ("ra_deg", "dec_deg", "horizontal_fov_deg")
    if not plan or [{key: case[key] for key in keys} for case in cases] != plan or len({tuple(row[key] for key in keys) for row in plan}) != len(plan):
        raise ValueError("sky field matrix is incomplete or duplicated")
    sources = {row["relative"]: row for row in manifest["sources"]}
    required = (
        "src/observatory/native/native_sky_fields.py",
        "src/observatory/cli/validate/analyze_sky_fields.py",
        "src/observatory/cli/validate/analyze_background_transfer.py",
        "src/observatory/calibration_state.py",
        "src/observatory/hdr_capture.py",
        "src/observatory/astrometry.py",
        "src/observatory/colorimetry.py",
        "config/observatory/radiometry.json",
    )
    if any(name not in sources for name in required):
        raise ValueError("sky field executed source contract is incomplete")
    for row in sources.values():
        if sha256(row["path"]) != row["sha256"]:
            raise ValueError(f"sky field retained source changed: {row['path']}")
    if sha256(__file__) != sources["src/observatory/cli/validate/analyze_sky_fields.py"]["sha256"]:
        raise ValueError("sky fields require the exact retained analyzer")
    contract = manifest["catalog_contract"]
    for row in [contract["catalog"], contract["radiometry"], *contract["tiles"]]:
        if sha256(row["path"]) != row["sha256"]:
            raise ValueError(f"sky field catalog source changed: {row['path']}")
    for key, value in manifest["astrometry_parameters"].items():
        if key not in ("OBS_SKY_PARALLAX_MIN_SNR", "OBS_SKY_GAIA_MAX_RUWE") or knob(key, float(value)) != value:
            raise ValueError("sky astrometry controls differ from capture")
    for case in cases:
        applied = case["applied_controls"]
        isolation = case["isolation"]
        readiness = case["readiness"]
        camera = case["camera_contract"]
        if (
            [case["width"], case["height"]] != manifest["resolution"]
            or applied["resolution"] != manifest["resolution"]
            or camera["resolution"] != manifest["resolution"]
        ):
            raise ValueError("sky field resolution changed")
        if (
            applied["world_visibility"] != "invisible"
            or applied["sky_suspended"] is not True
            or not isolation.get("verified")
            or isolation["world_visibility"] != "invisible"
            or isolation["render_product_path"] != applied["render_product_path"]
        ):
            raise ValueError("sky field isolation is unverified")
        sky = case["sky"]
        if sky["catalog_sha256"] != contract["radiometry"]["sha256"] or sky["exposure_gain"] != 1 or sky["sources"] != contract["rows"]:
            raise ValueError("sky field catalog or brightness identity differs")
        if not np.isfinite(case["linear_exposure_scale"]) or case["linear_exposure_scale"] <= 0:
            raise ValueError("sky field exposure is invalid")
        if (
            readiness["rendered_frames_observed"] < readiness["required_frames"]
            or readiness["required_samples"] is not None
            and readiness["actual_accumulated_samples"] != readiness["required_samples"]
        ):
            raise ValueError("sky field accumulation was incomplete")
        observations = case["isolation_observations"]
        phases = [row["phase"] for row in observations]
        if any(phase not in phases for phase in ("settle", "before capture", "capture completed", "writer completed")):
            raise ValueError("sky field lacks capture await observations")
        ready = False
        for row in observations:
            if row["world_visibility"] != "invisible" or row["render_product_path"] != applied["render_product_path"]:
                raise ValueError("sky field isolation changed across an await")
            matched = row["background"] == isolation["background"]
            if row["product_matches"] != matched or (ready or row["phase"] != "settle") and not matched:
                raise ValueError("sky field source changed across an await")
            if (
                readiness["required_samples"] is not None
                and row["phase"] in ("before capture", "capture completed", "writer completed")
                and row["accumulated_samples"] != readiness["required_samples"]
            ):
                raise ValueError("sky field capture accumulation differs")
            ready = ready or matched
    return True


def main(root, directory):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest)
    contract = manifest["catalog_contract"]
    catalog = json.loads(Path(contract["catalog"]["path"]).read_text())
    radiometry_path = Path(contract["radiometry"]["path"])
    radiometry = json.loads(radiometry_path.read_text())
    records = np.concatenate([np.load(row["path"], allow_pickle=False) for row in catalog["tiles"]])
    photometry = np.concatenate([np.load(row["path"], allow_pickle=False) for row in radiometry["tiles"]])
    if not np.array_equal(records["source_id"], photometry["source_id"]) or not np.array_equal(records["catalog"], photometry["catalog"]):
        raise ValueError("validation catalogs have different source ordering")
    for key, value in manifest["astrometry_parameters"].items():
        os.environ[key] = str(value)
    model = Colorimetry(root)
    results = []
    acceptance = manifest["acceptance"]
    half = acceptance["roi_half_px"]
    flux_tol = acceptance["flux_relative_tolerance"]
    centroid_tol = acceptance["centroid_tolerance_px"]
    if (
        half < 0
        or not 0 < acceptance["minimum_stars"] <= acceptance["maximum_stars"]
        or not np.isfinite([flux_tol, centroid_tol]).all()
        or min(flux_tol, centroid_tol) <= 0
    ):
        raise ValueError("sky scientific acceptance controls are invalid")
    output = directory / "analysis" / uuid.uuid4().hex
    output.mkdir(parents=True)
    for index, case in enumerate(manifest["cases"]):
        path = Path(case["path"])
        if sha256(path) != case["sha256"]:
            raise ValueError("captured field changed")
        directions, _ = geometric_directions(records, case["jd_tdb"], case["observer_icrs_m"], radiometry["constants"]["au_m"])
        camera = directions @ np.array(case["icrs_to_camera"]).T
        width, height = case["width"], case["height"]
        tan_x = np.tan(np.deg2rad(case["actual_horizontal_fov_deg"]) / 2)
        tan_y = tan_x * height / width
        pixels = np.column_stack(
            ((camera[:, 0] / (-camera[:, 2] * tan_x) + 1) * width / 2 - 0.5, (1 - camera[:, 1] / (-camera[:, 2] * tan_y)) * height / 2 - 0.5)
        )
        inside = (camera[:, 2] < 0) & np.all(pixels > half + 1, axis=1) & np.all(pixels < np.array([width, height]) - half - 2, axis=1)
        candidates = np.flatnonzero(inside)
        neighbors = (
            (camera[:, 2] < 0)
            & np.isfinite(pixels).all(axis=1)
            & np.all(pixels > -2 * (half + 1), axis=1)
            & np.all(pixels < np.array([width, height]) + 2 * (half + 1), axis=1)
        )
        distances = cKDTree(pixels[neighbors]).query(pixels[candidates], k=2)[0][:, 1]
        isolated = candidates[distances > 2 * (half + 1)]
        selected = isolated[np.argsort(photometry["xyz_lux"][isolated, 1])[::-1]][: acceptance["maximum_stars"]]
        if len(selected) < acceptance["minimum_stars"]:
            raise ValueError("field lacks enough isolated sources for the configured validation")
        with OpenEXR.File(str(path)) as exr:
            channels = exr.channels()
            file_pixels = np.asarray(channels["RGBA" if "RGBA" in channels else "RGB"].pixels)
        native = native_pixels(case, width, height)
        if file_pixels.shape != native.shape or not np.array_equal(file_pixels, native.astype(file_pixels.dtype)):
            raise ValueError("sky EXR differs from paired native callback beyond dtype conversion")
        actual = native[:, :, :3].astype(np.float64)
        if sha256(case["input_radiance"]) != case["input_sha256"]:
            raise ValueError("input sky radiance changed")
        with np.load(case["input_radiance"], allow_pickle=False) as source:
            raster = source["rgba"][:, :, :3].astype(np.float64)
        if raster.shape != actual.shape or not np.isfinite(raster).all():
            raise ValueError("input sky raster dimensions or radiance are invalid")
        if actual.shape != (height, width, 3):
            raise ValueError("native capture dimensions differ from recorded viewport")
        edges_x = np.linspace(-tan_x, tan_x, width + 1)
        edges_y = np.linspace(-tan_y, tan_y, height + 1)
        xx, yy = np.meshgrid(edges_x, edges_y)
        corner = np.arctan2(xx * yy, np.sqrt(1 + xx * xx + yy * yy))
        solid = corner[1:, 1:] - corner[1:, :-1] - corner[:-1, 1:] + corner[:-1, :-1]
        rows = []
        for i in selected:
            x, y = np.rint(pixels[i]).astype(int)
            ys = slice(y - half, y + half + 1)
            xs = slice(x - half, x + half + 1)
            energy = actual[ys, xs] * solid[ys, xs, None] / case["linear_exposure_scale"]
            rgb = energy.sum(axis=(0, 1))
            y_energy = energy @ model.rgb_to_xyz[1]
            yy, xx = np.mgrid[y - half : y + half + 1, x - half : x + half + 1]
            if y_energy.sum() <= 0:
                centroid = np.array([np.nan, np.nan])
            else:
                centroid = np.array([(xx * y_energy).sum(), (yy * y_energy).sum()]) / y_energy.sum()
            expected = photometry["rgb_lux"][i]
            relative = float(np.linalg.norm(rgb - expected) / np.linalg.norm(expected))
            offset = float(np.linalg.norm(centroid - pixels[i]))
            rows.append(
                {
                    "catalog": int(records["catalog"][i]),
                    "source_id": int(records["source_id"][i]),
                    "method": int(photometry["method"][i]),
                    "expected_x": float(pixels[i, 0]),
                    "expected_y": float(pixels[i, 1]),
                    "observed_x": float(centroid[0]),
                    "observed_y": float(centroid[1]),
                    "centroid_error_px": offset,
                    "flux_relative_error": relative,
                    "passed": bool(np.isfinite(offset) and offset <= centroid_tol and relative <= flux_tol),
                }
            )
            if raster is not None:
                input_energy = raster[ys, xs] * solid[ys, xs, None] / case["linear_exposure_scale"]
                input_rgb = input_energy.sum(axis=(0, 1))
                input_y = input_energy @ model.rgb_to_xyz[1]
                input_center = np.array([(xx * input_y).sum(), (yy * input_y).sum()]) / input_y.sum()
                rows[-1].update(
                    input_flux_relative_error=float(np.linalg.norm(input_rgb - expected) / np.linalg.norm(expected)),
                    input_centroid_error_px=float(np.linalg.norm(input_center - pixels[i])),
                    renderer_flux_relative_error=float(np.linalg.norm(rgb - input_rgb) / np.linalg.norm(input_rgb)),
                )
        data_path = output / f"{index:03d}_stars.csv"
        temporary = data_path.with_suffix(".tmp.csv")
        with temporary.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(data_path)
        results.append(
            {
                "case": case["path"],
                "stars_csv": str(data_path),
                "sha256": sha256(data_path),
                "stars": len(rows),
                "passed": all(row["passed"] for row in rows),
                "max_centroid_error_px": max(row["centroid_error_px"] if np.isfinite(row["centroid_error_px"]) else float(width) for row in rows),
                "max_flux_relative_error": max(row["flux_relative_error"] for row in rows),
            }
        )
        print(f"Sky field measured case={index} stars={len(rows)} passed={results[-1]['passed']} evidence={data_path}", flush=True)
    result = {
        "status": "pass" if all(row["passed"] for row in results) else "fail",
        "cases": results,
        "centroid_tolerance_px": centroid_tol,
        "flux_relative_tolerance": flux_tol,
        "catalog_sha256": contract["catalog"]["sha256"],
        "capture_manifest_sha256": sha256(manifest_path),
        "native_buffer_measurement": True,
        "paired_file_precision": [case["native_capture"]["file"]["dtype"] for case in manifest["cases"]],
        "radiometry_sha256": sha256(radiometry_path),
        "validation": "ERFA projected source directions and catalog RGB integrated with exact pixel solid angles; selection is the brightest isolated sources within each complete rendered field",
        "limitations": "same catalog input, independent projection implementation; occultation, extended objects, sensor PSF and observer-dependent apparent directions are separate gates",
    }
    result["analyzer_sha256"] = sha256(__file__)
    atomic_json(output / "result.json", result)
    print(f"Native sky field analysis status={result['status']} evidence={output}/result.json", flush=True)
    if result["status"] != "pass":
        raise ValueError(f"native sky field acceptance failed; inspect {output}/result.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    main(args.attempt, args.directory)
