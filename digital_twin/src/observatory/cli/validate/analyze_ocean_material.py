"""Validate float-texture transfer and report the native dielectric-layer response."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import OpenEXR
from scipy.special import erf

from observatory.common import atomic_json, knob, sha256


def legacy_analysis(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] != "captures complete" or (directory / "failure.json").exists():
        raise ValueError("native ocean captures are incomplete or failed")
    captures = manifest["captures"]
    groups = {}
    for capture in captures:
        key = (capture["sample"]["block"]["path"], capture["sample"]["flat_index"])
        groups.setdefault(key, []).append(capture["mode"])
    if not groups or any(modes != ["constant", "texture", "dielectric"] for modes in groups.values()):
        raise ValueError("ocean validation requires complete ordered constant, texture and dielectric cases per source sample")
    rows = []
    previous = {}
    tolerance = knob("OBS_OCEAN_NATIVE_REL_TOL", 0.03)
    for capture in captures:
        if sha256(capture["path"]) != capture["sha256"] or sha256(capture["texture"]) != capture["texture_sha256"]:
            raise ValueError("native ocean calibration artifact changed")
        with OpenEXR.File(capture["path"]) as image:
            rgb = image.channels()["RGBA"].pixels[..., :3].astype(float)
        height, width = rgb.shape[:2]
        fraction = knob("OBS_OCEAN_NATIVE_CENTER_FRACTION", 0.25)
        region = rgb[int(height * (1 - fraction) / 2) : int(height * (1 + fraction) / 2), int(width * (1 - fraction) / 2) : int(width * (1 + fraction) / 2)]
        expected = np.asarray(capture["expected_lambert_rgb_cd_m2"]) * capture["exposure_scale"]
        measured = region.mean(axis=(0, 1))
        key = (capture["sample"]["block"]["path"], capture["sample"]["flat_index"])
        grid = knob("OBS_OCEAN_NATIVE_BLOCK_GRID", 8)
        block_means = np.array([column.mean(axis=(0, 1)) for row in np.array_split(region, grid, axis=0) for column in np.array_split(row, grid, axis=1)])
        error = abs(measured - expected) / np.maximum(expected, np.finfo(float).tiny)
        stderr = block_means.std(axis=0, ddof=1) / np.sqrt(len(block_means)) / np.maximum(expected, np.finfo(float).tiny)
        if capture["mode"] == "constant":
            previous[key] = measured
        comparison = measured / previous[key]
        gate = capture["mode"] != "dielectric"
        passed = bool(np.all(error + knob("OBS_OCEAN_NATIVE_CONFIDENCE_SIGMAS", 3.0) * stderr <= tolerance)) if gate else None
        rows.append(
            {
                "capture": capture["path"],
                "mode": capture["mode"],
                "expected_exposed_lambert_rgb": expected.tolist(),
                "measured_rgb": measured.tolist(),
                "relative_error": error.tolist(),
                "relative_block_standard_error": stderr.tolist(),
                "ratio_to_constant_material": comparison.tolist(),
                "acceptance_applies": gate,
                "passed": passed,
                "interpretation": "dielectric-layer attenuation and glint measurement; not compared to a Lambertian physical model"
                if not gate
                else "source-linked RGB and float-texture transfer",
            }
        )
    result = {
        "status": "passed" if all(row["passed"] for row in rows if row["acceptance_applies"]) else "failed",
        "cases": rows,
        "relative_tolerance": tolerance,
        "manifest_sha256": sha256(directory / "manifest.json"),
        "scope": "native diffuse radiometry and floating-point texture transfer; dielectric response reported separately, full ocean BRDF and atmospheric transfer remain unvalidated",
    }
    atomic_json(directory / "analysis.json", result)
    print(f"Ocean material analysis status={result['status']} cases={len(rows)} path={directory / 'analysis.json'}", flush=True)
    if result["status"] != "passed":
        raise SystemExit(1)


def interface_reflectance(mu, index):
    transmitted = np.sqrt(index * index - 1 + mu * mu)
    return 0.5 * (((mu - transmitted) / (mu + transmitted)) ** 2 + ((index * index * mu - transmitted) / (index * index * mu + transmitted)) ** 2)


def independent_brdf(incident, outgoing, normal, alpha, rho, index, surface):
    ci = np.sum(incident * normal, axis=-1)
    co = np.sum(outgoing * normal, axis=-1)
    diffuse = np.broadcast_to(np.asarray(rho) / np.pi, (*ci.shape, 3)).copy()
    if not surface:
        return np.where(((ci > 0) & (co > 0))[..., None], diffuse, 0.0)
    half = incident + outgoing
    half /= np.linalg.norm(half, axis=-1, keepdims=True)
    ch = np.sum(half * normal, axis=-1)
    slope2 = np.maximum(0, 1 / (ch * ch) - 1)
    density = np.exp(-slope2 / (alpha * alpha)) / (np.pi * alpha * alpha * ch**4)

    def masking(mu):
        a = mu / (alpha * np.sqrt(np.maximum(1 - mu * mu, np.finfo(float).tiny)))
        with np.errstate(over="ignore"):
            return 1 / (0.5 * (1 + erf(a) + np.exp(-a * a) / (a * np.sqrt(np.pi))))

    reflected = interface_reflectance(np.sum(incident * half, axis=-1), index) * density * masking(ci) * masking(co) / (4 * ci * co)
    base = np.clip(np.asarray(rho) / (1 - interface_reflectance(np.array(1.0), index)), 0, 1) / np.pi
    value = reflected[..., None] + (1 - np.maximum(interface_reflectance(ci, index), interface_reflectance(co, index)))[..., None] * base
    return np.where(((ci > 0) & (co > 0))[..., None], value, 0.0)


def disk_radiance(points, outgoing, normal, capture, radial, azimuth):
    light = capture["light"]
    vector = np.asarray(light["center_m"]) - points
    distance = np.linalg.norm(vector, axis=-1)
    axis = vector / distance[..., None]
    cosine = np.sqrt(1 - (light["radius_m"] / distance) ** 2)
    transverse = np.cross(axis, np.eye(3)[np.argmin(abs(axis), axis=-1)])
    transverse /= np.linalg.norm(transverse, axis=-1, keepdims=True)
    other = np.cross(axis, transverse)
    nodes, weights = np.polynomial.legendre.leggauss(radial)
    result = np.zeros((*distance.shape, 3))
    rho = capture["sample"]["reflectance"]
    alpha = capture["sample"]["alpha"]
    index = capture["ior"]
    surface = capture["mode"] in ("mdl_uniform", "mdl_global")
    for node, weight in zip(nodes, weights, strict=False):
        mu = cosine + (node + 1) * (1 - cosine) / 2
        sine = np.sqrt(1 - mu * mu)
        for phi in np.arange(azimuth) * 2 * np.pi / azimuth:
            incoming = axis * mu[..., None] + (transverse * np.cos(phi) + other * np.sin(phi)) * sine[..., None]
            brdf = independent_brdf(incoming, outgoing, normal, alpha, rho, index, surface)
            result += brdf * np.maximum(0, np.sum(incoming * normal, axis=-1))[..., None] * (weight * (1 - cosine) / 2 * 2 * np.pi / azimuth)[..., None]
    luminance = light["illuminance_lux"] * light["reference_distance_m"] ** 2 / (np.pi * light["radius_m"] ** 2)
    return result * luminance * np.asarray(light["color"]) * capture["exposure_scale"]


def plate_rays(capture, shape, fraction):
    height, width = shape
    camera = capture["camera"]
    x0, x1 = int(width * (1 - fraction) / 2), int(width * (1 + fraction) / 2)
    y0, y1 = int(height * (1 - fraction) / 2), int(height * (1 + fraction) / 2)
    x, y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    focal = camera["focal_length"] / camera["horizontal_aperture"] * width
    rays = np.stack(((x - width / 2) / focal, -(y - height / 2) / focal, -np.ones_like(x)), axis=-1) @ np.asarray(camera["rotation"]).T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    eye = np.asarray(camera["eye_m"])
    center = np.asarray(capture["plate"]["center_m"])
    normal = np.asarray(capture["plate"]["normal"])
    distance = np.dot(center - eye, normal) / np.sum(rays * normal, axis=-1)
    points = eye + distance[..., None] * rays
    local = points - center
    half = capture["plate"]["half_width_m"]
    valid = (distance > 0) & (abs(local[..., 0]) < half) & (abs(local[..., 2]) < half)
    return (slice(y0, y1), slice(x0, x1)), points, -rays, normal, valid


def plate_reference(capture, shape, contract):
    region, points, outgoing, normal, valid = plate_rays(capture, shape, contract["center_fraction"])
    if not valid.any():
        raise ValueError("ocean diagnostic region has no forward finite-plate intersections")
    expected = np.full((*valid.shape, 3), np.nan)
    expected[valid] = disk_radiance(points[valid], outgoing[valid], normal, capture, contract["disk_radial"], contract["disk_azimuth"])
    if not np.isfinite(expected[valid]).all() or np.any(expected[valid] <= 0):
        raise ValueError("ocean diagnostic model has nonphysical radiance on the finite plate")
    refinement = np.zeros_like(valid)
    stride = contract["convergence_stride"]
    refinement[::stride, ::stride] = valid[::stride, ::stride]
    if not refinement.any():
        raise ValueError("quadrature check misses finite-plate geometry; decrease the convergence stride")
    refined = disk_radiance(points[refinement], outgoing[refinement], normal, capture, contract["disk_radial"] * 2, contract["disk_azimuth"] * 2)
    if not np.isfinite(refined).all() or np.any(refined <= 0):
        raise ValueError("refined ocean diagnostic model has nonphysical radiance on the finite plate")
    quadrature = float(np.max(abs(refined - expected[refinement]) / refined))
    return region, valid, expected, quadrature


def validate_isolation(manifest):
    cleanup = manifest.get("restoration_readback", {})
    if (
        cleanup.get("property_specs_verified") is not True
        or cleanup.get("settings_verified") is not True
        or cleanup.get("product", {}).get("verified") is not True
    ):
        raise ValueError("ocean diagnostic restoration is unverified")
    hidden = manifest.get("hidden_branches")
    initial = manifest.get("initial_illumination", {})
    if hidden is None or initial.get("primary_visibility") is not False:
        raise ValueError("ocean source or isolation configuration is unverified")
    for capture in manifest["captures"]:
        applied = capture.get("applied_controls", {})
        expected = dict.fromkeys(hidden, "invisible")
        light = capture.get("illumination", {})
        observations = capture.get("isolation_observations", [])
        if (
            applied.get("sky_suspended") is not True
            or applied.get("hidden_visibility") != expected
            or applied.get("resolution") != capture["camera"]["resolution"]
        ):
            raise ValueError("ocean diagnostic foreground isolation is unverified")
        if (
            light.get("primary_visibility") is not False
            or light.get("light_visibility") == "invisible"
            or light.get("surface_visibility") not in (None, "invisible")
            or light.get("light_attributes") != initial.get("light_attributes")
            or light.get("surface_materials") != initial.get("surface_materials")
        ):
            raise ValueError("ocean diagnostic changed its calibrated solar source")
        required = {"settle", "before capture", "capture completed", "writer completed"}
        if not observations or not required.issubset({row["phase"] for row in observations}) or observations[-1]["phase"] != "writer completed":
            raise ValueError("ocean capture await evidence is incomplete")
        for row in observations:
            if row.get("hidden_visibility") != expected or row.get("background") != capture.get("background") or row.get("illumination_verified") is not True:
                raise ValueError("ocean capture isolation changed across an await")
    return True


def model_analysis(directory, manifest):
    contract = manifest["acceptance"]
    captures = manifest["captures"]
    planned = manifest["planned_cases"]
    if manifest["phase"] != "full" or manifest["status"] != "captures complete" or (directory / "failure.json").exists():
        raise ValueError("full, uninterrupted ocean matrix is required for acceptance")
    if manifest.get("interrupted") or not manifest.get("physical_snapshot_preserved") or not manifest.get("restored_at"):
        raise ValueError("native ocean restoration and physical-state identity are unverified")
    if [row["case"] for row in captures] != planned or not planned:
        raise ValueError("native ocean case matrix is incomplete or reordered")
    if manifest.get("schema") == "observatory-native-ocean-v3":
        validate_isolation(manifest)
    for source in manifest["sources"]:
        if sha256(source["path"]) != source["sha256"]:
            raise ValueError(f"ocean validation source changed: {source['path']}")
    log = manifest.get("native_log_excerpt")
    if log is None or sha256(log["path"]) != log["sha256"]:
        raise ValueError("native compilation log is absent or changed")
    errors = [
        line
        for line in Path(log["path"]).read_text(errors="replace").splitlines()
        if ("[Error]" in line or "error C" in line) and any(token in line.lower() for token in ("mdl", "oceansurface", "material", "shader"))
    ]
    rows = []
    profiles = []
    for capture in captures:
        for item in [capture, *capture["textures"]]:
            if sha256(item["path"]) != item["sha256"]:
                raise ValueError(f"ocean validation artifact changed: {item['path']}")
        with OpenEXR.File(capture["path"]) as image:
            rgb = image.channels()["RGBA"].pixels[..., :3].astype(float)
        region, valid, expected, quadrature = plate_reference(capture, rgb.shape[:2], contract)
        measured = rgb[region]
        if not np.isfinite(measured).all():
            raise ValueError("ocean diagnostic image region contains nonfinite radiance")
        difference = np.zeros_like(measured)
        difference[valid] = (measured[valid] - expected[valid]) / expected[valid]
        grid = contract["block_grid"]
        blocks = []
        for yy in np.array_split(np.arange(valid.shape[0]), grid):
            for xx in np.array_split(np.arange(valid.shape[1]), grid):
                mask = valid[np.ix_(yy, xx)]
                if mask.any():
                    blocks.append(difference[np.ix_(yy, xx)][mask].mean(axis=0))
        bias = difference[valid].mean(axis=0)
        stderr = np.std(blocks, axis=0, ddof=1) / np.sqrt(len(blocks))
        bound = abs(bias) + contract["confidence_sigmas"] * stderr
        rms = np.sqrt(np.mean(difference[valid] ** 2, axis=0))
        for column in np.array_split(np.arange(valid.shape[1]), contract["profile_bins"]):
            mask = valid[:, column]
            if not mask.any():
                continue
            observed = measured[:, column][mask].mean(axis=0)
            reference = expected[:, column][mask].mean(axis=0)
            ratio = observed / reference
            profiles.append(
                {
                    "case": capture["case"],
                    "column": float(column.mean()),
                    "model_rgb": reference.tolist(),
                    "measured_rgb": observed.tolist(),
                    "ratio": ratio.tolist(),
                }
            )
        profile_error = max(float(np.max(abs(np.asarray(row["ratio"]) - 1))) for row in profiles if row["case"] == capture["case"])
        passed = bool(
            np.all(bound <= contract["relative_tolerance"])
            and np.all(rms <= contract["pixel_rms_tolerance"])
            and quadrature <= contract["quadrature_relative_tolerance"]
            and profile_error <= contract["profile_relative_tolerance"]
        )
        rows.append(
            {
                "case": capture["case"],
                "mode": capture["mode"],
                "view_offset_degrees": capture["view_offset_degrees"],
                "sample": capture["sample"]["identifier"],
                "geometry": {
                    "region_pixels": int(valid.size),
                    "finite_plate_pixels": int(valid.sum()),
                    "excluded_background_pixels": int((~valid).sum()),
                    "selection": "positive ray distance and intersection strictly inside the known plate bounds",
                },
                "expected_mean_rgb": expected[valid].mean(axis=0).tolist(),
                "measured_mean_rgb": measured[valid].mean(axis=0).tolist(),
                "signed_relative_bias": bias.tolist(),
                "block_standard_error": stderr.tolist(),
                "mean_error_bound": bound.tolist(),
                "pixel_relative_rms": rms.tolist(),
                "maximum_profile_relative_error": profile_error,
                "quadrature_relative_error": quadrature,
                "passed": passed,
            }
        )
        print(
            f"Ocean model case={capture['case']} passed={passed} mean_error_bound={bound.tolist()} profile_error={profile_error} quadrature_error={quadrature}",
            flush=True,
        )
    profile_path = directory / "glint_profiles.csv"
    temporary = profile_path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "column", *[f"{name}_{channel}" for name in ("model", "measured", "ratio") for channel in ("r", "g", "b")]])
        for row in profiles:
            writer.writerow([row["case"], row["column"], *row["model_rgb"], *row["measured_rgb"], *row["ratio"]])
    temporary.replace(profile_path)
    comparisons = []
    for sample in sorted({row["sample"] for row in rows}):
        selected = {row["mode"]: row for row in rows if row["sample"] == sample and row["view_offset_degrees"] == 0}
        for first, second in [("constant", "mdl_missing"), ("mdl_uniform", "mdl_global")]:
            error = abs(np.asarray(selected[second]["measured_mean_rgb"]) / np.asarray(selected[first]["measured_mean_rgb"]) - 1)
            comparisons.append(
                {
                    "sample": sample,
                    "reference": first,
                    "texture": second,
                    "relative_difference": error.tolist(),
                    "passed": bool(np.all(error <= contract["relative_tolerance"])),
                }
            )
    result = {
        "status": "passed" if rows and all(row["passed"] for row in rows + comparisons) and not errors else "failed",
        "cases": rows,
        "texture_comparisons": comparisons,
        "native_material_errors": errors,
        "acceptance": contract,
        "manifest_sha256": sha256(directory / "manifest.json"),
        "analyzer_sha256": sha256(__file__),
        "profiles": {"path": str(profile_path), "sha256": sha256(profile_path)},
        "scope": "source-linked Lambert-equivalent colour, full-grid texture lookup, isotropic Fresnel/Beckmann shape and uniform finite-solar-disk radiance in the recorded renderer; no directional wave, atmosphere or real ocean BRDF validation",
    }
    atomic_json(directory / "analysis.json", result)
    print(f"Ocean model analysis status={result['status']} cases={len(rows)} result={directory / 'analysis.json'}", flush=True)
    if result["status"] != "passed":
        raise SystemExit(1)


def main(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("schema") in ("observatory-native-ocean-v2", "observatory-native-ocean-v3"):
        model_analysis(directory, manifest)
    else:
        legacy_analysis(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
