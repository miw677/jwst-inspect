"""Check observed solar features against independently projected body-fixed source pixels."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

from observatory.layout import package_root

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import OpenEXR
from scipy.ndimage import gaussian_filter, map_coordinates

study = package_root()
from observatory.common import atomic_json, knob, sha256
from observatory.solar import load_appearance, solar_surface_depth_metrics, surface_probe_directions


def report_metric_values(record):
    """Retain undefined statistical values as null and explicitly fail their report."""
    undefined = []

    def convert(value, path=""):
        if isinstance(value, dict):
            return {key: convert(item, path + "/" + str(key)) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item, path + "/" + str(index)) for index, item in enumerate(value)]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            undefined.append({"path": path, "value": str(value), "reason": "non-finite statistical metric; no pixels removed or replacement estimate applied"})
            return None
        return value

    result = convert(record)
    if undefined:
        result.update(passed=False, metric_status="undefined", undefined_metrics=undefined)
    return result


def surface_scientific_capture(capture):
    """Read hash-bound persistent scientific depth and check the held HDR camera."""
    receipt = capture["scientific"]
    directory = Path(receipt["directory"])
    manifest_path = Path(receipt["manifest"])
    if manifest_path != directory / "manifest.json" or sha256(manifest_path) != receipt["manifest_sha256"]:
        raise ValueError("solar scientific manifest differs")
    manifest = json.loads(manifest_path.read_text())
    files = {Path(item["path"]).name: item for item in manifest["files"]}
    if len(files) != len(manifest["files"]) or not {"replicator.json", "state.json"} <= set(files):
        raise ValueError("solar scientific manifest is incomplete or duplicated")
    for name, item in files.items():
        path = Path(item["path"])
        if path.parent != directory or path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError("solar scientific artifact changed")

    def restore(value):
        if isinstance(value, dict):
            if "array_file" in value:
                name = value["array_file"]
                if name not in files:
                    raise ValueError("solar scientific array is not manifested")
                data = np.load(directory / name, allow_pickle=False)
                if list(data.shape) != value["shape"] or str(data.dtype) != value["dtype"]:
                    raise ValueError("solar scientific array metadata differs")
                return data
            return {k: restore(v) for k, v in value.items()}
        if isinstance(value, list):
            return [restore(v) for v in value]
        return value

    payload = restore(json.loads((directory / "replicator.json").read_text()))
    state = json.loads((directory / "state.json").read_text())
    camera = state["camera"]
    entries = payload["annotators"]["distance_to_camera"]
    if len(entries) != 1:
        raise ValueError("solar depth requires one persistent render product")
    depth = next(iter(entries.values()))["data"]
    width, height = camera["resolution"]
    rotation = camera.get("camera_to_eclipj2000", camera.get("body_to_eclipj2000"))
    tolerance = knob("OBS_CAPTURE_CALIBRATION_RTOL", 1e-6)
    if (
        depth.shape != (height, width)
        or list(capture["native_hdr"]["shape"][:2]) != [height, width]
        or not np.allclose(camera["eye_eclipj2000_m"], capture["fixture"]["eye_m"], rtol=0, atol=tolerance)
        or not np.allclose(rotation, capture["camera_rotation"], rtol=0, atol=tolerance)
    ):
        raise ValueError("solar HDR and scientific camera or resolution differ")
    for source, key in [
        ("horizontal_aperture_usd", "horizontal_aperture"),
        ("vertical_aperture_usd", "vertical_aperture"),
        ("focal_length_usd", "focal_length"),
    ]:
        if not np.isclose(camera[source], capture[key], rtol=tolerance, atol=0):
            raise ValueError("solar scientific camera optics differ")
    values = payload["annotators"].get("CameraParams", {})
    if len(values) != 1:
        raise ValueError("solar scientific CameraParams are missing")
    params = next(iter(values.values()))
    if (
        not np.array_equal(params["renderProductResolution"], camera["resolution"])
        or params["metersPerSceneUnit"] != camera["meters_per_unit"]
        or not np.allclose(
            params["cameraViewTransform"].reshape(4, 4), np.linalg.inv(camera["matrix_stage_units"]), rtol=0, atol=knob("OBS_RECORDING_CAMERA_MATRIX_TOL", 1e-6)
        )
    ):
        raise ValueError("solar depth payload camera calibration differs")
    index = state["body_names"].index("Sun")
    sun = np.asarray(state["snapshot"]["states"][index][:3])
    expected = np.asarray(capture["fixture"]["eye_m"]) + capture["camera_to_sun_m"]
    if (
        not np.allclose(sun, expected, rtol=0, atol=tolerance)
        or state["renderer"]["mode"] != capture["renderer"]
        or state["snapshot"]["et"] != capture["physical_epoch_tdb_s"]
    ):
        raise ValueError("solar depth physical center or renderer differs")
    return depth, {
        "manifest": str(manifest_path),
        "manifest_sha256": receipt["manifest_sha256"],
        "physical_epoch_tdb_s": state["snapshot"]["et"],
        "physical_packet_sha256": hashlib.sha256(
            json.dumps({"snapshot": state["snapshot"], "physical_packet": state["physical_packet"]}, sort_keys=True).encode()
        ).hexdigest(),
        "render_product": state["render_product"],
        "camera_path": camera["path"],
        "synchronization": receipt["synchronization"],
    }


def appearance_captures(directory, manifest):
    if manifest["status"] != "captures complete" or (directory / "failure.json").exists():
        raise ValueError("solar texture captures are incomplete or failed")
    if manifest.get("schema") not in ("observatory-solar-camera-probe-v1", "observatory-solar-surface-probe-v1"):
        return manifest["captures"]
    if not manifest.get("restored_at") or not manifest.get("physical_snapshot_preserved") or manifest.get("restoration_errors"):
        raise ValueError("solar probe appearance requires verified restoration")
    for source in manifest["sources"]:
        if sha256(source["path"]) != source["sha256"]:
            raise ValueError("solar probe appearance source changed")
    candidate = manifest["candidate"]
    if sha256(candidate["path"]) != candidate["sha256"]:
        raise ValueError("solar probe candidate changed")
    appearance = load_appearance(candidate["path"])
    rows = [row for row in manifest["captures"] if row["fixture"]["kind"] == "photosphere" and row["enabled"] is True and not row["fixture"]["occulted"]]
    if manifest["schema"] == "observatory-solar-surface-probe-v1":
        directions = np.asarray(manifest["directions"], dtype=float)
        surface_probe_directions(directions)
        if manifest["renderers"] != ["PathTracing"] or len(rows) != len(directions) or len(manifest["captures"]) != 2 * len(directions):
            raise ValueError("solar surface direction matrix is incomplete")
        expected = {tuple(value) for value in directions}
        actual = {tuple(row["fixture"]["direction"]) for row in rows}
        if actual != expected:
            raise ValueError("solar surface direction matrix differs")
        for direction in expected:
            pair = [row for row in manifest["captures"] if tuple(row["fixture"]["direction"]) == direction]
            if (
                len(pair) != 2
                or {row["fixture"]["occulted"] for row in pair} != {False, True}
                or any(row["fixture"]["kind"] != "photosphere" or row["renderer"] != "PathTracing" or row["enabled"] is not True for row in pair)
            ):
                raise ValueError("solar surface occultation pairs are incomplete")
            for key in (
                "camera_rotation",
                "camera_to_sun_m",
                "horizontal_aperture",
                "vertical_aperture",
                "focal_length",
                "camera_exposure",
                "linear_exposure_scale",
                "renderer_settings",
                "physical_epoch_tdb_s",
            ):
                if pair[0][key] != pair[1][key]:
                    raise ValueError(f"solar surface paired controls differ: {key}")
        for source in manifest["scientific_recorder"]["sources"]:
            if sha256(source["path"]) != source["sha256"]:
                raise ValueError("loaded scientific recorder source changed")
        for method in manifest["scientific_recorder"]["methods"]:
            if sha256(method["code"]) != method["code_sha256"]:
                raise ValueError("loaded scientific recorder code changed")
    elif not rows or len(rows) != len(manifest["renderers"]) or {row["renderer"] for row in rows} != set(manifest["renderers"]):
        raise ValueError("solar probe clear appearance rows are missing or duplicated")
    for row in manifest["captures"] if manifest["schema"] == "observatory-solar-surface-probe-v1" else rows:
        if row["model"]["appearance_identity"] != appearance["identity"] or row["model"]["appearance_manifest_sha256"] != candidate["sha256"]:
            raise ValueError("solar probe appearance identity differs")
        for key, value in appearance["model"].items():
            if row["model"].get(key) != value:
                raise ValueError(f"solar probe appearance model differs: {key}")
    return rows


def capture_pixels(capture, require_native=False):
    path = Path(capture["path"])
    if sha256(path) != capture["sha256"]:
        raise ValueError("native solar image changed")
    with OpenEXR.File(str(path)) as image:
        channels = image.channels()
        stored = np.asarray(channels["RGBA" if "RGBA" in channels else "RGB"].pixels)
    native = capture.get("native_hdr")
    if native is None:
        if require_native:
            raise ValueError("solar appearance lacks paired native HDR")
        return stored[:, :, :3].astype(float), {"measurement": "legacy EXR only", "file_dtype": stored.dtype.str}
    raw = native["raw"]
    npy = native["npy"]
    pixels = np.load(npy["path"], allow_pickle=False)
    data = Path(raw["path"]).read_bytes()
    if (
        sha256(raw["path"]) != raw["sha256"]
        or sha256(npy["path"]) != npy["sha256"]
        or len(data) != native["buffer_size"]
        or pixels.shape != tuple(native["shape"])
        or pixels.dtype.str != native["dtype"]
        or pixels.tobytes() != data
    ):
        raise ValueError("solar appearance native callback identity differs")
    if (
        not native["pair"]["file_matches_native_after_dtype_conversion"]
        or pixels.shape != stored.shape
        or not np.array_equal(pixels.astype(stored.dtype), stored)
    ):
        raise ValueError("solar appearance paired EXR differs beyond dtype conversion")
    if pixels.ndim != 3 or pixels.shape[-1] not in (3, 4) or not np.isfinite(pixels).all():
        raise ValueError("solar appearance native pixels are invalid")
    return pixels[:, :, :3].astype(float), {
        "measurement": "original native callback",
        "native_dtype": pixels.dtype.str,
        "file_dtype": stored.dtype.str,
        "raw_sha256": raw["sha256"],
        "npy_sha256": npy["sha256"],
    }


def projected_contrast(source, longitude, latitude, shift=0.0, flip=False):
    height, width = source.shape
    x = np.mod(longitude + shift, 2 * np.pi) * width / (2 * np.pi) - 0.5
    y = (np.pi / 2 - (-latitude if flip else latitude)) * height / np.pi - 0.5
    coordinates = np.array([np.clip(y, 0, height - 1), x])
    return map_coordinates(source, coordinates, order=1, mode="grid-wrap", prefilter=False)


parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
args = parser.parse_args()
manifest = json.loads((args.directory / "manifest.json").read_text())
rows = []
captures = appearance_captures(args.directory, manifest)
probe_mode = manifest.get("schema") in ("observatory-solar-camera-probe-v1", "observatory-solar-surface-probe-v1")
surface_mode = manifest.get("schema") == "observatory-solar-surface-probe-v1"
depth_rows = []
if surface_mode:
    for capture in manifest["captures"]:
        depth, identity = surface_scientific_capture(capture)
        depth_rows.append(
            report_metric_values(
                {
                    "capture": capture["path"],
                    "direction": capture["fixture"]["direction"],
                    "occulted": capture["fixture"]["occulted"],
                    "scientific": identity,
                    **solar_surface_depth_metrics(depth, capture, manifest["source_mesh_envelope"]),
                }
            )
        )
    if len({row["scientific"]["physical_packet_sha256"] for row in depth_rows}) != 1:
        raise ValueError("solar scientific matrix changed the held physical packet")
plt.rcParams.update(
    {
        "figure.facecolor": "#121212",
        "axes.facecolor": "#121212",
        "text.color": "#e8e8e8",
        "axes.labelcolor": "#e8e8e8",
        "xtick.color": "#e8e8e8",
        "ytick.color": "#e8e8e8",
        "axes.edgecolor": "#76b900",
    }
)
for number, capture in enumerate(captures):
    path = Path(capture["path"])
    texture = Path(capture["model"]["continuum_contrast_map"])
    if sha256(path) != capture["sha256"] or sha256(texture) != capture["contrast_sha256"]:
        raise ValueError("native image or source texture changed")
    source_manifest = json.loads((texture.parent / "manifest.json").read_text())
    for name in ("contrast.npy", texture.name):
        artifact = next(row for row in source_manifest["artifacts"] if row["path"] == name)
        if sha256(texture.parent / name) != artifact["sha256"]:
            raise ValueError(f"solar source artifact changed: {name}")
    rgb, pixel_identity = capture_pixels(capture, probe_mode)
    source = np.load(texture.parent / "contrast.npy", mmap_mode="r")
    height, width = rgb.shape[:2]
    x, y = np.meshgrid((np.arange(width) + 0.5) / width - 0.5, 0.5 - (np.arange(height) + 0.5) / height)
    rays = np.stack(
        [x * capture["horizontal_aperture"] / capture["focal_length"], y * capture["vertical_aperture"] / capture["focal_length"], -np.ones_like(x)], axis=-1
    )
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    rays = rays @ np.asarray(capture["camera_rotation"]).T
    center = np.asarray(capture["camera_to_sun_m"])
    model = capture["model"]
    radius = model["radius_m"]
    projection = rays @ center
    discriminant = projection**2 - (center @ center - radius**2)
    distance = projection - np.sqrt(np.maximum(0, discriminant))
    normal = (rays * distance[:, :, None] - center) / radius
    mu = -(normal * rays).sum(axis=-1)
    body = normal @ np.asarray(capture["body_to_eclipj2000"])
    longitude = np.arctan2(body[:, :, 1], body[:, :, 0])
    latitude = np.arcsin(np.clip(body[:, :, 2], -1, 1))
    selected = (discriminant > 0) & (mu > knob("OBS_SOLAR_TEXTURE_MIN_COSINE", 0.4))
    hypotheses = {
        "registered": projected_contrast(source, longitude, latitude),
        "half_turn": projected_contrast(source, longitude, latitude, shift=np.pi),
        "north_south_flip": projected_contrast(source, longitude, latitude, flip=True),
    }
    expected_base = (
        model["disk_center_luminance_cd_m2"]
        * (1 - model["limb_coefficient"] + model["limb_coefficient"] * mu)
        * capture["linear_exposure_scale"]
        / model.get("contrast_normalization", 1.0)
    )
    measured = np.divide(rgb @ np.asarray(capture["luminance_weights"]), expected_base, out=np.ones_like(mu), where=selected)
    sigma = knob("OBS_SOLAR_TEXTURE_COMPARISON_SIGMA_PX", 2.0)
    selected &= np.logical_and.reduce([np.isfinite(value) for value in hypotheses.values()])
    guard = gaussian_filter(selected.astype(float), sigma) > 1 - np.finfo(float).eps * knob("OBS_SOLAR_TEXTURE_MASK_ULPS", 16)
    measured = gaussian_filter(measured, sigma)
    filtered = {name: gaussian_filter(np.nan_to_num(value, nan=1.0), sigma) for name, value in hypotheses.items()}
    if not guard.any():
        raise ValueError("no finite source-backed solar pixels remain")
    correlations = {name: float(np.corrcoef(measured[guard], value[guard])[0, 1]) for name, value in filtered.items()}
    expected = filtered["registered"]
    relative = np.abs(measured[guard] / expected[guard] - 1)
    percentile = float(np.quantile(relative, 0.95))
    minimum = knob("OBS_SOLAR_TEXTURE_CORRELATION_MIN", 0.9)
    margin = knob("OBS_SOLAR_TEXTURE_CORRELATION_MARGIN", 0.5)
    tolerance = knob("OBS_SOLAR_TEXTURE_REL_TOL", 0.03)
    luminance = rgb @ np.asarray(capture["luminance_weights"])
    disc_mask = (discriminant > 0) & (distance > 0)
    isocontour = luminance > model["disk_center_luminance_cd_m2"] * capture["linear_exposure_scale"] * tolerance
    source_direction = center / np.linalg.norm(center)
    angles = np.arccos(np.clip(rays @ source_direction, -1, 1))
    angular = {
        "expected_radius_rad": float(np.arcsin(radius / np.linalg.norm(center))),
        "expected_disc_pixels": int(disc_mask.sum()),
        "observed_isocontour_pixels": int(isocontour.sum()),
        "isocontour_center_radiance_fraction": tolerance,
        "observed_isocontour_max_angle_rad": float(angles[isocontour].max()) if isocontour.any() else None,
        "scope": "declared radiance isocontour only; no fitted radius or opaque-depth acceptance",
    }
    row = {
        "capture": str(path),
        "renderer": capture["renderer"],
        "limb_coefficient": model["limb_coefficient"],
        "source_texture_sha256": capture["contrast_sha256"],
        "samples": int(guard.sum()),
        "p95_relative_error": percentile,
        "relative_tolerance": tolerance,
        "correlations": correlations,
        "minimum_correlation": minimum,
        "minimum_orientation_margin": margin,
        "comparison_sigma_pixels": sigma,
        "passed": percentile <= tolerance
        and correlations["registered"] >= minimum
        and correlations["registered"] - max(correlations["half_turn"], correlations["north_south_flip"]) >= margin,
        "pixels": pixel_identity,
        "angular_diagnostic": angular,
        "normalization": "source model, recorded linear exposure and declared limb law only; no fitted gain, offset or rotation",
    }
    if surface_mode:
        full = (discriminant > 0) & (distance > 0) & (mu > 0)
        full_guard = gaussian_filter(full.astype(float), sigma) > 1 - np.finfo(float).eps * knob("OBS_SOLAR_TEXTURE_MASK_ULPS", 16)
        expected_full = expected_base * hypotheses["registered"]
        relative_full = np.divide(luminance, expected_full, out=np.zeros_like(mu), where=full)
        full_residual = abs(gaussian_filter(relative_full, sigma) - 1)
        limb = full_guard & (mu < knob("OBS_SOLAR_TEXTURE_MIN_COSINE", 0.4))
        if not limb.any():
            raise ValueError("solar full-disc capture does not resolve the limb")
        full_p95 = float(np.quantile(full_residual[full_guard], 0.95))
        limb_p95 = float(np.quantile(full_residual[limb], 0.95))
        row["complete_disc"] = {
            "pixels": int(full_guard.sum()),
            "limb_pixels": int(limb.sum()),
            "p95_relative_error": full_p95,
            "limb_p95_relative_error": limb_p95,
            "source_uncovered_pixels": int((full_guard & ~np.isfinite(hypotheses["registered"])).sum()),
            "nonfinite_residual_pixels": int((full_guard & ~np.isfinite(full_residual)).sum()),
            "limb_source_uncovered_pixels": int((limb & ~np.isfinite(hypotheses["registered"])).sum()),
            "tolerance": tolerance,
            "passed": full_p95 <= tolerance and limb_p95 <= tolerance,
            "scope": "same source photometry and comparison blur over resolved full disc and limb, excluding only boundary kernel support; source gaps remain undefined rather than removed",
        }
        row["passed"] &= row["complete_disc"]["passed"]
    row = report_metric_values(row)
    rows.append(row)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), layout="compressed")
    limits = np.quantile(expected[guard], [0.005, 0.995])
    visible_y, visible_x = np.nonzero(guard)
    for axis, values, title in zip(
        axes, [measured, expected, measured - expected], ["Native relative continuum", "Independent source projection", "Native minus expected"], strict=False
    ):
        settings = (
            {"cmap": "gray", "vmin": limits[0], "vmax": limits[1]}
            if title != "Native minus expected"
            else {"cmap": "coolwarm", "vmin": -tolerance, "vmax": tolerance}
        )
        plot = axis.imshow(np.ma.masked_where(~guard, values), **settings)
        axis.set_title(title, color="#f0f0f0")
        axis.set_axis_off()
        axis.set_xlim(visible_x.min(), visible_x.max())
        axis.set_ylim(visible_y.max(), visible_y.min())
        figure.colorbar(plot, ax=axis, shrink=0.6)
    figure.suptitle(f"HMI reference alignment • {capture['renderer']} • limb coefficient {model['limb_coefficient']}")
    figure_path = args.directory / f"{number:03d}_texture_review.png"
    figure.savefig(figure_path, dpi=knob("OBS_SOLAR_REVIEW_DPI", 150))
    plt.close(figure)
    atomic_json(
        figure_path.with_suffix(".sidecar.json"),
        {
            **row,
            "figure_sha256": sha256(figure_path),
            "manifest_sha256": sha256(args.directory / "manifest.json"),
            "display_only": "comparison blur and display limits are diagnostic; retained raw HDR and source arrays are unchanged",
        },
    )
    white = model["disk_center_luminance_cd_m2"] * capture["linear_exposure_scale"]
    gamma = knob("OBS_SOLAR_PREVIEW_GAMMA", 2.2)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("solar preview gamma must be finite and positive")
    preview = np.clip(rgb / white, 0, 1) ** (1 / gamma)
    figure, axis = plt.subplots(figsize=(10, 6), layout="compressed")
    axis.imshow(preview)
    axis.set_axis_off()
    axis.set_title("Native HDR photosphere, source-defined display white", color="#f0f0f0")
    preview_path = args.directory / f"{number:03d}_photosphere_preview.png"
    figure.savefig(preview_path, dpi=knob("OBS_SOLAR_REVIEW_DPI", 150))
    plt.close(figure)
    atomic_json(
        preview_path.with_suffix(".sidecar.json"),
        {
            "figure_sha256": sha256(preview_path),
            "capture": str(path),
            "capture_sha256": capture["sha256"],
            "pixels": pixel_identity,
            "manifest_sha256": sha256(args.directory / "manifest.json"),
            "display_white_hdr": white,
            "display_gamma": gamma,
            "display_mapping": "clip(original linear RGB / source disk-center luminance / recorded exposure, 0, 1) ** (1 / gamma)",
            "clipped_channel_fraction": float(np.mean((rgb / white) < 0) + np.mean((rgb / white) > 1)),
            "display_only": True,
            "analysis_uses_original_hdr": True,
        },
    )
result = {
    "status": "passed" if rows and all(row["passed"] for row in rows + depth_rows) else "failed",
    "cases": rows,
    "depth_cases": depth_rows,
    "manifest_sha256": sha256(args.directory / "manifest.json"),
    "analyzer_sha256": sha256(__file__),
    "production_eligible": False,
    "scope": "source-bound PathTracing-only complete-disc, foreground occultation and depth acceptance; energy evidence remains separate and realtime unresolved"
    if surface_mode
    else "body-fixed HMI reference texture registration and source-model radiance/limb comparison at captured clear views; not broadband illumination, opaque depth, all-view acceptance or simulated-date solar activity",
}
atomic_json(args.directory / "texture_analysis.json", result)
print(json.dumps(result, indent=2))
if result["status"] != "passed":
    raise SystemExit(1)
