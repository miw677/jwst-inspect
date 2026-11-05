"""Measure each retained HDR transfer strip against its exact input radiance."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import OpenEXR

from observatory.common import atomic_json, knob, sha256


def strip_statistics(data, level, rtol, black_atol):
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 3 or data.shape[-1] != 3 or not data.size or not np.isfinite(data).all():
        raise ValueError("background strip must contain finite RGB pixels")
    if not np.isfinite(level) or level < 0 or not np.isfinite(rtol) or rtol <= 0 or not np.isfinite(black_atol) or black_atol <= 0:
        raise ValueError("background level and tolerances are invalid")
    median = np.median(data, axis=(0, 1))
    p95 = np.quantile(np.abs(data - level), 0.95, axis=(0, 1))
    tolerance = black_atol if level == 0 else rtol * level
    return {"median_rgb": median.tolist(), "p95_absolute_error_rgb": p95.tolist(), "tolerance": float(tolerance), "passed": bool(np.all(p95 <= tolerance))}


def validate_manifest(manifest):
    if manifest.get("schema") not in ("observatory-background-transfer-v2", "observatory-background-transfer-v3"):
        raise ValueError("background transfer requires verified isolation and restoration evidence")
    if (
        manifest.get("status") != "captures complete"
        or not manifest.get("restored_at")
        or manifest.get("physical_snapshot_preserved") is not True
        or manifest.get("interrupted") is not False
    ):
        raise ValueError("background transfer capture is incomplete or interrupted")
    cleanup = manifest.get("restoration_readback", {})
    if (
        cleanup.get("property_specs_verified") is not True
        or cleanup.get("settings_verified") is not True
        or cleanup.get("product", {}).get("verified") is not True
    ):
        raise ValueError("background transfer restoration was not verified")
    modes = manifest["exposure_modes"]
    plan = manifest["plan"]
    cases = manifest["cases"]
    if not modes or not plan or not cases or len(set(modes)) != len(modes) or len({row["name"] for row in plan}) != len(plan):
        raise ValueError("background transfer matrix is empty or duplicated")
    expected = [(mode, row["name"]) for mode in modes for row in plan]
    if [(row["exposure_mode"], row["name"]) for row in cases] != expected:
        raise ValueError("background transfer matrix is partial, reordered or duplicated")
    sources = manifest.get("sources", [])
    required = {"native_background_transfer.py", "analyze_background_transfer.py", "calibration_state.py", "calibration.py"}
    if manifest["schema"] == "observatory-background-transfer-v3":
        required.add("hdr_capture.py")
    tone = manifest.get("tone_operator_contract")
    route = manifest.get("source_route_contract")
    if manifest.get("matrix") == "source_routes":
        required.update(("background_schema.usda", "background_widgets.py"))
        handles = {
            "setting_type": "/rtx/background/source/type",
            "setting_color": "/rtx/background/source/color",
            "product_type": "omni:rtx:background:source:type",
            "product_color": "omni:rtx:background:source:color",
        }
        if not route or any(route.get(key) != value for key, value in handles.items()) or manifest.get("input_layout") != "uniform per case":
            raise ValueError("background source-route contract is missing or invalid")
        if len(route.get("sources", [])) != 2 or any(row not in sources for row in route["sources"]):
            raise ValueError("background source-route definitions are unbound")
        if cleanup.get("source_route") != manifest.get("original_source_route") or not cleanup.get("source_route"):
            raise ValueError("background source-route restoration is unverified")
    elif route:
        raise ValueError("background source-route contract has wrong matrix")
    if manifest.get("matrix") == "tone_operators":
        required.update(("tonemap_schema.usda", "tonemap_widgets.py"))
        if not tone or tone.get("setting_key") != "/rtx/post/tonemap/op" or tone.get("product_attribute") != "omni:rtx:post:tonemap:operator":
            raise ValueError("background tone-operator contract is missing or invalid")
        if len(tone.get("sources", [])) != 2 or any(row not in sources for row in tone["sources"]):
            raise ValueError("background tone-operator source definitions are unbound")
        if cleanup.get("tone_operator") != manifest.get("original_tone_operator") or not cleanup.get("tone_operator"):
            raise ValueError("background tone-operator restoration is unverified")
    elif tone:
        raise ValueError("background tone-operator contract has the wrong matrix")
    if {Path(row["path"]).name for row in sources} != required or len(sources) != len(required):
        raise ValueError("background transfer exact source evidence is incomplete")
    for row in sources:
        if sha256(row["path"]) != row["sha256"]:
            raise ValueError(f"background transfer source checksum changed: {row['path']}")
    levels = np.asarray(manifest["levels"], dtype=np.float32)
    width = int(manifest["width"])
    height = int(manifest["height"])
    if len(levels) < 2 or levels[0] != 0 or not np.isfinite(levels).all() or np.any(np.diff(levels) <= 0) or width <= 0 or height <= 0:
        raise ValueError("background transfer source grid is invalid")
    pixels = np.ones((height, width, 4), dtype=np.float32)
    pixels[:, :, :3] = levels[np.arange(width) * len(levels) // width][None, :, None]
    expected_input = {
        "sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        "shape": list(pixels.shape),
        "dtype": str(pixels.dtype),
        "order": "C",
        "texture_format": "RGBA32_SFLOAT",
    }
    if not route and manifest.get("input_buffer") != expected_input:
        raise ValueError("background transfer input differs from its declared exact grid")
    if route:
        expected_plan = [
            (renderer, name, float(level)) for renderer in ("RealTimePathTracing", "PathTracing") for name in ("texture", "color") for level in levels
        ]
        if modes != ["daylight"] or len(levels) != 2 or [(row["renderer"], row.get("source_route_name"), row.get("level")) for row in plan] != expected_plan:
            raise ValueError("background source-route matrix is not the matched black/faint discriminator")
    for index, case in enumerate(cases):
        planned = plan[index % len(plan)]
        if any(case[key] != planned[key] for key in ("renderer", "aa", "denoiser")):
            raise ValueError("background transfer case differs from its planned renderer controls")
        applied = case.get("applied_controls", {})
        isolation = case.get("isolation", {})
        observations = case.get("isolation_observations", [])
        settings = applied.get("settings", {})
        source = settings.get("/rtx/background/source/texture/path")
        product = isolation.get("render_product_path")
        if route:
            selection = planned.get("source_route")
            name = planned.get("source_route_name")
            level = planned.get("level")
            if selection != route["routes"].get(name) or any(case.get(key) != planned.get(key) for key in ("source_route", "source_route_name", "level")):
                raise ValueError("background source-route case differs from its source-bound plan")
            expected_route = {
                "setting_type": selection["setting"],
                "setting_color": [level] * 3,
                "product_type": selection["token"],
                "product_color": [level] * 3,
            }
            if (
                case.get("source_route_readback") != expected_route
                or settings.get(route["setting_type"]) != selection["setting"]
                or settings.get(route["setting_color"]) != [level] * 3
            ):
                raise ValueError("background source-route controls differ from plan")
            pixels[:, :, :3] = level
            expected_uniform = {**expected_input, "sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
            if case.get("input_buffer") != expected_uniform:
                raise ValueError("background uniform input differs from its declared RGB")
        if tone:
            operator = planned.get("tone_operator")
            if operator not in tone["operators"].values():
                raise ValueError("background planned tone operator is not source-bound")
            expected_tone = {"setting": operator["setting"], "product_token": operator["token"]}
            if (
                case.get("tone_operator") != expected_tone
                or settings.get(tone["setting_key"]) != operator["setting"]
                or case["compositor_settings"].get(tone["setting_key"]) != operator["setting"]
            ):
                raise ValueError("background tone-operator controls differ from plan")
        if (
            applied.get("sky_suspended") is not True
            or applied.get("world_visibility") != "invisible"
            or applied.get("resolution") != [width, height]
            or isolation.get("verified") is not True
            or isolation.get("world_visibility") != "invisible"
            or product != applied.get("render_product_path")
            or not source
        ):
            raise ValueError("background transfer lacks verified World and source isolation")
        background = {
            "type": planned["source_route"]["token"] if route else "backplate",
            "texture:path": source,
            "texture:colorSpace": "lin_rec709",
            "texture:textureMode": "clamp",
            "texture:luminanceScale": 1.0,
        }
        if isolation.get("background") != background or not observations:
            raise ValueError("background transfer render-product source is unverified")
        if observations[-1]["phase"] != "writer completed":
            raise ValueError("background transfer writer completion is unverified")
        required_phases = {"settle", "before capture", "capture completed", "writer completed"}
        if not required_phases.issubset({row["phase"] for row in observations}):
            raise ValueError("background transfer await evidence is incomplete")
        if manifest["schema"] == "observatory-background-transfer-v3":
            native_pixels(case, width, height)
        ready = False
        for row in observations:
            if route and (
                row.get("source_route") != expected_route
                or row.get("matched_tone_operator") != manifest.get("matched_tone_operator")
                or not manifest.get("matched_tone_operator")
            ):
                raise ValueError("background source-route product or matched tone changed across an await")
            if tone and row.get("tone_operator") != expected_tone:
                raise ValueError("background tone-operator product changed across an await")
            if row["world_visibility"] != "invisible" or row["render_product_path"] != product:
                raise ValueError("background transfer isolation changed across an await")
            matched = row["background"] == background
            if row.get("product_matches") != matched or (ready or row["phase"] != "settle") and not matched:
                raise ValueError("background transfer source changed across an await")
            ready = ready or matched
    return True


def native_pixels(case, width, height):
    record = case.get("native_capture", {})
    if (
        record.get("callback_count") != 1
        or record.get("submission_count") != 1
        or record.get("same_frame_submission") is not True
        or record.get("aov") != "HdrColor"
    ):
        raise ValueError("background exact native capture submission is unverified")
    if record.get("error") or record.get("frame_info", {}).get("frame_number") is None:
        raise ValueError("background native capture failed or has no rendered frame identity")
    allowed = {"RGBA16_SFLOAT": ("f", 2, 4), "RGB32_SFLOAT": ("f", 4, 3), "RGBA32_SFLOAT": ("f", 4, 4)}
    dtype = np.dtype(record["dtype"])
    description = allowed.get(record["texture_format"])
    if description != (dtype.kind, dtype.itemsize, record["shape"][-1]) or record["shape"][:2] != [height, width] or record.get("order") != "C":
        raise ValueError("background native dtype or shape disagrees with the recorded callback format")
    raw = Path(record["raw"]["path"])
    npy = Path(record["npy"]["path"])
    for path, key in ((raw, "raw"), (npy, "npy")):
        if sha256(path) != record[key]["sha256"] or path.stat().st_size != record[key]["size_bytes"]:
            raise ValueError(f"background native capture bytes changed: {path}")
    data = np.load(npy, allow_pickle=False)
    if data.shape != tuple(record["shape"]) or data.dtype.str != record["dtype"] or not data.flags.c_contiguous or not np.isfinite(data).all():
        raise ValueError("background native NPY is inconsistent or nonfinite")
    if record["buffer_size"] != len(raw.read_bytes()) or data.tobytes() != raw.read_bytes():
        raise ValueError("background native NPY differs from the original callback bytes")
    file = record.get("file", {})
    pair = record.get("pair", {})
    if (
        file.get("full_decode") is not True
        or file.get("sha256") != case["sha256"]
        or file.get("path") != case["path"]
        or pair.get("file_matches_native_after_dtype_conversion") is not True
    ):
        raise ValueError("background paired file readback is unverified")
    return data


def main(directory):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest)
    levels = np.asarray(manifest["levels"], dtype=float)
    width = manifest["width"]
    height = manifest["height"]
    contract = manifest.get("acceptance", {})
    margin = contract.get("roi_margin", knob("OBS_BACKGROUND_TRANSFER_ROI_MARGIN", 0.15))
    if not 0 < margin < 0.5:
        raise ValueError("strip margin must be between zero and half the strip")
    rtol = contract.get("relative_tolerance", knob("OBS_BACKGROUND_TRANSFER_RTOL", 0.02))
    black_atol = contract.get("black_absolute_tolerance", knob("OBS_BACKGROUND_TRANSFER_BLACK_ATOL", 1e-12))
    records = []
    cases = []
    for index, case in enumerate(manifest["cases"]):
        path = Path(case["path"])
        if sha256(path) != case["sha256"]:
            raise RuntimeError(f"background capture hash changed: {path}")
        with OpenEXR.File(str(path)) as source:
            channels = source.channels()
            file_pixels = np.asarray(channels["RGBA" if "RGBA" in channels else "RGB"].pixels)
        native = native_pixels(case, width, height) if manifest["schema"] == "observatory-background-transfer-v3" else None
        if native is not None and (file_pixels.shape != native.shape or not np.array_equal(file_pixels, native.astype(file_pixels.dtype))):
            raise ValueError("background EXR differs from its paired native callback beyond dtype conversion")
        pixels = (file_pixels if native is None else native)[:, :, :3].astype(np.float64)
        if pixels.shape != (height, width, 3) or not np.isfinite(pixels).all():
            raise ValueError(f"invalid HDR background buffer: {path}")
        y0 = int(height * margin)
        y1 = height - y0
        strip = width / len(levels)
        rows = []
        case_levels = [case["level"]] if manifest.get("input_layout") == "uniform per case" else levels
        for stripe, level in enumerate(case_levels):
            x0 = int(width * margin) if manifest.get("input_layout") == "uniform per case" else int(np.ceil((stripe + margin) * strip))
            x1 = width - x0 if manifest.get("input_layout") == "uniform per case" else int(np.floor((stripe + 1 - margin) * strip))
            data = pixels[y0:y1, x0:x1]
            row = {
                "case": index,
                "name": case.get("name", str(index)),
                "exposure_mode": case.get("exposure_mode", "legacy unspecified"),
                "renderer": case["renderer"],
                "aa": case["aa"],
                "denoiser": case["denoiser"],
                "input": float(level),
                **strip_statistics(data, level, rtol, black_atol),
                "roi_y0_y1_x0_x1": [y0, y1, x0, x1],
            }
            row["file_statistics"] = strip_statistics(file_pixels[y0:y1, x0:x1, :3], level, rtol, black_atol)
            row["file_p95_native_difference_rgb"] = np.quantile(np.abs(file_pixels[y0:y1, x0:x1, :3].astype(np.float64) - data), 0.95, axis=(0, 1)).tolist()
            rows.append(row)
            records.append(row)
        cases.append(
            {
                "capture": case,
                "levels": rows,
                "passed": all(row["passed"] for row in rows),
                "file_passed": all(row["file_statistics"]["passed"] for row in rows),
                "native_dtype": None if native is None else native.dtype.str,
                "file_dtype": file_pixels.dtype.str,
                "quantization_only_file_failure": native is not None
                and all(row["passed"] for row in rows)
                and not all(row["file_statistics"]["passed"] for row in rows),
            }
        )
        print(
            f"Background transfer case={case.get('name', index)} exposure={case.get('exposure_mode', 'legacy')} renderer={case['renderer']} aa={case['aa']} denoiser={case['denoiser']} passed={cases[-1]['passed']} black_median={rows[0]['median_rgb']} path={path}",
            flush=True,
        )
    csv_path = directory / "transfer.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(csv_path)
    result = {
        "status": "passed" if all(case["passed"] for case in cases) else "failed",
        "manifest_sha256": sha256(manifest_path),
        "relative_tolerance": rtol,
        "black_absolute_tolerance": black_atol,
        "cases": cases,
        "table": {"path": str(csv_path), "sha256": sha256(csv_path)},
        "measurement_origin": "native callback bytes"
        if manifest["schema"] == "observatory-background-transfer-v3"
        else "legacy EXR only; renderer and writer precision unresolved",
        "file_status": "passed" if all(case["file_passed"] for case in cases) else "failed",
        "scope": manifest.get(
            "scope", "native background transfer; astronomical photometry, foreground occlusion and camera exposure remain independent checks"
        ),
    }
    atomic_json(directory / "transfer_analysis.json", result)
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#121212")
    for index, case in enumerate(cases):
        measured = np.array([row["median_rgb"] for row in case["levels"]]).mean(axis=1)
        capture = case["capture"]
        label = f"{capture.get('name', capture['renderer'])}, {capture.get('exposure_mode', 'legacy')}, AA {capture['aa']}"
        tested = np.array([row["input"] for row in case["levels"]])
        positive = tested > 0
        axes[0].loglog(tested[positive], measured[positive], marker="o", label=label)
        axes[1].semilogx(tested[positive], (measured[positive] - tested[positive]) / tested[positive], marker="o", label=label)
    axes[0].loglog(levels[1:], levels[1:], color="#76b900", linestyle="--", label="Identity")
    axes[0].set(xlabel="Input linear RGB", ylabel="Measured median linear RGB", title="Native HDR Background Transfer")
    axes[1].set(xlabel="Input linear RGB", ylabel="Relative error", title="Brightness Error")
    axes[1].axhspan(-rtol, rtol, color="#76b900", alpha=0.2)
    for axis in axes:
        axis.set_facecolor("#121212")
        axis.grid(alpha=0.15)
    axes[0].legend(fontsize="small")
    fig.tight_layout()
    figure = directory / "transfer.png"
    fig.savefig(figure)
    plt.close(fig)
    atomic_json(
        directory / "transfer.sidecar.json",
        {
            "analysis_path": str(directory / "transfer_analysis.json"),
            "analysis_sha256": sha256(directory / "transfer_analysis.json"),
            "figure_sha256": sha256(figure),
        },
    )
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    raise SystemExit(main(parser.parse_args().directory))
