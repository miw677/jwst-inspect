"""Profile the v2 candidate's per-frame metadata for its consumers; reads metadata and reports only, never images."""
import argparse
import collections
import json
import math
import os
from pathlib import Path
import statistics
import time

PRIVATE_PREFIXES = ("/data/scratch/", "/home/")


def strings(value):
    """Every string inside a decoded JSON value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def spread(values):
    """Minimum, 5th, 50th and 95th percentiles and maximum of a list of numbers."""
    cuts = statistics.quantiles(values, n=20, method="inclusive")
    return {"min": min(values), "p05": cuts[0], "median": statistics.median(values), "p95": cuts[-1], "max": max(values), "count": len(values)}


def unique(rows):
    """The distinct JSON-encoded values of a list, with how many frames carry each."""
    counts = collections.Counter(json.dumps(row, sort_keys=True) for row in rows)
    return [{"value": json.loads(value), "frames": frames} for value, frames in counts.most_common()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    started = time.perf_counter()
    spec = json.loads(args.spec.read_text())
    root = Path(spec["source"])
    dataset = root / "dataset"
    frames = sorted(dataset.glob("frame_*.json"))
    print(f"[PROFILE start] root={root} frame_files={len(frames)} out={args.out}", flush=True)
    distance, scale, elevation, azimuth, contracts, renderers, intrinsics, targets = [], [], [], [], [], [], [], []
    resolutions, private, empty = [], collections.Counter(), collections.Counter()
    classes = collections.Counter()
    for index, path in enumerate(frames, 1):
        frame = json.loads(path.read_text())
        identifier = path.stem.split("_", 1)[1]
        for camera in frame["cameras"].values():
            distance.append(camera["distance"])
            scale.append(camera["distance_scale"])
            elevation.append(camera["elevation_deg"])
            azimuth.append(camera["azimuth_deg"])
            intrinsics.append({key: camera["intrinsics"][key] for key in ("projection", "focal_length", "horizontal_aperture", "vertical_aperture")} | {"mode": camera["intrinsics_mode"]})
            targets.append({"size_m": [round(x, 6) for x in camera["target"]["size"]], "center_m": [round(x, 6) for x in camera["target"]["center"]]})
        contract = frame["dataset_contract"]
        contracts.append({key: contract[key] for key in ("scene_version", "scene_sha256", "source_scene", "semantic_version", "semantic_sha256", "material_version")})
        experiment = frame["experiment"]
        renderers.append({"startup_renderer": experiment["startup_renderer"], "counterfactual": experiment["counterfactual"]})
        for key in ("lights", "materials"):
            if not frame.get(key):
                empty[key] += 1
        pair = json.loads((dataset / f"counterfactual_pair_{identifier}.json").read_text())
        resolutions.append(pair["resolution"])
        segmentation = json.loads((dataset / f"segmentation_classes_{identifier}.json").read_text())
        for entry in segmentation["classes"].values():
            classes[entry["class"]] += 1
        for kind, document in (("frame", frame), ("counterfactual_pair", pair), ("segmentation_classes", segmentation)):
            if any(text.startswith(PRIVATE_PREFIXES) for text in strings(document)):
                private[kind] += 1
        if index % 2000 == 0:
            print(f"[PROFILE frames] {index}/{len(frames)} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    nominal = json.loads((root / "nominal_validation.json").read_text())
    failed = [row for row in nominal["frames"] if row["status"] != "pass"]
    intrinsic_values = unique(intrinsics)
    fields_of_view = []
    for entry in intrinsic_values:
        value = entry["value"]
        fields_of_view.append({"focal_length_mm": value["focal_length"], "horizontal_deg": 2 * math.degrees(math.atan(value["horizontal_aperture"] / (2 * value["focal_length"]))), "vertical_deg": 2 * math.degrees(math.atan(value["vertical_aperture"] / (2 * value["focal_length"]))), "frames": entry["frames"]})
    profile = {
        "schema": "benchmark-v2-consumer-profile-v1",
        "source": str(root),
        "frames": len(frames),
        "scene_contract": unique(contracts),
        "renderers": unique(renderers),
        "resolution": unique(resolutions),
        "intrinsics": intrinsic_values,
        "field_of_view": fields_of_view,
        "target_box": unique(targets),
        "camera_distance_to_target_centre_m": spread(distance),
        "camera_distance_scale": spread(scale),
        "camera_elevation_deg": spread(elevation),
        "camera_azimuth_deg": spread(azimuth),
        "frames_without_recorded": dict(empty),
        "files_naming_a_private_path": dict(private),
        "class_presence_frames": dict(classes.most_common()),
        "nominal_failures": {
            "frames": len(failed),
            "errors": dict(collections.Counter(row.get("error") for row in failed)),
            "rt_nonblack_fraction": spread([row["rt_nonblack_fraction"] for row in failed]) if failed else None,
            "frame_ids": [row["frame"] for row in failed],
        },
    }
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(profile, indent=2) + "\n")
    os.replace(temporary, args.out)
    d = profile["camera_distance_to_target_centre_m"]
    print(f"[PROFILE done] frames={len(frames)} scenes={len(profile['scene_contract'])} intrinsics={len(intrinsic_values)} distance_m min={d['min']:.2f} median={d['median']:.2f} max={d['max']:.2f} private={dict(private)} nominal_failures={len(failed)} out={args.out} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)


if __name__ == "__main__":
    main()
