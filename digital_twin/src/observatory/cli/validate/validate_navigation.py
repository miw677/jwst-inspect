"""Validate year-specific trajectories and degenerate camera navigation cases."""

import argparse
import json
import uuid
from pathlib import Path

import numpy as np

from observatory.common import atomic_json, knob, sha256
from observatory.ephemeris import Reference
from observatory.frames import camera_slerp, label_layout
from observatory.layout import package_root
from observatory.paths import reference_paths

study = package_root()


def main(root):
    config = json.loads((root / "outputs/config.json").read_text())
    reference = Reference(root, config)
    results = []
    for year in map(int, knob("OBS_NAVIGATION_VALIDATION_YEARS", "2024,2026").split(",")):
        artifact = reference_paths(root, reference, year)
        data = np.load(artifact["path"], allow_pickle=False)
        assert (
            int(data["year"]) == year
            and data["et"][0] == reference.epoch(f"{year}-01-01T00:00:00")
            and data["et"][-1] == reference.epoch(f"{year + 1}-01-01T00:00:00")
        )
        indices = np.unique(np.linspace(0, len(data["et"]) - 1, knob("OBS_NAVIGATION_EPOCH_CHECKS", 9)).astype(int))
        errors = []
        for index in indices:
            expected = reference.states(float(data["et"][index]))[0]
            for i, body in enumerate(config["bodies"]):
                if "spice_id" in body:
                    errors.append(float(np.max(np.abs(data[body["name"]][index] - expected[i, :3]))))
        assert max(errors) == 0.0
        cached = reference_paths(root, reference, year)
        assert cached["key"] == artifact["key"] and cached["sha256"] == artifact["sha256"]
        for name, craft in reference.crafts.items():
            assert np.array_equal(data[name + "_et"], craft["et"])
        results.append({"year": year, "manifest": artifact, "direct_spice_max_error_m": max(errors), "full_craft_history_retained": True})
    vectors = [([1, 0, 0], [1, 0, 0]), ([1, 0, 0], [-1, 0, 0]), ([1, 0, 0], [-1, 1e-14, 0]), ([0, 1, 0], [0, 0, 1])]
    for a, b in vectors:
        for fraction in np.linspace(0, 1, knob("OBS_CAMERA_INTERPOLATION_CHECKS", 101)):
            actual = camera_slerp(a, b, float(fraction))
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(np.linalg.norm(actual), 1.0, rtol=0, atol=knob("OBS_CAMERA_UNIT_TOL", 1e-14))
        np.testing.assert_array_equal(camera_slerp(a, b, 0.0), np.array(a) / np.linalg.norm(a))
        np.testing.assert_array_equal(camera_slerp(a, b, 1.0), np.array(b) / np.linalg.norm(b))
    anchors = np.tile([400.0, 400.0], (len(config["bodies"]), 1))
    sizes = np.array([[len(row["name"]) * 12.0, 18.0] for row in config["bodies"]])
    padding = 5.0
    locations = label_layout(anchors, sizes, np.array([808.0, 836.0]), padding)
    for i in range(len(locations)):
        assert np.all(locations[i] >= padding) and np.all(locations[i] + sizes[i] <= np.array([808.0, 836.0]) - padding)
        for j in range(i):
            assert np.any(locations[i] >= locations[j] + sizes[j] + padding) or np.any(locations[j] >= locations[i] + sizes[i] + padding)
    output = root / "outputs/validation/navigation" / uuid.uuid4().hex / "result.json"
    atomic_json(
        output,
        {
            "passed": True,
            "year_paths": results,
            "camera_cases": len(vectors),
            "labels": len(locations),
            "frames_source_sha256": sha256(study / "src/observatory/frames.py"),
            "paths_source_sha256": sha256(study / "src/observatory/paths.py"),
            "limits": "CPU geometry and reference trajectories; native camera, clearance and astronomical field acceptance remain separate",
        },
    )
    print(f"Navigation validation passed path={output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    main(parser.parse_args().attempt)
