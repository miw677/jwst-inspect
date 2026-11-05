"""Compare captured HDR radiance against camera-scaled photometric emission."""

import argparse
import json
from pathlib import Path

import numpy as np
import OpenEXR

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, knob, sha256


def main(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("status") != "captures complete" or not manifest.get("captures") or (directory / "failure.json").exists():
        raise ValueError("radiometry requires a complete nonempty capture matrix without a recorded failure")
    if manifest.get("schema") in ("observatory-native-radiometry-v2", "observatory-native-radiometry-v3"):
        if manifest.get("interrupted") or not manifest.get("physical_snapshot_preserved") or not manifest.get("restored_at"):
            raise ValueError("radiometry requires an uninterrupted capture with restored state")
        if [row["case"] for row in manifest["captures"]] != manifest["planned_cases"]:
            raise ValueError("radiometry captures differ from the complete planned matrix")
    if manifest.get("schema") == "observatory-native-radiometry-v3":
        for capture in manifest["captures"]:
            isolation = capture.get("isolation", {})
            if (
                isolation.get("verified") is not True
                or isolation.get("world_visibility") != "invisible"
                or isolation.get("background", {}).get("texture:path") != capture["applied_controls"]["settings"]["/rtx/background/source/texture/path"]
            ):
                raise ValueError("radiometry requires verified world and render-product isolation")
    for source in manifest.get("sources", []):
        if sha256(source["path"]) != source["sha256"]:
            raise ValueError(f"radiometry source checksum changed: {source['path']}")
    tolerance = knob("OBS_RADIOMETRY_REL_TOL", 0.02)
    half = knob("OBS_RADIOMETRY_CENTER_ROI_HALF", 20)
    bounds = [int(v) for v in knob("OBS_BACKGROUND_ANALYSIS_ROI", "100,200,100,200").split(",")]
    rows = []
    for capture in manifest["captures"]:
        path = Path(capture["path"])
        if capture.get("sha256") and sha256(path) != capture["sha256"]:
            raise ValueError(f"radiometry capture checksum changed: {path}")
        with OpenEXR.File(str(path)) as f:
            pixels = f.channels()["RGBA"].pixels[:, :, :3].astype(np.float64)
        h, w = pixels.shape[:2]
        if not 0 < half <= min(h, w) // 2 or len(bounds) != 4 or not 0 <= bounds[0] < bounds[1] <= h or not 0 <= bounds[2] < bounds[3] <= w:
            raise ValueError("radiometry analysis ROI is outside the native capture")
        patch = pixels[h // 2 - half : h // 2 + half, w // 2 - half : w // 2 + half].mean(axis=(0, 1))
        background = pixels[bounds[0] : bounds[1], bounds[2] : bounds[3]].mean(axis=(0, 1))
        expected = capture["luminance_cd_m2"] * capture["linear_exposure_scale"]
        if not np.isfinite(expected) or expected <= 0 or not np.isfinite(patch).all() or not np.isfinite(background).all():
            raise ValueError("radiometry requires finite positive reference radiance and finite ROI data")
        errors = np.r_[np.abs(patch / expected - 1), np.abs(background / expected - 1)]
        rows.append(
            {
                "path": str(path),
                "sha256": sha256(path),
                "expected_linear_rgb": expected,
                "patch_mean_rgb": patch.tolist(),
                "background_mean_rgb": background.tolist(),
                "max_relative_error": float(errors.max()),
                "passed": bool(np.all(errors <= tolerance)),
            }
        )
    passed = all(row["passed"] for row in rows)
    conclusion = (
        "The exposure-scaled backplate and native nit-mode material emission agree within the declared tolerance for every retained case."
        if passed
        else "The exposure-scaled backplate and native nit-mode material emission do not agree within the declared tolerance for every retained case; the failed comparisons remain unresolved."
    )
    result = {
        "status": "pass" if passed else "fail",
        "relative_tolerance": tolerance,
        "cases": rows,
        "source_manifest_sha256": sha256(directory / "manifest.json"),
        "conclusion": conclusion,
        "limitations": "Neutral emission and HDR response only; astronomical catalog colour, observer corrections, PSF energy and sensor outputs require separate validation.",
    }
    atomic_json(directory / "analysis.json", result)
    print(
        f"Native radiometry status={result['status']} max_relative_error={max(row['max_relative_error'] for row in rows)} tolerance={tolerance} path={directory}/analysis.json",
        flush=True,
    )
    if result["status"] != "pass":
        raise ValueError("native photometric comparison failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
