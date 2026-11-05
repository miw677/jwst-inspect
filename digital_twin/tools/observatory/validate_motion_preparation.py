#!/usr/bin/env python3
"""Validate GPU terrain preparation against retained real tile geometry inside an allocation."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from observatory.common import atomic_json, knob, sha256, utc
from observatory.terrain_preparation import cuda_backend, prepare_boundaries, prepare_geometry
from observatory.terrain_stitch import stitch_boundaries


def verify(manifest_paths, units, output):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("terrain verification requires the native or scheduled GPU allocation")
    if units <= 0:
        raise ValueError("stage metres per unit must be positive")
    cp = cuda_backend()
    started = time.perf_counter()
    atol = knob("OBS_TERRAIN_VERIFY_ATOL", 1e-6)
    rtol = knob("OBS_TERRAIN_VERIFY_RTOL", 5e-7)
    tiles, previous, evidence, checks = {}, {}, [], []

    def compare(name, actual, expected, exact=False):
        gpu_actual, gpu_expected = cp.asarray(actual), cp.asarray(expected)
        maximum_error = float(cp.max(cp.abs(gpu_actual - gpu_expected))) if gpu_actual.size else 0.0
        passed = bool(cp.array_equal(gpu_actual, gpu_expected)) if exact else bool(cp.allclose(gpu_actual, gpu_expected, atol=atol, rtol=rtol))
        checks.append({"name": name, "shape": list(actual.shape), "maximum_absolute_error": maximum_error, "exact": exact, "passed": passed})

    for item in manifest_paths:
        path = Path(item).resolve()
        manifest = json.loads(path.read_text())
        source = Path(manifest["directory"]) / "geometry.npz"
        recorded = next(row for row in manifest["files"] if Path(row["path"]).name == "geometry.npz")
        source_sha256 = sha256(source)
        if source_sha256 != recorded["sha256"]:
            raise ValueError(f"retained terrain geometry changed: {source}")
        body, key = manifest["body"], tuple(manifest["tile"])
        print(f"Terrain verification loading body={body} tile={key} source={source} sha256={source_sha256}", flush=True)
        data, timing = prepare_geometry(manifest, units)
        prepared = data.pop("_usd_arrays")
        tiles.setdefault(body, {})[key] = data
        previous[(body, key)] = prepared
        for name in ("points_m", "normals", "ocean_points_m", "ocean_normals", "uv", "indices"):
            if name in data:
                expected = (data[name] / units if name.endswith("points_m") else data[name]).astype(prepared[name].dtype)
                compare(f"{body}/{key}/prepared/{name}", prepared[name], expected, exact=True)
        compare(f"{body}/{key}/prepared/counts", prepared["counts"], np.full(len(data["indices"]) // 4, 4, dtype=np.int32), exact=True)
        evidence.append(
            {"manifest": str(path), "manifest_sha256": sha256(path), "geometry": str(source), "geometry_sha256": source_sha256, "preparation_timing": timing}
        )
    if not evidence:
        raise ValueError("provide at least one retained real terrain manifest")
    gpu = prepare_boundaries(tiles, previous, units)
    reference_links = []
    for body, records in tiles.items():
        reference, boundaries = stitch_boundaries(records)
        reference_links.extend({"body": body, **row} for row in boundaries)
        for key, values in reference.items():
            for name, array in values.items():
                expected = (array / units if name.endswith("points_m") else array).astype(np.float32)
                compare(f"{body}/{key}/stitched/{name}", gpu["committed"][(body, key)][name], expected)
    links_equal = gpu["boundaries"] == reference_links
    require_boundaries = bool(knob("OBS_TERRAIN_VERIFY_REQUIRE_BOUNDARIES", 1))
    passed = all(row["passed"] for row in checks) and links_equal and (bool(reference_links) or not require_boundaries)
    result = {
        "schema": "observatory-terrain-preparation-verification-v1",
        "utc": utc(),
        "job_id": os.environ["SLURM_JOB_ID"],
        "units_m": units,
        "device": cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
        "source_sha256": sha256(Path(__file__).resolve().parents[2] / "src/observatory/terrain_preparation.py"),
        "inputs": evidence,
        "checks": checks,
        "boundary_topology_equal": links_equal,
        "boundaries": gpu["boundaries"],
        "boundary_prepare_s": gpu["prepare_s"],
        "require_boundaries": require_boundaries,
        "atol": atol,
        "rtol": rtol,
        "elapsed_s": time.perf_counter() - started,
        "passed": passed,
    }
    atomic_json(output, result)
    print(
        f"Terrain verification passed={passed} tiles={len(evidence)} boundaries={len(reference_links)} checks={len(checks)} elapsed_s={result['elapsed_s']} output={output}",
        flush=True,
    )
    if not passed:
        raise RuntimeError(f"terrain preparation correctness failed; inspect {output}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-list", type=Path, required=True, help="JSON array of retained real terrain manifest paths")
    parser.add_argument("--units", type=float, required=True, help="UsdGeom.GetStageMetersPerUnit for the comparison scene")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(json.loads(args.manifest_list.read_text()), args.units, args.output)
