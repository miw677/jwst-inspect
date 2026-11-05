#!/usr/bin/env python3
"""Whether the RGB change a tear cut makes outside its mask is render noise, a detail-normal-map artefact of the cut micro-mesh, or real displacement: the sealed combined scene's tear views rendered healthy twice, damaged, and healthy and damaged with the film's detail normal map off, compared with the difference-audit metric."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

import cupy as cp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from cupyx.scipy import ndimage  # noqa: E402
from pxr import Sdf, Usd, UsdShade  # noqa: E402

from dtlib import container  # noqa: E402


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


ATTEMPT = Path(knob("DT_ATTEMPT_ROOT", "."))
SOURCE = Path(knob("DT_TEAR_PROBE_SOURCE", "/data/groups/digital_twin/records/runs/semantics_zones_anomalies/anomaly_scene_combined_v1__20261005T064357Z__apmc5__35e4d9/attempt/outputs"))  # sealed combined scene run of record
SCENE = knob("DT_TEAR_PROBE_SCENE", "jwst_combined_anomalies")
PRESET = knob("DT_TEAR_PROBE_PRESET", "sunshield_backlit")  # the tears' lighting preset in the run of record
VIEW_PRESET = knob("DT_TEAR_PROBE_VIEW_PRESET", "grazing_relief")  # lighting variant the tear views and their masks are named for
KEYS = knob("DT_TEAR_PROBE_KEYS", "A0517,A0518,A0519").split(",")  # the combined scene's tear damages
VIEW = knob("DT_TEAR_PROBE_VIEW", "closeup")
MATERIAL = knob("DT_TEAR_PROBE_MATERIAL", "/World/Looks/MeasuredMaterials/aluminised_kapton_membrane")  # the film material whose detail normal map is switched off
RGB_LEVEL = float(knob("DT_TEAR_PROBE_RGB_LEVEL", "2.0"))  # audit RGB level in 8-bit counts, as AUDIT_RGB_LEVEL
NORMAL_LEVEL = float(knob("DT_TEAR_PROBE_NORMAL_LEVEL", "1.0"))  # audit normals level, as AUDIT_NORMAL_LEVEL
DILATE_PX = int(knob("DT_TEAR_PROBE_DILATE_PX", "8"))  # audit mask dilation, as AUDIT_DILATE_PX
HEARTBEAT_S = float(knob("DT_TEAR_PROBE_HEARTBEAT_S", "60"))


def write_stage(path: Path, root: Path, normal_map: bool) -> Path:
    """A root that sublayers the recorded scene root, with the film's detail normal map strength set to zero when normal_map is False."""
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths = [str(root)]
    if not normal_map:
        stage = Usd.Stage.Open(layer)
        shader = next(UsdShade.Shader(p) for p in Usd.PrimRange(stage.GetPrimAtPath(MATERIAL)) if p.IsA(UsdShade.Shader))
        shader.CreateInput("geometry_normal_strength", Sdf.ValueTypeNames.Float).Set(0.0)
    layer.Save()
    return path


def main() -> int:
    started = time.perf_counter()
    job_id = os.environ.get("SLURM_JOB_ID", "")
    if not job_id or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("the probe renders in the pinned container and needs a Slurm GPU allocation")
    scene = SOURCE / "scenes" / SCENE
    renders_in = SOURCE / "renders"
    out = ATTEMPT / "outputs"
    stages, renders = out / "stages", out / "renders"
    stages.mkdir(parents=True, exist_ok=True)
    renders.mkdir(parents=True, exist_ok=True)
    print(f"[TEAR PROBE start] job={job_id} source={SOURCE} scene={SCENE} preset={PRESET} keys={KEYS} view={VIEW} material={MATERIAL}", flush=True)
    launches = {"healthy_a": ("healthy", True), "healthy_b": ("healthy", True), "combined": ("combined", True), "healthy_nomap": ("healthy", False), "combined_nomap": ("combined", False)}
    roots = {"healthy": scene / "healthy_scene.usda", "combined": scene / "anomaly_scene.usda"}
    recorded = next(line for line in (renders_in / f"capture_combined_{PRESET}.log").read_text(encoding="utf-8").splitlines() if "Passing the following args" in line)
    args = ast.literal_eval(recorded.split("application:", 1)[1].strip())  # the argv list the run of record's launch passed to Kit
    def arg(name):
        return args[args.index(name) + 1]
    reports = {}
    for tag, (state, normal_map) in launches.items():
        views = json.loads((renders_in / f"views_{state}_{PRESET}.json").read_text(encoding="utf-8"))
        keep = [v for v in views if v["name"].endswith("__calibration") or any(v["name"] == f"{state}__{VIEW_PRESET}__{k}_{VIEW}" for k in KEYS)]
        for v in keep:
            v["name"] = v["name"].replace(f"{state}__", f"{tag}__", 1)
        views_path = renders / f"views_{tag}.json"
        views_path.write_text(json.dumps(keep, indent=1), encoding="utf-8")
        root = write_stage(stages / f"{tag}.usda", roots[state], normal_map)
        report = renders / f"capture_report_{tag}.json"
        command = [container.PYTHON, "-m", "programs.capture_suite", "--stage", str(root), "--out-dir", str(renders), "--views", str(views_path), "--width", arg("--width"), "--height", arg("--height"),
                   "--total-spp", arg("--total-spp"), "--report", str(report), "--contract", arg("--contract"), "--exposure-mode", "fixed", "--exposure-calibration-view", f"{tag}__{PRESET}__calibration",
                   "--png", "container", "--exposure-time-s", arg("--exposure-time-s"), "--tonemap-op", arg("--tonemap-op"), "--film-iso", arg("--film-iso"), "--f-number", arg("--f-number"),
                   "--responsivity", arg("--responsivity"), "--srgb-to-gamma" if "--srgb-to-gamma" in args else "--no-srgb-to-gamma",
                   "--annotators", arg("--annotators"), "--semantic-types", arg("--semantic-types"), "--variant-settle-updates", arg("--variant-settle-updates")]
        launch = time.perf_counter()
        print(f"[TEAR PROBE launch] tag={tag} state={state} normal_map={normal_map} views={len(keep)} stage={root} log={renders / f'capture_{tag}.log'}", flush=True)
        container.run_step(command, log_path=renders / f"capture_{tag}.log", job_id=job_id, workdir=PACKAGE, mounts=(*container.default_mounts("tear_shading_probe"), (PACKAGE.parent, PACKAGE.parent)),
                           env={"DT_KIT_CONTRACT": arg("--contract"), "DT_CAPTURE_STAGE_RECORD": "relative"}, cache_name="tear_shading_probe", timeout_s=float("inf"), heartbeat_s=HEARTBEAT_S, check=True)
        reports[tag] = json.loads(report.read_text(encoding="utf-8")).get("status")
        print(f"[TEAR PROBE launch done] tag={tag} status={reports[tag]} seconds={time.perf_counter() - launch:.1f}", flush=True)

    def image(tag, key, suffix):
        return cp.asarray(plt.imread(renders / f"{tag}__{VIEW_PRESET}__{key}_{VIEW}__{suffix}.png")[..., :3], dtype=cp.float32)

    rows = []
    comparisons = {"noise": ("healthy_a", "healthy_b"), "damage": ("healthy_a", "combined"), "damage_nomap": ("healthy_nomap", "combined_nomap"), "map_effect_healthy": ("healthy_a", "healthy_nomap")}
    for key in KEYS:
        mask = cp.zeros(image("healthy_a", key, "rgb").shape[:2], dtype=bool)
        for p in sorted((scene / "masks").glob(f"{key}__*__{VIEW_PRESET}__{key}_{VIEW}__damage_mask.npy")):
            mask |= cp.asarray(np.load(p)).astype(bool)
        near = ndimage.binary_dilation(mask, iterations=DILATE_PX, brute_force=True) if bool(mask.any()) else mask
        for name, (a, b) in comparisons.items():
            rgb = cp.abs(image(b, key, "rgb") - image(a, key, "rgb")).max(axis=-1) > RGB_LEVEL / 255.0
            nrm = cp.abs(image(b, key, "normals") - image(a, key, "normals")).max(axis=-1) > NORMAL_LEVEL / 255.0
            rows.append({"key": key, "comparison": name, "a": a, "b": b, "mask_px": int(mask.sum()), "rgb_changed_px": int(rgb.sum()), "rgb_changed_outside_px": int((rgb & ~near).sum()),
                         "normals_changed_px": int(nrm.sum()), "normals_changed_outside_px": int((nrm & ~near).sum()), "frame_px": int(mask.size)})
            print(f"[TEAR PROBE compare] key={key} {name} ({a} vs {b}) rgb_outside={rows[-1]['rgb_changed_outside_px']} normals_outside={rows[-1]['normals_changed_outside_px']} mask_px={rows[-1]['mask_px']}", flush=True)
    summary = {"schema": "tear-shading-probe-v1", "source": str(SOURCE), "scene": SCENE, "preset": PRESET, "keys": KEYS, "view": VIEW, "material": MATERIAL, "reports": reports,
               "knobs": {"rgb_level": RGB_LEVEL, "normal_level": NORMAL_LEVEL, "dilate_px": DILATE_PX}, "rows": rows, "slurm_job": job_id, "elapsed_s": round(time.perf_counter() - started, 1),
               "stage_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(stages.glob("*.usda"))}}
    (out / "tear_shading_probe.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[TEAR PROBE done] reports={reports} rows={len(rows)} out={out / 'tear_shading_probe.json'} elapsed_s={summary['elapsed_s']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
