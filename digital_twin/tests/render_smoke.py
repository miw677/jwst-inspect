#!/usr/bin/env python
"""Prove the render side works inside an allocation: kit_probe, a labelled two-view capture with an exposure probe, and a two-arm LOD sweep.

Run from a JupyterHub batch profile terminal, or from inside any existing allocation:

    python tests/render_smoke.py

It authors a tiny stage under /data/scratch/$USER (two cubes with UsdSemantics class labels, one distant light),
runs kit_probe, then capture_suite at 256x256 with two views, an exposure probe and the two-class requirement, then
lod_sweep with two arms, one camera, two repeats and a 64,128 ladder. If the sweep reports the multi-stage session
as unsupported, it reruns one arm per process and records that the host fallback is the path to use. Exit status
is 0 only when every assertion holds; the JSON verdict names what failed otherwise.
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from dtlib import allocation, container, kitcontract, report
from programs.exposure import ExposureSettings
from programs.lod_sweep import MULTI_STAGE_MESSAGE

DEFAULT_EXPERIENCE = "/isaac-sim/apps/isaacsim.exp.base.kit"


def author_stage(path: Path, *, cube_offset_m: float = 0.0) -> Path:
    """Two labelled cubes on a Z-up metre stage with one distant light; the offset moves the second cube for the candidate arm."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdSemantics

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(stage, "/World/Environment")
    for name, label, position in (("CubeA", "a", (-1.2, 0.0, 0.0)), ("CubeB", "b", (1.2 + cube_offset_m, 0.0, 0.0))):
        cube = UsdGeom.Cube.Define(stage, f"/World/{name}")
        cube.GetSizeAttr().Set(1.5)
        UsdGeom.XformCommonAPI(cube.GetPrim()).SetTranslate(Gf.Vec3d(*position))
        UsdSemantics.LabelsAPI.Apply(cube.GetPrim(), "class").CreateLabelsAttr([label])
        cube.GetPrim().CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(label)
        cube.GetDisplayColorAttr().Set([Gf.Vec3f(0.8, 0.6, 0.2) if label == "a" else Gf.Vec3f(0.3, 0.5, 0.9)])
    light = UsdLux.DistantLight.Define(stage, "/World/Sun")
    light.GetIntensityAttr().Set(3000.0)
    light.GetAngleAttr().Set(0.53)
    # The light travels toward +y and down, so it lights the faces the -y cameras look at; the other sign lit only the far faces and rendered black.
    UsdGeom.XformCommonAPI(light.GetPrim()).SetRotate(Gf.Vec3f(50.0, -20.0, 0.0))
    stage.GetRootLayer().Save()
    return path


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"expected JSON absent: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def expected_frame_count(payload: dict[str, Any]) -> int:
    """Frames one sweep invocation should have rendered, read off what that invocation reports it did.

    Every arm renders each camera at each rung the requested number of times. The reference arm additionally
    renders one anchor frame per camera whenever an anchor was configured, because the noise floor falls back
    to the convergence residual against that anchor when the repeat spread is zero.
    """
    arms = len(payload.get("arms") or [])
    cameras = len(payload.get("cameras") or [])
    rungs = len(payload.get("spp_ladder") or [])
    repeats = int(payload.get("repeats") or 0)
    anchored = payload.get("floor_anchor_spp") is not None
    return arms * cameras * rungs * repeats + (cameras if anchored else 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, default=container.DEFAULT_IMAGE)
    parser.add_argument("--experience", default=DEFAULT_EXPERIENCE)
    parser.add_argument("--timeout-s", type=float, default=1800.0, help="ceiling per container step")
    parser.add_argument("--work-dir", type=Path, default=Path("/data/scratch") / getpass.getuser() / "render_smoke", help="where the stage, frames and logs are written")
    parser.add_argument("--size", type=int, default=256, help="square frame size in pixels")
    parser.add_argument("--total-spp", type=int, default=128)
    parser.add_argument("--exposure-time-s", type=float, default=0.02)
    parser.add_argument("--report", type=Path, default=None, help="optional path for the JSON verdict")
    parser.add_argument("--keep", action="store_true", help="keep the work directory on success")
    args = parser.parse_args(argv)

    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    work = args.work_dir / stamp
    work.mkdir(parents=True, exist_ok=True)
    stage = report.start("RENDER SMOKE", image=args.image.name, work=work, size=args.size, total_spp=args.total_spp, timeout_s=args.timeout_s)

    granted = allocation.detect()
    stage.step(phase="parent", job_id=granted.job_id or "absent", shards=granted.shards, budget_mib=granted.budget_mib)
    if not granted.in_allocation:
        report.blocked("RENDER SMOKE", "no_parent_allocation", hint="start from a JupyterHub batch profile so a step has a parent")
        return 2

    exposure = ExposureSettings(exposure_time_s=args.exposure_time_s)
    contract = kitcontract.build(exposure=exposure, denoiser=False, experience=args.experience)
    contract_path = work / "kit_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    reference_stage = author_stage(work / "smoke_reference.usda")
    candidate_stage = author_stage(work / "smoke_candidate.usda", cube_offset_m=0.3)
    views = [
        {"name": "front", "position": [0.0, -6.0, 2.0], "look_at": [0.0, 0.0, 0.0]},
        {"name": "side", "position": [5.0, -3.0, 2.5], "look_at": [0.0, 0.0, 0.0], "ev": -1.0},
    ]
    views_path = work / "views.json"
    views_path.write_text(json.dumps(views, indent=2) + "\n", encoding="utf-8")
    stage.step(phase="authored", reference=reference_stage.name, candidate=candidate_stage.name, views=len(views), contract=contract_path.name)

    verdict: dict[str, Any] = {"work": str(work), "contract": str(contract_path), "steps": {}, "assertions": {}}
    env = {"DT_KIT_CONTRACT": str(contract_path)}

    def run(name: str, argv_step: list[str], cache_name: str) -> container.StepResult:
        log = work / f"{name}.log"
        try:
            result = container.run_step(argv_step, log_path=log, image=args.image, timeout_s=args.timeout_s, env=env, check=False, cache_name=cache_name)
        except container.ContainerError as exc:
            verdict["steps"][name] = {"returncode": None, "error": str(exc), "log": str(log)}
            raise
        verdict["steps"][name] = {"returncode": result.returncode, "elapsed_s": round(result.elapsed_s, 1), "log": str(log)}
        return result

    try:
        probe_out = work / "kit_probe.json"
        probe_step = run("kit_probe", [container.PYTHON, "-m", "programs.kit_probe", "--contract", str(contract_path), "--out", str(probe_out)], "kit_probe")
    except container.ContainerError as exc:
        report.blocked("RENDER SMOKE", "step_refused", detail=str(exc))
        return 3
    # The report each program writes before Kit closes is the verdict; the exit code of a close killed by its guard is not.
    if not probe_out.is_file():
        stage.done("FAILED", step="kit_probe", returncode=probe_step.returncode, log=str(probe_step.log_path))
        return 4
    probe = read_json(probe_out)
    verdict["probe"] = {k: probe.get(k) for k in ("pil", "pynvml", "nvidia_smi", "usd_semantics", "replicator", "render_settings", "memory", "tonemap_op_name")}
    png_mode = "container" if probe["pil"]["importable"] else "host"
    stage.step(phase="probe", pil=probe["pil"]["importable"], pynvml=probe["pynvml"]["importable"], nvidia_smi=probe["nvidia_smi"]["available"], usd_semantics=probe["usd_semantics"]["importable"], tonemap=probe.get("tonemap_op_name"), png_mode=png_mode)

    capture_dir = work / "capture"
    capture_report = capture_dir / "capture_report.json"
    capture_argv = [
        container.PYTHON, "-m", "programs.capture_suite",
        "--stage", str(reference_stage), "--out-dir", str(capture_dir), "--views", str(views_path),
        "--width", str(args.size), "--height", str(args.size), "--total-spp", str(args.total_spp),
        "--report", str(capture_report), "--contract", str(contract_path),
        "--exposure-mode", "ladder", "--exposure-time-s", str(args.exposure_time_s), "--exposure-calibration-view", "front", "--exposure-scope", "set", "--exposure-probe", "--require-semantic-classes", "2",
        "--png", png_mode, "--exposure-depth-background-factor", "3.0",
    ]
    try:
        capture_step = run("capture_suite", capture_argv, "capture_suite")
    except container.ContainerError as exc:
        report.blocked("RENDER SMOKE", "step_refused", detail=str(exc))
        return 3
    capture_payload = read_json(capture_report) if capture_report.is_file() else {}
    verdict["capture"] = {"status": capture_payload.get("status"), "failure": capture_payload.get("failure"), "views": capture_payload.get("views"), "probe": (capture_payload.get("exposure") or {}).get("probe"), "memory_peak": capture_payload.get("memory_peak")}
    if capture_payload.get("status") != "MEASURED":
        stage.done("FAILED", step="capture_suite", returncode=capture_step.returncode, failure=capture_payload.get("failure"), log=str(capture_step.log_path))
        _write_verdict(args.report, verdict)
        return 4
    assertions = verdict["assertions"]
    assertions["capture_measured"] = capture_payload.get("status") == "MEASURED" and capture_payload.get("views") == len(views)
    ladders = (capture_payload.get("exposure") or {}).get("ladders") or {}
    chosen = ((ladders.get("front") or {}).get("chosen") or {})
    assertions["ladder_reached_band"] = bool((ladders.get("front") or {}).get("reached_band"))
    sweep_exposure_time_s = float(chosen.get("exposure_time_s", args.exposure_time_s))
    verdict["capture"]["ladder"] = {"reached_band": assertions["ladder_reached_band"], "chosen_exposure_time_s": sweep_exposure_time_s, "points": len((ladders.get("front") or {}).get("points", []))}
    probe_result = (capture_payload.get("exposure") or {}).get("probe") or {}
    assertions["probe_responded"] = bool(probe_result.get("responded")) and not probe_result.get("inconclusive")
    classes_ok, pngs_ok, labels_ok, intrinsics_ok = True, True, True, True
    for record in capture_payload.get("captures", []):
        semantic = record.get("semantic") or {}
        classes_ok &= len(semantic.get("classes_present", [])) >= 2
        for entry in record.get("buffers", {}).values():
            if entry.get("png") and png_mode == "container":
                pngs_ok &= (capture_dir / entry["png"]).is_file()
        labels_ok &= bool(record.get("labels_json")) and (capture_dir / record["labels_json"]).is_file()
        intrinsics_ok &= bool((record.get("camera_intrinsics") or {}).get("crosscheck", {}).get("agrees"))
    assertions["semantic_classes_at_least_2"] = classes_ok
    assertions["pngs_written"] = pngs_ok
    assertions["labels_json_written"] = labels_ok
    assertions["intrinsics_crosscheck"] = intrinsics_ok
    stage.step(phase="capture", **assertions)

    sweep_dir = work / "sweep"
    sweep_report = sweep_dir / "lod_sweep.json"
    sweep_common = [
        "--cameras", str(views_path), "--repeats", "2", "--spp-ladder", "64,128", "--width", str(args.size), "--height", str(args.size),
        "--denoiser", "off", "--fidelity-threshold", "0.02", "--detect-ratio", "3.0", "--exposure-mode", "fixed", "--exposure-time-s", str(sweep_exposure_time_s),
        "--png", png_mode, "--contract", str(contract_path),
    ]
    sweep_argv = [container.PYTHON, "-m", "programs.lod_sweep", "--arm", f"ref={reference_stage}", "--arm", f"cand={candidate_stage}", *sweep_common, "--out-dir", str(sweep_dir), "--report", str(sweep_report)]
    try:
        sweep_step = run("lod_sweep", sweep_argv, "lod_sweep")
    except container.ContainerError as exc:
        report.blocked("RENDER SMOKE", "step_refused", detail=str(exc))
        return 3
    sweep_payload = read_json(sweep_report) if sweep_report.is_file() else {}
    multi_stage = "one_process_multi_arm"
    frames = list(sweep_payload.get("frames", []))
    sweep_payloads = [sweep_payload]
    if sweep_payload.get("status") != "MEASURED" and MULTI_STAGE_MESSAGE in str(sweep_payload.get("failure", "")):
        multi_stage = "one_process_per_arm"
        stage.note("multi-stage session unsupported; rerunning one arm per process", failure=sweep_payload.get("failure"))
        frames = []
        sweep_payloads = []
        for arm_name, arm_stage in (("ref", reference_stage), ("cand", candidate_stage)):
            arm_dir = work / f"sweep_{arm_name}"
            arm_report = arm_dir / "lod_sweep.json"
            arm_argv = [container.PYTHON, "-m", "programs.lod_sweep", "--arm", f"{arm_name}={arm_stage}", "--reference", arm_name, *sweep_common, "--out-dir", str(arm_dir), "--report", str(arm_report)]
            try:
                arm_step = run(f"lod_sweep_{arm_name}", arm_argv, "lod_sweep")
            except container.ContainerError as exc:
                report.blocked("RENDER SMOKE", "step_refused", detail=str(exc))
                return 3
            arm_payload = read_json(arm_report) if arm_report.is_file() else {}
            if arm_payload.get("status") != "MEASURED":
                stage.done("FAILED", step=f"lod_sweep_{arm_name}", returncode=arm_step.returncode, failure=arm_payload.get("failure"), log=str(arm_step.log_path))
                _write_verdict(args.report, verdict)
                return 4
            frames.extend(arm_payload.get("frames", []))
            sweep_payloads.append(arm_payload)
    elif sweep_payload.get("status") != "MEASURED":
        stage.done("FAILED", step="lod_sweep", returncode=sweep_step.returncode, failure=sweep_payload.get("failure"), log=str(sweep_step.log_path))
        _write_verdict(args.report, verdict)
        return 4
    expected_frames = sum(expected_frame_count(payload) for payload in sweep_payloads)
    assertions["sweep_frames_complete"] = len(frames) == expected_frames
    assertions["sweep_memory_reported"] = all("device_memory" in f for f in frames)
    verdict["sweep"] = {"session_mode": multi_stage, "frames": len(frames), "expected_frames": expected_frames, "kit_sessions": sweep_payload.get("kit_sessions")}
    stage.step(phase="sweep", session_mode=multi_stage, frames=len(frames), expected=expected_frames)

    verdict["ok"] = all(assertions.values())
    _write_verdict(args.report, verdict)
    if not verdict["ok"]:
        failed = [k for k, v in assertions.items() if not v]
        stage.done("FAILED", failed=",".join(failed), work=str(work))
        return 5
    stage.done("MEASURED", session_mode=multi_stage, png_mode=png_mode, classes_ok=classes_ok, probe_responded=assertions["probe_responded"], frames=len(frames), work=str(work))
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 0


def _write_verdict(path: Path | None, verdict: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(verdict, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    sys.exit(main())
