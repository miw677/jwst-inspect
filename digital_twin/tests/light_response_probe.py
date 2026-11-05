#!/usr/bin/env python
"""Drive programs.light_response against the failed calibration gate's own parameters and derive the renderer's actual response model.

Run from inside any allocation:

    python tests/light_response_probe.py --gate-report runs/<run>/reports/lighting_calibration_v1.json

The driver reads the failed gate report and its composed calibration layer, so every light and exposure parameter
comes from the stored artifact rather than from memory. It then runs the in-container probe, which sweeps one
parameter at a time around the gate's settings, and reduces the sweep into scaling factors: how the measurement
responds to exposure time, ISO, f-number, responsivity, light intensity, the normalize flag, the source angle and the
tonemap operator. Those factors say whether HdrColor under Clamp is still exposure-scaled, and what constant maps the
authored illuminance into the buffer.
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import json
import math
import sys
from pathlib import Path
from typing import Any

from dtlib import allocation, container, kitcontract, report
from programs.exposure import ExposureSettings

DEFAULT_EXPERIENCE = "/isaac-sim/apps/isaacsim.exp.base.kit"


def read_gate(path: Path) -> dict[str, Any]:
    """Load the failed gate report and pull the composed Sun attributes out of its calibration layer."""
    gate = json.loads(path.read_text(encoding="utf-8"))
    from pxr import Usd, UsdLux

    stage = Usd.Stage.Open(gate["layer"])
    sun = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Environment/Sun"))
    if not sun:
        raise RuntimeError(f"no /World/Environment/Sun in {gate['layer']}; the gate layer changed shape")
    gate["sun_intensity"] = float(sun.GetIntensityAttr().Get())
    gate["sun_angle_deg"] = float(sun.GetAngleAttr().Get())
    gate["sun_normalize"] = bool(sun.GetNormalizeAttr().Get())
    return gate


def scaling(cases: dict[str, dict[str, Any]], name: str, base: float) -> float | None:
    """Measured ratio of a sweep case against the base case, or None when the case is absent."""
    row = cases.get(name)
    if row is None or base == 0.0:
        return None
    return row["measured_mean"] / base


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate-report", type=Path, required=True, help="lighting_calibration_v1.json from the failed chain run")
    parser.add_argument("--image", type=Path, default=container.DEFAULT_IMAGE)
    parser.add_argument("--experience", default=DEFAULT_EXPERIENCE)
    parser.add_argument("--exposure-time-s", type=float, default=0.02, help="fixed exposure time the gate declared")
    parser.add_argument("--film-iso", type=float, default=100.0)
    parser.add_argument("--f-number", type=float, default=5.0)
    parser.add_argument("--responsivity", type=float, default=1.0)
    parser.add_argument("--tonemap-op", type=int, default=None, help="defaults to the operator recorded in the gate report")
    parser.add_argument("--denoiser", action=argparse.BooleanOptionalAction, default=True, help="match the gate's render contract")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    parser.add_argument("--work-dir", type=Path, default=Path("/data/scratch") / getpass.getuser() / "light_response")
    args = parser.parse_args(argv)

    gate = read_gate(args.gate_report)
    tonemap_op = int(gate["tonemap_op"]) if args.tonemap_op is None else int(args.tonemap_op)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    work = args.work_dir / stamp
    work.mkdir(parents=True, exist_ok=True)
    stage = report.start(
        "LIGHT RESPONSE PROBE",
        gate_ratio=f"{gate['ratio']:.6f}",
        intensity=f"{gate['sun_intensity']:,.1f}",
        angle_deg=gate["sun_angle_deg"],
        reflectance=gate["reflectance"],
        tonemap_op=tonemap_op,
        work=str(work),
    )

    granted = allocation.detect()
    stage.step(phase="parent", job_id=granted.job_id or "absent", shards=granted.shards, budget_mib=granted.budget_mib)
    if not granted.in_allocation:
        report.blocked("LIGHT RESPONSE PROBE", "no_parent_allocation", hint="submit via archive/m2_weeks_01_06/run_week.sbatch or run from a JupyterHub batch profile")
        return 2

    exposure = ExposureSettings(
        tonemap_op=tonemap_op,
        film_iso=args.film_iso,
        f_number=args.f_number,
        responsivity=args.responsivity,
        srgb_to_gamma=True,
        exposure_time_s=args.exposure_time_s,
    )
    contract = kitcontract.build(exposure=exposure, denoiser=bool(args.denoiser), experience=args.experience)
    contract_path = work / "kit_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    probe_report = work / "light_response.json"
    step_argv = [
        container.PYTHON, "-m", "programs.light_response",
        "--contract", str(contract_path), "--out", str(probe_report),
        "--intensity", str(gate["sun_intensity"]), "--angle-deg", str(gate["sun_angle_deg"]), "--reflectance", str(gate["reflectance"]),
        "--width", str(args.size), "--height", str(args.size), "--spp", str(args.spp),
    ]
    stage.step(phase="launch", report=str(probe_report), log=str(work / "light_response.log"))
    try:
        step = container.run_step(step_argv, log_path=work / "light_response.log", image=args.image, timeout_s=args.timeout_s, env={"DT_KIT_CONTRACT": str(contract_path)}, check=False, cache_name="light_response")
    except container.ContainerError as exc:
        report.blocked("LIGHT RESPONSE PROBE", "step_refused", detail=str(exc))
        return 3
    if not probe_report.is_file():
        stage.done("FAILED", returncode=step.returncode, log=str(step.log_path))
        return 4
    payload = json.loads(probe_report.read_text(encoding="utf-8"))
    if payload.get("status") != "MEASURED":
        stage.done("FAILED", failure=payload.get("failure"), returncode=step.returncode, log=str(step.log_path))
        return 4

    cases = {row["name"]: row for row in payload["cases"]}
    base = cases["base"]["measured_mean"]
    expected = float(gate["sun_intensity"]) * float(gate["reflectance"]) / math.pi
    factors = {
        "base_over_expected": base / expected if expected else None,
        "time_x2": scaling(cases, "time_x2", base),
        "time_x0_5": scaling(cases, "time_x0_5", base),
        "iso_x2": scaling(cases, "iso_x2", base),
        "fnumber_x0_7071": scaling(cases, "fnumber_x0_7071", base),
        "responsivity_x2": scaling(cases, "responsivity_x2", base),
        "intensity_x0_5": scaling(cases, "intensity_x0_5", base),
        "normalize_off": scaling(cases, "normalize_off", base),
        "angle_zero": scaling(cases, "angle_zero", base),
        "angle_x10": scaling(cases, "angle_x10", base),
        "op_linear": scaling(cases, "op_linear", base),
        "emissive_ref": scaling(cases, "emissive_ref", base),
        "emissive_x0_5": scaling(cases, "emissive_x0_5", base),
    }
    for name, value in factors.items():
        row = cases.get(name, cases["base"])
        print(f"[PROBE factor] {name}={value if value is None else f'{value:.6f}'} measured={row['measured_mean']:,.4f} std={row['measured_std']:.4f}", flush=True)

    verdict = {
        "gate_report": str(args.gate_report),
        "gate_ratio": gate["ratio"],
        "expected_base_nits": expected,
        "measured_base": base,
        "factors": factors,
        "cases": payload["cases"],
        "contract": str(contract_path),
        "probe_report": str(probe_report),
        "elapsed_s": payload.get("elapsed_s"),
    }
    verdict_path = work / "verdict.json"
    verdict_path.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    exposure_scaled = any(v is not None and abs(v - 1.0) > 0.05 for v in (factors["time_x2"], factors["iso_x2"], factors["fnumber_x0_7071"], factors["responsivity_x2"]))
    stage.done(
        "MEASURED",
        base_over_expected=f"{factors['base_over_expected']:.6f}",
        exposure_scaled=exposure_scaled,
        intensity_linear=f"{factors['intensity_x0_5']}",
        normalize_off=f"{factors['normalize_off']}",
        emissive_ref=f"{factors['emissive_ref']}",
        verdict=str(verdict_path),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
