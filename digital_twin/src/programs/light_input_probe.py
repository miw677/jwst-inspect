#!/usr/bin/env python
"""Render a light-input fixture through the RTX path tracer once per case, so the raster arm's reading of a DistantLight's inputs is checked against the reference.

Each case sets or clears the light's intensity, angle, normalize, diffuse and specular inputs and the RTX UsdLux version
attribute on one DistantLight of an otherwise fixed stage, then accumulates the case's samples and writes HdrColor and
distance. An input a case leaves out is cleared to its schema fallback, which is how an unauthored input reaches RTX.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from programs import nvtxranges
from programs.exposure import ExposureSettings
from programs.kit_app import load_contract, render_iterations_for, shutdown, start, warm_up

REPORT_SCHEMA = "light_input_probe_v1"
SETTLE_UPDATES = int(os.environ.get("DT_PROBE_SETTLE_UPDATES", "8"))
# every input a case may set; anything a case omits is cleared so the schema fallback applies
MANAGED_INPUTS = {
    "inputs:intensity": "float", "inputs:exposure": "float", "inputs:angle": "float", "inputs:normalize": "bool",
    "inputs:diffuse": "float", "inputs:specular": "float", "omni:rtx:usdluxVersion": "int",
}


def apply_case(prim: Any, light: dict[str, Any]) -> dict[str, Any]:
    """Set each managed input the case names and clear every other one, returning what the prim holds afterwards."""
    from pxr import Sdf

    types = {"float": Sdf.ValueTypeNames.Float, "bool": Sdf.ValueTypeNames.Bool, "int": Sdf.ValueTypeNames.Int}
    unknown = sorted(set(light) - set(MANAGED_INPUTS))
    if unknown:
        raise ValueError(f"case sets inputs the probe does not manage: {unknown}")
    for name, kind in MANAGED_INPUTS.items():
        attr = prim.GetAttribute(name)
        if name in light:
            if not attr:
                attr = prim.CreateAttribute(name, types[kind], custom=name.startswith("omni:"))
            attr.Set({"float": float, "bool": bool, "int": int}[kind](light[name]))
        elif attr:
            if name.startswith("omni:"):
                prim.RemoveProperty(name)
            else:
                attr.Clear()
    held = {}
    for name in MANAGED_INPUTS:
        attr = prim.GetAttribute(name)
        value = attr.Get() if attr else None
        held[name] = {"value": value if not hasattr(value, "item") else value.item(), "authored": bool(attr and attr.HasAuthoredValue())}
    return held


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=None, help="Kit application contract; defaults to DT_KIT_CONTRACT")
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--light", required=True, help="prim path of the DistantLight every case edits")
    parser.add_argument("--camera", required=True, help="prim path of the authored fixture camera")
    parser.add_argument("--cases", type=Path, required=True, help="JSON list of {name, light: {input: value}}")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--spp", type=int, required=True)
    args = parser.parse_args()

    started = time.perf_counter()
    contract = load_contract(args.contract)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PROBE start] stage={args.stage} light={args.light} camera={args.camera} cases={len(cases)} px={args.width}x{args.height} spp={args.spp}", flush=True)
    app, kit_report = start(contract, tag="light_input_probe", require_extra=("omni.replicator.core",))
    results: list[dict[str, Any]] = []
    status, failure = "MEASURED", None

    def write_report() -> None:
        payload = {
            "schema": REPORT_SCHEMA, "status": status, "failure": failure, "stage": str(args.stage), "light": args.light, "camera": args.camera,
            "width": args.width, "height": args.height, "spp": args.spp, "settle_updates": SETTLE_UPDATES, "exposure": contract.get("exposure"),
            "cases": results, "kit": kit_report, "nvtx": nvtxranges.summary(), "elapsed_s": round(time.perf_counter() - started, 3),
        }
        temporary = args.report.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
        temporary.replace(args.report)
        print(f"[PROBE report] path={args.report} status={status} cases={len(results)}/{len(cases)}", flush=True)

    try:
        _run_cases(app, contract, args, cases, results)
    except Exception as exc:
        status, failure = "FAILED", f"{type(exc).__name__}: {exc}"
        write_report()
        raise
    write_report()
    shutdown(app)
    return 0


def _run_cases(app: Any, contract: dict[str, Any], args: argparse.Namespace, cases: list[dict[str, Any]], results: list[dict[str, Any]]) -> None:
    import omni.replicator.core as rep
    import omni.usd

    from programs import exposure as exposure_control

    with nvtxranges.annotate("stage_load"):
        omni.usd.get_context().open_stage(str(args.stage))
        for _ in range(int(contract.get("stage_settle_updates", 60))):
            app.update()
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(args.light)
    if not prim or prim.GetTypeName() != "DistantLight":
        raise RuntimeError(f"{args.light} is not a DistantLight on the opened stage (type {prim.GetTypeName() if prim else 'absent'})")
    if not stage.GetPrimAtPath(args.camera):
        raise RuntimeError(f"the fixture camera {args.camera} is absent from the opened stage")
    with nvtxranges.annotate("render_product_create"):
        product = rep.create.render_product(args.camera, (args.width, args.height))
        annotators = {name: rep.AnnotatorRegistry.get_annotator(name) for name in ("HdrColor", "distance_to_camera", "rgb")}
        for annotator in annotators.values():
            annotator.attach([product])

    def step_once() -> None:
        rep.orchestrator.step(rt_subframes=1)

    warm_up(step_once, lambda: np.asarray(annotators["rgb"].get_data()), minimum_steps=int(contract.get("warmup_steps", 2)), tag="PROBE")
    exposure_control.apply(ExposureSettings(**{key: contract["exposure"][key] for key in ("tonemap_op", "film_iso", "f_number", "responsivity", "srgb_to_gamma", "exposure_time_s")}))
    iterations = render_iterations_for(args.spp)
    for index, case in enumerate(cases, start=1):
        case_started = time.perf_counter()
        held = apply_case(prim, case["light"])
        for _ in range(SETTLE_UPDATES):
            app.update()
        with nvtxranges.annotate("rtx_render"):
            for _ in range(iterations):
                step_once()
        with nvtxranges.annotate("gpu_to_cpu"):
            hdr = np.asarray(annotators["HdrColor"].get_data()).astype(np.float32)
            distance = np.asarray(annotators["distance_to_camera"].get_data()).astype(np.float32)
        buffers = {}
        for name, array in (("HdrColor", hdr), ("distance_to_camera", distance)):
            path = args.out_dir / f"{case['name']}__{name}.npy"
            np.save(path, array)
            buffers[name] = {"path": path.name, "shape": list(array.shape), "dtype": str(array.dtype), "sha256": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()}
        finite = np.isfinite(hdr[..., :3])
        results.append({"name": case["name"], "light": case["light"], "held": held, "buffers": buffers, "hdr_max": float(hdr[..., :3][finite].max()), "elapsed_s": round(time.perf_counter() - case_started, 3)})
        print(f"[PROBE case] {index}/{len(cases)} name={case['name']} light={case['light']} hdr_max={results[-1]['hdr_max']:.5g} iterations={iterations} elapsed_s={results[-1]['elapsed_s']:.1f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
