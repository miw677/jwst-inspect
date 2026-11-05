#!/usr/bin/env python
"""Pair the RTX path tracer and the rasterized arm on a light-input fixture, one DistantLight whose inputs change per case.

A Lambert plate under a suspended plank shows the light's diffuse response and its penumbra; two metallic plates, each
tilted so its centre is the mirror point between the light and the camera, show the specular highlight. The cases take
their inputs from real stages: the release Sun (angle, normalize) and Group 3's inspection fill (angle, specular,
diffuse, normalize left unauthored). Every case renders through the RTX path tracer in one Kit session and through
the raster arm, and the comparison reads each renderer's response to an input as a ratio to its own base case.

    python tools/light_input_fixture.py author  --attempt <root>
    python tools/light_input_fixture.py rtx     --attempt <root>     # inside a GPU allocation
    python tools/light_input_fixture.py raster  --attempt <root>     # inside a GPU allocation, raster environment
    python tools/light_input_fixture.py compare --attempt <root>     # inside a GPU allocation, raster environment
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from dtlib.config import Registry, as_float_list  # noqa: E402

SCHEMA = "light_input_fixture_v1"
LIGHT_PATH = "/World/Light"
CAMERA_PATH = "/World/FixtureCamera"
PLATES = ("DiffusePlate", "GlossA", "GlossB")
# a raster variant (a knob ladder, say) writes beside the default raster output under its own tag, against the same RTX frames
TAG = os.environ.get("DT_LIF_RASTER_TAG", "")
SUFFIX = f"_{TAG}" if TAG else ""


def registry() -> Registry:
    """The fixture's knobs over the shared pipeline layer, every value overridable as DT_<NAME>."""
    return Registry("light_input_fixture", [PACKAGE_ROOT / "config/common/pipeline.yaml", PACKAGE_ROOT / "config/experiments/light_inputs_v1.yaml"])


def resolve(reg: Registry) -> dict[str, Any]:
    """Resolve every fixture parameter once, in one place."""
    k: dict[str, Any] = {}
    k["reference_stage"] = (PACKAGE_ROOT / str(reg("LIF_REFERENCE_STAGE", ""))).resolve()
    k["reference_light"] = str(reg("LIF_REFERENCE_LIGHT", ""))
    k["sun_stage"] = Path(str(reg("LIF_SUN_STAGE", "")))
    k["sun_light"] = str(reg("LIF_SUN_LIGHT", ""))
    k["usdlux_version"] = int(reg("LIF_USDLUX_VERSION", 2505))
    k["diffuse_probe"] = float(reg("LIF_DIFFUSE_PROBE", 0.5))
    k["angle_factors"] = as_float_list(reg("LIF_ANGLE_FACTORS", "0.5,2", str))
    k["profile_bin_deg"] = float(reg("LIF_PROFILE_BIN_DEG", 0.25))
    k["elevation_deg"] = float(reg("LIF_ELEVATION_DEG", 50.0))
    k["camera_distance_m"] = float(reg("LIF_CAMERA_DISTANCE_M", 8.0))
    k["focal_mm"] = float(reg("LIF_FOCAL_MM", 18.0))
    k["aperture_mm"] = float(reg("LIF_APERTURE_MM", 20.955))
    k["width"] = int(reg("LIF_WIDTH", 1280))
    k["height"] = int(reg("LIF_HEIGHT", 960))
    k["spp"] = int(reg("LIF_SPP", 1024))
    k["exposure_time_s"] = float(reg("LIF_EXPOSURE_TIME_S", 0.02))
    k["denoiser"] = bool(reg("LIF_DENOISER", False))
    k["albedo"] = float(reg("LIF_ALBEDO", 0.5))
    k["plank_height_m"] = float(reg("LIF_PLANK_HEIGHT_M", 1.0))
    k["plank_width_m"] = float(reg("LIF_PLANK_WIDTH_M", 0.6))
    k["plank_half_length_m"] = float(reg("LIF_PLANK_HALF_LENGTH_M", 1.5))
    k["plank_thickness_m"] = float(reg("LIF_PLANK_THICKNESS_M", 0.02))
    k["diffuse_centre_x_m"] = float(reg("LIF_DIFFUSE_CENTRE_X_M", 2.6))
    k["diffuse_half_x_m"] = float(reg("LIF_DIFFUSE_HALF_X_M", 1.7))
    k["diffuse_half_y_m"] = float(reg("LIF_DIFFUSE_HALF_Y_M", 1.0))
    k["profile_bin_m"] = float(reg("LIF_PROFILE_BIN_M", 0.01))
    k["gloss_roughness"] = as_float_list(reg("LIF_GLOSS_ROUGHNESS", "0.15,0.4", str))
    k["gloss_f0"] = float(reg("LIF_GLOSS_F0", 0.9))
    k["gloss_plate_m"] = float(reg("LIF_GLOSS_PLATE_M", 1.6))
    k["gloss_offset_m"] = float(reg("LIF_GLOSS_OFFSET_M", 1.8))
    k["erode_px"] = int(reg("LIF_ERODE_PX", 2))
    k["lit_margin_m"] = float(reg("LIF_LIT_MARGIN_M", 0.35))
    k["clipping"] = as_float_list(reg("LIF_CLIPPING", "0.1,100", str))
    k["step_timeout_s"] = float(reg("LIF_STEP_TIMEOUT_S", 3600.0))
    k["reference_environment"] = str(reg("LIF_REFERENCE_ENVIRONMENT", "/World/Environment"))
    k["scene_wrapper"] = str(reg("LIF_SCENE_WRAPPER", ""))
    k["scene_views"] = str(reg("LIF_SCENE_VIEWS", ""))
    k["published_program"] = str(reg("LIF_PUBLISHED_PROGRAM", ""))
    k["scene_width"] = int(reg("LIF_SCENE_WIDTH", 1920))
    k["scene_height"] = int(reg("LIF_SCENE_HEIGHT", 1080))
    k["scene_clipping"] = str(reg("LIF_SCENE_CLIPPING", "0.5,2000"))
    k["scene_timed_renders"] = int(reg("LIF_SCENE_TIMED_RENDERS", 3))
    k["exposure"] = {
        "tonemap_op": int(reg("EXPOSURE_TONEMAP_OP", 1)), "film_iso": float(reg("EXPOSURE_FILM_ISO", 100.0)), "f_number": float(reg("EXPOSURE_F_NUMBER", 5.0)),
        "responsivity": float(reg("EXPOSURE_RESPONSIVITY", 1.0)), "srgb_to_gamma": bool(reg("EXPOSURE_SRGB_TO_GAMMA", True)), "exposure_time_s": k["exposure_time_s"],
    }
    k["kit_experience"] = str(reg("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit"))
    k["config_hash"] = reg.freeze()
    if len(k["gloss_roughness"]) != 2:
        raise ValueError(f"LIF_GLOSS_ROUGHNESS needs two values, got {k['gloss_roughness']}")
    return k


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_light_spec(stage_path: Path, light_path: str) -> dict[str, Any]:
    """The light's authored inputs on the composed stage, payloads unloaded; an input left to its schema fallback is absent, so an unauthored normalize stays visibly unauthored."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(stage_path), Usd.Stage.LoadNone)
    prim = stage.GetPrimAtPath(light_path) if stage else None
    if not prim:
        raise KeyError(f"{light_path} is not on the composed stage {stage_path}")
    authored = {}
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if (name.startswith("inputs:") or name.startswith("omni:rtx:")) and attr.HasAuthoredValue():
            value = attr.Get()
            authored[name] = value.item() if hasattr(value, "item") else (tuple(value) if hasattr(value, "__len__") and not isinstance(value, str) else value)
    return {"stage": str(stage_path), "sha256": sha256(stage_path), "light": light_path, "type": prim.GetTypeName(), "authored": authored}


def build_cases(k: dict[str, Any], sun: dict[str, Any], fill: dict[str, Any]) -> list[dict[str, Any]]:
    """The input sweep, every value read from the two reference lights except the probe multiplier and the RTX schema version."""
    intensity = float(fill["authored"]["inputs:intensity"])
    sun_angle = float(sun["authored"]["inputs:angle"])
    sun_normalize = bool(sun["authored"]["inputs:normalize"])
    fill_angle = float(fill["authored"]["inputs:angle"])
    fill_specular = float(fill["authored"].get("inputs:specular", 1.0))
    fill_diffuse = float(fill["authored"].get("inputs:diffuse", 1.0))
    if "inputs:normalize" in fill["authored"]:
        raise ValueError(f"the reference fill authors inputs:normalize={fill['authored']['inputs:normalize']}; the unauthored-normalize case needs a light that leaves it to the fallback")
    base = {"inputs:intensity": intensity}
    sun_inputs = {**base, "inputs:angle": sun_angle, "inputs:normalize": sun_normalize}
    fill_angle_only = {**base, "inputs:angle": fill_angle}
    version = {"omni:rtx:usdluxVersion": k["usdlux_version"]}
    cases = [
        ("sun_inputs", sun_inputs, "the release Sun's angle and normalize at the fill's intensity: every ratio's denominator"),
        ("delta", {**base, "inputs:angle": 0.0, "inputs:normalize": True}, "zero angle, the delta light the arm modelled before"),
        ("fill_angle_normalized", {**fill_angle_only, "inputs:normalize": True}, "the fill's angle with normalize on"),
        ("fill_angle_normalize_false", {**fill_angle_only, "inputs:normalize": False}, "the fill's angle with normalize authored off"),
        ("fill_angle_normalize_unauthored", dict(fill_angle_only), "the fill's angle with normalize left to the schema fallback"),
        ("sun_angle_normalize_false", {**base, "inputs:angle": sun_angle, "inputs:normalize": False}, "the Sun's angle with normalize authored off"),
        ("sun_specular_fill", {**sun_inputs, "inputs:specular": fill_specular}, "the Sun's inputs with the fill's specular multiplier"),
        ("sun_diffuse_probe", {**sun_inputs, "inputs:diffuse": k["diffuse_probe"]}, "the Sun's inputs with the probe diffuse multiplier"),
        ("fill_exact", {**fill_angle_only, "inputs:specular": fill_specular, "inputs:diffuse": fill_diffuse}, "the reference fill exactly as authored"),
        ("delta_usdlux", {**base, "inputs:angle": 0.0, "inputs:normalize": True, **version}, "zero angle under the RTX UsdLux version attribute"),
        ("sun_inputs_usdlux", {**sun_inputs, **version}, "the Sun's inputs under the RTX UsdLux version attribute"),
        ("sun_angle_normalize_false_usdlux", {**base, "inputs:angle": sun_angle, "inputs:normalize": False, **version}, "the Sun's angle, normalize off, under the version attribute"),
        ("fill_angle_normalized_usdlux", {**fill_angle_only, "inputs:normalize": True, **version}, "normalize on under the RTX UsdLux version attribute"),
        ("fill_angle_normalize_false_usdlux", {**fill_angle_only, "inputs:normalize": False, **version}, "normalize off under the RTX UsdLux version attribute"),
        ("fill_angle_normalize_unauthored_usdlux", {**fill_angle_only, **version}, "normalize left to the fallback under the version attribute"),
    ]
    # the fill's angle scaled tells a diameter reading from a radius reading, and a uniform disc from a peaked one
    for factor in k["angle_factors"]:
        tag = f"x{factor:g}".replace(".", "p")
        scaled = {**base, "inputs:angle": fill_angle * factor, "inputs:normalize": True}
        cases.append((f"fill_angle_{tag}_normalized", scaled, f"the fill's angle times {factor:g}, normalize on"))
        cases.append((f"fill_angle_{tag}_normalized_usdlux", {**scaled, **version}, f"the fill's angle times {factor:g}, normalize on, under the version attribute"))
    return [{"name": name, "light": light, "note": note} for name, light, note in cases]


def geometry(k: dict[str, Any]) -> dict[str, Any]:
    """Light direction, camera pose and every plate's frame, all derived from the knobs."""
    import numpy as np

    elevation = math.radians(k["elevation_deg"])
    toward = np.array([math.cos(elevation), 0.0, math.sin(elevation)])
    camera = k["camera_distance_m"] * np.array([-math.cos(elevation), 0.0, math.sin(elevation)])
    plates = {}
    # the Lambert plate sits where the plank's shadow falls, the plank above it toward the light
    shadow_shift = k["plank_height_m"] / math.tan(elevation)
    diffuse_centre = np.array([k["diffuse_centre_x_m"], 0.0, 0.0])
    plates["DiffusePlate"] = {"centre": diffuse_centre, "u": np.array([1.0, 0.0, 0.0]), "v": np.array([0.0, 1.0, 0.0]), "half": (k["diffuse_half_x_m"], k["diffuse_half_y_m"])}
    plank_centre = diffuse_centre + np.array([shadow_shift, 0.0, k["plank_height_m"]])
    for index, (name, sign) in enumerate((("GlossA", -1.0), ("GlossB", 1.0))):
        centre = np.array([0.0, sign * k["gloss_offset_m"], 0.0])
        view = camera - centre
        view /= np.linalg.norm(view)
        normal = toward + view
        normal /= np.linalg.norm(normal)
        u = np.cross([0.0, 1.0, 0.0], normal)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        half = k["gloss_plate_m"] / 2
        plates[name] = {"centre": centre, "u": u, "v": v, "half": (half, half), "roughness": k["gloss_roughness"][index]}
    return {"toward_light": toward, "camera": camera, "plates": plates, "plank_centre": plank_centre, "shadow_shift_m": shadow_shift}


def author_fixture(path: Path, k: dict[str, Any], geo: dict[str, Any], intensity: float, angle: float) -> None:
    """Author the fixture stage: plates and plank as meshes with no subdivision, preview materials, the light and the camera."""
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    def material(name: str, *, diffuse: float, metallic: float, roughness: float) -> UsdShade.Material:
        mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Preview")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(diffuse, diffuse, diffuse))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
        if metallic == 0.0:
            # a pure Lambert surface: the specular workflow with a black specular colour has no specular lobe
            shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
            shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    def mesh(name: str, points: list[Any], faces: list[list[int]], mat: UsdShade.Material) -> None:
        prim = UsdGeom.Mesh.Define(stage, f"/World/{name}")
        prim.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
        prim.CreateFaceVertexCountsAttr([len(f) for f in faces])
        prim.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
        prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        array = np.asarray(points, dtype=float)
        prim.CreateExtentAttr([Gf.Vec3f(*array.min(axis=0)), Gf.Vec3f(*array.max(axis=0))])
        prim.GetPrim().CreateAttribute("semantics:labels:class", Sdf.ValueTypeNames.TokenArray).Set([name])
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(mat)

    lambert = material("Lambert", diffuse=k["albedo"], metallic=0.0, roughness=1.0)
    for name, plate in geo["plates"].items():
        c, u, v, (hu, hv) = plate["centre"], plate["u"], plate["v"], plate["half"]
        corners = [c - hu * u - hv * v, c + hu * u - hv * v, c + hu * u + hv * v, c - hu * u + hv * v]
        mat = lambert if name == "DiffusePlate" else material(name, diffuse=k["gloss_f0"], metallic=1.0, roughness=plate["roughness"])
        mesh(name, corners, [[0, 1, 2, 3]], mat)
    # the plank: a box spanning the plate's width in y, thin in z, so its shadow edges run along y and the profile reads along x
    pc = geo["plank_centre"]
    half = np.array([k["plank_width_m"] / 2, k["plank_half_length_m"], k["plank_thickness_m"] / 2])
    signs = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
    box = [pc + half * np.asarray(s) for s in signs]
    mesh("Plank", box, [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], material("Plank", diffuse=0.02, metallic=0.0, roughness=1.0))

    light = UsdLux.DistantLight.Define(stage, LIGHT_PATH)
    # a DistantLight shines along its -Z, so +Z is turned onto the direction toward the light
    light.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 90.0 - k["elevation_deg"], 0.0))
    light.CreateIntensityAttr(float(intensity))
    light.CreateAngleAttr(float(angle))

    camera = UsdGeom.Camera.Define(stage, CAMERA_PATH)
    eye = Gf.Vec3d(*map(float, geo["camera"]))
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 0, 1)).GetInverse())
    camera.CreateFocalLengthAttr(k["focal_mm"])
    camera.CreateHorizontalApertureAttr(k["aperture_mm"])
    camera.CreateVerticalApertureAttr(k["aperture_mm"] * k["height"] / k["width"])
    camera.CreateClippingRangeAttr(Gf.Vec2f(*k["clipping"]))
    stage.GetRootLayer().Save()


def author_case_layer(path: Path, fixture: Path, case: dict[str, Any]) -> None:
    """A layer over the fixture that authors one case's inputs on the light and nothing else."""
    from pxr import Sdf, Usd

    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths.append(fixture.name)
    over = stage.OverridePrim(LIGHT_PATH)
    types = {"inputs:normalize": Sdf.ValueTypeNames.Bool, "omni:rtx:usdluxVersion": Sdf.ValueTypeNames.Int}
    for name, value in case["light"].items():
        kind = types.get(name, Sdf.ValueTypeNames.Float)
        over.CreateAttribute(name, kind, custom=name.startswith("omni:")).Set({Sdf.ValueTypeNames.Bool: bool, Sdf.ValueTypeNames.Int: int}.get(kind, float)(value))
    stage.GetRootLayer().Save()


def cmd_author(attempt: Path, k: dict[str, Any]) -> int:
    started = time.perf_counter()
    attempt.mkdir(parents=True, exist_ok=True)
    print(f"[LIF author] attempt={attempt} reference={k['reference_stage']}:{k['reference_light']} sun={k['sun_stage']}:{k['sun_light']} config_hash={k['config_hash'][:12]}", flush=True)
    fill = read_light_spec(k["reference_stage"], k["reference_light"])
    sun = read_light_spec(k["sun_stage"], k["sun_light"])
    print(f"[LIF references] fill_type={fill['type']} fill_authored={fill['authored']} sun_authored={sun['authored']}", flush=True)
    cases = build_cases(k, sun, fill)
    geo = geometry(k)
    stage_dir = attempt / "stages"
    stage_dir.mkdir(exist_ok=True)
    fixture = stage_dir / "fixture.usda"
    if fixture.exists():
        raise FileExistsError(f"{fixture} exists; an authored attempt is never re-authored in place")
    author_fixture(fixture, k, geo, cases[0]["light"]["inputs:intensity"], cases[0]["light"]["inputs:angle"])
    for case in cases:
        author_case_layer(stage_dir / f"case_{case['name']}.usda", fixture, case)
        print(f"[LIF case] name={case['name']} light={case['light']} note={case['note']}", flush=True)
    view = {"name": "fixture", "position": geo["camera"].tolist(), "look_at": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "focal_length_mm": k["focal_mm"], "horizontal_aperture_mm": k["aperture_mm"], "vertical_aperture_mm": k["aperture_mm"] * k["height"] / k["width"]}
    atomic_json(attempt / "views.json", [view])
    atomic_json(attempt / "cases.json", cases)
    plan = {
        "schema": SCHEMA, "knobs": {key: value for key, value in k.items() if key not in ("config_hash",)}, "config_hash": k["config_hash"], "references": {"fill": fill, "sun": sun},
        "geometry": {"toward_light": geo["toward_light"].tolist(), "camera": geo["camera"].tolist(), "plank_centre": geo["plank_centre"].tolist(), "shadow_shift_m": geo["shadow_shift_m"],
                     "plates": {name: {key: (value.tolist() if hasattr(value, "tolist") else value) for key, value in plate.items()} for name, plate in geo["plates"].items()}},
        "fixture": {"path": fixture.name, "sha256": sha256(fixture)}, "cases": [{"name": c["name"], "layer": f"case_{c['name']}.usda", "sha256": sha256(stage_dir / f"case_{c['name']}.usda")} for c in cases],
        "elapsed_s": time.perf_counter() - started,
    }
    atomic_json(attempt / "plan.json", plan)
    print(f"[LIF author done] fixture={fixture} sha256={plan['fixture']['sha256'][:16]} cases={len(cases)} elapsed_s={plan['elapsed_s']:.2f}", flush=True)
    return 0


def cmd_rtx(attempt: Path, k: dict[str, Any]) -> int:
    from dtlib import allocation, container, kitcontract
    from programs.exposure import ExposureSettings

    granted = allocation.detect()
    print(f"[LIF rtx] job_id={granted.job_id or 'absent'} shards={granted.shards} budget_mib={granted.budget_mib} image={container.DEFAULT_IMAGE}", flush=True)
    if not granted.in_allocation:
        raise RuntimeError("the RTX step needs a scheduled GPU allocation; run inside srun or sbatch")
    out = attempt / "rtx"
    report = out / "light_input_probe.json"
    if report.exists() and json.loads(report.read_text())["status"] == "MEASURED":
        print(f"[LIF rtx resume] report={report} age_s={time.time() - report.stat().st_mtime:,.0f}", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    contract = kitcontract.build(exposure=ExposureSettings(**k["exposure"]), denoiser=k["denoiser"], experience=k["kit_experience"])
    contract_path = out / "kit_contract.json"
    atomic_json(contract_path, contract)
    argv = [container.PYTHON, "-m", "programs.light_input_probe", "--contract", str(contract_path), "--stage", str(attempt / "stages/fixture.usda"), "--light", LIGHT_PATH, "--camera", CAMERA_PATH,
            "--cases", str(attempt / "cases.json"), "--out-dir", str(out), "--report", str(report), "--width", str(k["width"]), "--height", str(k["height"]), "--spp", str(k["spp"])]
    step = container.run_step(argv, log_path=out / "light_input_probe.log", timeout_s=k["step_timeout_s"], env={"DT_KIT_CONTRACT": str(contract_path)}, check=False, cache_name="light_input_probe")
    payload = json.loads(report.read_text()) if report.exists() else {}
    print(f"[LIF rtx done] returncode={step.returncode} status={payload.get('status')} cases={len(payload.get('cases', []))} log={out / 'light_input_probe.log'}", flush=True)
    return 0 if payload.get("status") == "MEASURED" else 1


def cmd_raster(attempt: Path, k: dict[str, Any]) -> int:
    program = PACKAGE_ROOT / "src/programs/nvdiffrast_capture.py"
    cases = json.loads((attempt / "cases.json").read_text())
    program_sha = sha256(program)
    knobs = {name: value for name, value in sorted(os.environ.items()) if name.startswith("DT_NVDR_")}
    print(f"[LIF raster] program={program} sha256={program_sha[:16]} tag={TAG or 'none'} knobs={knobs} cases={len(cases)} python={sys.executable}", flush=True)
    for index, case in enumerate(cases, start=1):
        out = attempt / f"raster{SUFFIX}" / case["name"]
        report = out / "nvdiffrast_capture.json"
        if report.exists():
            held = json.loads(report.read_text())
            if held.get("status") == "MEASURED" and held.get("program_sha256") == program_sha and held.get("raster_knobs") == knobs:
                print(f"[LIF raster resume] {index}/{len(cases)} case={case['name']} report={report}", flush=True)
                continue
        out.mkdir(parents=True, exist_ok=True)
        argv = [sys.executable, str(program), "--stage", str(attempt / "stages" / f"case_{case['name']}.usda"), "--views", str(attempt / "views.json"), "--out-dir", str(out), "--report", str(report),
                "--width", str(k["width"]), "--height", str(k["height"]), "--clipping", ",".join(map(str, k["clipping"])), "--timed-renders", "1"]
        started = time.perf_counter()
        with (out / "nvdiffrast_capture.log").open("w") as log:
            result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        if result.returncode != 0:
            print(f"[LIF raster failed] case={case['name']} returncode={result.returncode} log={out / 'nvdiffrast_capture.log'}", flush=True)
            print((out / "nvdiffrast_capture.log").read_text()[-4000:], flush=True)
            return 1
        held = json.loads(report.read_text())
        held["program_sha256"] = program_sha
        held["raster_knobs"] = knobs
        atomic_json(report, held)
        print(f"[LIF raster case] {index}/{len(cases)} case={case['name']} lights={held['scene']['lights']} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return 0


def plate_masks(torch: Any, geo: dict[str, Any], view: dict[str, Any], width: int, height: int, erode_px: int, device: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Per-pixel ray hits on each plate's plane, the nearest hit inside its rectangle as the mask, eroded, with the hit point for the profile."""
    eye = torch.tensor(view["position"], dtype=torch.float64, device=device)
    target = torch.tensor(view["look_at"], dtype=torch.float64, device=device)
    up = torch.tensor(view["up"], dtype=torch.float64, device=device)
    back = torch.nn.functional.normalize(eye - target, dim=0)
    right = torch.nn.functional.normalize(torch.linalg.cross(up, back), dim=0)
    true_up = torch.linalg.cross(back, right)
    fx = width * view["focal_length_mm"] / view["horizontal_aperture_mm"]
    fy = height * view["focal_length_mm"] / view["vertical_aperture_mm"]
    ys, xs = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float64) + 0.5, torch.arange(width, device=device, dtype=torch.float64) + 0.5, indexing="ij")
    direction = ((xs - width / 2) / fx)[..., None] * right + (-(ys - height / 2) / fy)[..., None] * true_up - back
    direction = torch.nn.functional.normalize(direction, dim=-1)
    nearest = torch.full((height, width), float("inf"), dtype=torch.float64, device=device)
    owner = torch.full((height, width), -1, dtype=torch.int64, device=device)
    hits = {}
    for index, (name, plate) in enumerate(geo["plates"].items()):
        c = torch.tensor(plate["centre"], dtype=torch.float64, device=device)
        u = torch.tensor(plate["u"], dtype=torch.float64, device=device)
        v = torch.tensor(plate["v"], dtype=torch.float64, device=device)
        n = torch.linalg.cross(u, v)
        t = ((c - eye) @ n) / (direction @ n)
        point = eye + t[..., None] * direction
        a, b = (point - c) @ u, (point - c) @ v
        inside = (t > 0) & (a.abs() <= plate["half"][0]) & (b.abs() <= plate["half"][1])
        closer = inside & (t < nearest)
        nearest = torch.where(closer, t, nearest)
        owner = torch.where(closer, torch.full_like(owner, index), owner)
        hits[name] = {"point": point, "a": a, "b": b}
    masks = {}
    for index, name in enumerate(geo["plates"]):
        mask = (owner == index).float()[None, None]
        eroded = -torch.nn.functional.max_pool2d(-mask, kernel_size=2 * erode_px + 1, stride=1, padding=erode_px)[0, 0] > 0.5
        masks[name] = eroded
    return masks, hits


def binned(torch: Any, key: Any, value: Any, width: float, lo: float, hi: float) -> tuple[Any, Any]:
    """Mean of value in bins of key, NaN where a bin is empty."""
    count = int(math.ceil((hi - lo) / width))
    index = ((key - lo) / width).floor().long()
    keep = (index >= 0) & (index < count)
    sums = torch.zeros(count, dtype=value.dtype, device=value.device).index_add_(0, index[keep], value[keep])
    hits = torch.zeros(count, dtype=value.dtype, device=value.device).index_add_(0, index[keep], torch.ones_like(value[keep]))
    centres = lo + (torch.arange(count, dtype=value.dtype, device=value.device) + 0.5) * width
    return centres, torch.where(hits > 0, sums / hits.clamp(min=1), torch.full_like(sums, float("nan")))


def penumbra(torch: Any, luma: Any, mask: Any, point: Any, centre: float, half_width: float, band_m: float, bin_m: float, lit_beyond_m: float) -> dict[str, Any]:
    """The shadow profile across the plank's shadow, averaged along the edges over a band of plate y: lit level, the dip's floor, and each edge's 10 to 90 percent width of the dip in metres."""
    keep = mask & (point[..., 1].abs() <= band_m)
    x, y = point[..., 0][keep], luma[keep]
    xs, ys = binned(torch, x, y, bin_m, float(x.min()), float(x.max()) + bin_m)
    valid = torch.isfinite(ys)
    xs, ys = xs[valid], ys[valid]
    lit = ys[(xs - centre).abs() > half_width + lit_beyond_m]
    result = {"lit": float(lit.median()) if len(lit) else float("nan"), "lit_bins": int(len(lit)), "floor": float(ys.min()), "x": xs.tolist(), "luma": ys.tolist()}
    span = result["lit"] - result["floor"]
    if not (span > 0):
        result.update(width_low_m=float("nan"), width_high_m=float("nan"), floor_over_lit=float("nan"))
        return result
    result["floor_over_lit"] = result["floor"] / result["lit"]
    shade = (ys - result["floor"]) / span

    def first_below(path_x: Any, path_s: Any, level: float) -> float:
        """Where the profile, walked from the lit side into the shadow, first falls to a level, linearly interpolated."""
        below = torch.nonzero(path_s <= level)
        if len(below) == 0:
            return float("nan")
        i = int(below[0])
        if i == 0:
            return float(path_x[0])
        x0, x1, s0, s1 = float(path_x[i - 1]), float(path_x[i]), float(path_s[i - 1]), float(path_s[i])
        return x0 + (level - s0) * (x1 - x0) / (s1 - s0) if s1 != s0 else x1

    for side, region, walk in (("low", xs < centre, False), ("high", xs >= centre, True)):
        path_x, path_s = xs[region], shade[region]
        if walk:
            path_x, path_s = torch.flip(path_x, [0]), torch.flip(path_s, [0])
        result[f"width_{side}_m"] = abs(first_below(path_x, path_s, 0.1) - first_below(path_x, path_s, 0.9))
    return result


def highlight_profile(torch: Any, luma: Any, mask: Any, point: Any, normal: Any, camera: Any, toward: Any, bin_deg: float, max_deg: float) -> dict[str, Any]:
    """Mean radiance on a metallic plate against the angle between each pixel's mirror direction and the light, and where it falls to half its centre."""
    view = torch.nn.functional.normalize(camera - point[mask], dim=-1)
    mirror = 2.0 * (view @ normal)[:, None] * normal - view
    psi = torch.rad2deg(torch.acos((mirror @ toward).clamp(-1.0, 1.0)))
    centres, means = binned(torch, psi, luma[mask], bin_deg, 0.0, max_deg)
    finite = torch.isfinite(means)
    peak = float(means[finite][0]) if bool(finite.any()) else float("nan")
    below = torch.nonzero(finite & (means < 0.5 * peak))
    return {"psi_deg": centres.tolist(), "mean": means.tolist(), "centre": peak, "half_max_deg": float(centres[int(below[0])]) if len(below) else float("nan"), "psi_max_deg": float(psi.max())}


def cmd_compare(attempt: Path, k: dict[str, Any]) -> int:
    import numpy as np
    import torch

    started = time.perf_counter()
    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    print(f"[LIF compare] device={props.name} total_mib={props.total_memory / 2**20:,.0f} visible={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}", flush=True)
    plan = json.loads((attempt / "plan.json").read_text())
    cases = json.loads((attempt / "cases.json").read_text())
    view = json.loads((attempt / "views.json").read_text())[0]
    geo = {"plates": {name: {**p, "centre": np.asarray(p["centre"]), "u": np.asarray(p["u"]), "v": np.asarray(p["v"])} for name, p in plan["geometry"]["plates"].items()}}
    masks, hits = plate_masks(torch, geo, view, k["width"], k["height"], k["erode_px"], device)
    rtx = json.loads((attempt / "rtx/light_input_probe.json").read_text())
    rtx_cases = {row["name"]: row for row in rtx["cases"]}
    weights = torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float64, device=device)
    toward = torch.tensor(plan["geometry"]["toward_light"], dtype=torch.float64, device=device)
    camera = torch.tensor(plan["geometry"]["camera"], dtype=torch.float64, device=device)
    # the plank's shadow on the plate for the light's centre direction, from the authored geometry
    shadow_centre = plan["geometry"]["plank_centre"][0] - plan["geometry"]["shadow_shift_m"]
    elevation = math.radians(k["elevation_deg"])
    drop = k["plank_height_m"]
    widest = max(float(case["light"].get("inputs:angle", 0.0)) for case in cases)
    # beyond the penumbra of the widest disc in the sweep, read as a radius, the plate is lit by every case
    reach = drop * (1.0 / math.tan(max(elevation - math.radians(widest), 1e-3)) - 1.0 / math.tan(elevation + math.radians(widest))) / 2.0
    point = hits["DiffusePlate"]["point"]
    normals = {name: torch.tensor(np.cross(plate["u"], plate["v"]), dtype=torch.float64, device=device) for name, plate in geo["plates"].items()}
    band = k["plank_height_m"] * 0.5

    def measure(hdr: Any) -> tuple[dict[str, Any], Any]:
        luma = torch.from_numpy(np.asarray(hdr, dtype=np.float64)[..., :3]).to(device) @ weights
        row: dict[str, Any] = {}
        lit = masks["DiffusePlate"] & ((point[..., 0] - shadow_centre).abs() > k["plank_width_m"] / 2 + reach + k["lit_margin_m"])
        row["diffuse_lit_mean"] = float(luma[lit].mean()) if bool(lit.any()) else float("nan")
        row["diffuse_lit_pixels"] = int(lit.sum())
        row["penumbra"] = penumbra(torch, luma, masks["DiffusePlate"], point, shadow_centre, k["plank_width_m"] / 2 + reach, band, k["profile_bin_m"], k["lit_margin_m"])
        for name in ("GlossA", "GlossB"):
            values = luma[masks[name]]
            row[f"{name}_sum"] = float(values.sum())
            row[f"{name}_profile"] = highlight_profile(torch, luma, masks[name], hits[name]["point"], normals[name], camera, toward, k["profile_bin_deg"], 3.0 * widest + 2.0)
        return row, luma

    rows, panels = [], {}
    for case in cases:
        rtx_hdr = np.load(attempt / "rtx" / rtx_cases[case["name"]]["buffers"]["HdrColor"]["path"])
        raster_report = json.loads((attempt / f"raster{SUFFIX}" / case["name"] / "nvdiffrast_capture.json").read_text())
        raster_hdr = np.load(attempt / f"raster{SUFFIX}" / case["name"] / raster_report["captures"][0]["buffers"]["HdrColor"]["path"])
        rtx_row, rtx_luma = measure(rtx_hdr)
        raster_row, raster_luma = measure(raster_hdr)
        rows.append({"case": case["name"], "light": case["light"], "rtx": rtx_row, "raster": raster_row, "raster_lights": raster_report["scene"]["lights"]})
        panels[case["name"]] = (rtx_luma, raster_luma)
        r, s = rtx_row, raster_row
        print(f"[LIF measure] case={case['name']} diffuse rtx={r['diffuse_lit_mean']:.5g} raster={s['diffuse_lit_mean']:.5g} penumbra_m rtx={r['penumbra']['width_low_m']:.4f}/{r['penumbra']['width_high_m']:.4f} raster={s['penumbra']['width_low_m']:.4f}/{s['penumbra']['width_high_m']:.4f} floor rtx={r['penumbra']['floor_over_lit']:.3f} raster={s['penumbra']['floor_over_lit']:.3f} glossA_half_deg rtx={r['GlossA_profile']['half_max_deg']:.2f} raster={s['GlossA_profile']['half_max_deg']:.2f} glossB_half_deg rtx={r['GlossB_profile']['half_max_deg']:.2f} raster={s['GlossB_profile']['half_max_deg']:.2f}", flush=True)
    base = rows[0]
    table = []
    for row in rows:
        entry: dict[str, Any] = {"case": row["case"], "angle_deg": row["light"].get("inputs:angle"), "normalize": row["light"].get("inputs:normalize", "unauthored"), "usdlux_version": row["light"].get("omni:rtx:usdluxVersion", "absent"), "specular": row["light"].get("inputs:specular", 1.0), "diffuse": row["light"].get("inputs:diffuse", 1.0)}
        for metric in ("diffuse_lit_mean", "GlossA_sum", "GlossB_sum"):
            for lane in ("rtx", "raster"):
                denominator = base[lane][metric]
                entry[f"{lane}_{metric}_ratio"] = row[lane][metric] / denominator if denominator else float("nan")
            entry[f"{metric}_raster_over_rtx"] = entry[f"raster_{metric}_ratio"] / entry[f"rtx_{metric}_ratio"] if entry[f"rtx_{metric}_ratio"] else float("nan")
        for lane in ("rtx", "raster"):
            entry[f"{lane}_penumbra_low_m"] = row[lane]["penumbra"]["width_low_m"]
            entry[f"{lane}_penumbra_high_m"] = row[lane]["penumbra"]["width_high_m"]
            entry[f"{lane}_shadow_floor_over_lit"] = row[lane]["penumbra"]["floor_over_lit"]
            entry[f"{lane}_GlossA_half_max_deg"] = row[lane]["GlossA_profile"]["half_max_deg"]
            entry[f"{lane}_GlossB_half_max_deg"] = row[lane]["GlossB_profile"]["half_max_deg"]
        table.append(entry)
    import csv

    with (attempt / f"comparison{SUFFIX}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    # display panels: each renderer scaled by twice its own lit diffuse level in the base case, downsampled for the figure
    scale = {lane: 0.5 / base[lane]["diffuse_lit_mean"] for lane in ("rtx", "raster")}
    stride = int(os.environ.get("DT_LIF_FIGURE_STRIDE", "2"))
    figure_dir = attempt / f"figure_inputs{SUFFIX}"
    figure_dir.mkdir(exist_ok=True)
    for name, (rtx_luma, raster_luma) in panels.items():
        for lane, luma in (("rtx", rtx_luma), ("raster", raster_luma)):
            np.save(figure_dir / f"{name}__{lane}.npy", (luma * scale[lane]).clamp(0, 1)[::stride, ::stride].float().cpu().numpy())
    atomic_json(attempt / f"comparison{SUFFIX}.json", {"schema": SCHEMA, "rows": rows, "table": table, "shadow_centre_m": shadow_centre, "lit_reach_m": reach, "display_scale": scale, "figure_stride": stride, "rtx_report_sha256": sha256(attempt / "rtx/light_input_probe.json"), "elapsed_s": time.perf_counter() - started})
    for entry in table:
        print(f"[LIF ratio] case={entry['case']} diffuse rtx={entry['rtx_diffuse_lit_mean_ratio']:.4f} raster={entry['raster_diffuse_lit_mean_ratio']:.4f} glossA rtx={entry['rtx_GlossA_sum_ratio']:.4f} raster={entry['raster_GlossA_sum_ratio']:.4f} glossB rtx={entry['rtx_GlossB_sum_ratio']:.4f} raster={entry['raster_GlossB_sum_ratio']:.4f}", flush=True)
    print(f"[LIF compare done] csv={attempt / f'comparison{SUFFIX}.csv'} json={attempt / f'comparison{SUFFIX}.json'} panels={figure_dir} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return 0


def cmd_scene(attempt: Path, k: dict[str, Any]) -> int:
    """The published v1 arm and the working arm on a real release under its own Sun and under the reference stage's fill preset: per-term energy, image change and cost."""
    import numpy as np
    import torch
    from pxr import Sdf

    started = time.perf_counter()
    root = attempt / f"scene{SUFFIX}"
    root.mkdir(exist_ok=True)
    wrapper = Path(k["scene_wrapper"])
    views = json.loads(Path(k["scene_views"]).read_text())
    for view in views:
        view["buffers"] = True
    atomic_json(root / "views.json", views)
    lit = root / "release_preview_with_fill_preset.usda"
    if not lit.exists():
        source = Sdf.Layer.FindOrOpen(str(k["reference_stage"]))
        layer = Sdf.Layer.CreateNew(str(lit))
        layer.subLayerPaths.append(str(wrapper))
        Sdf.CreatePrimInLayer(layer, k["reference_environment"])
        if not Sdf.CopySpec(source, k["reference_environment"], layer, k["reference_environment"]):
            raise RuntimeError(f"could not copy {k['reference_environment']} from {k['reference_stage']}")
        layer.Save()
    stages = {"release_light": wrapper, "fill_preset": lit}
    programs = {"published_v1": Path(k["published_program"]), "working": PACKAGE_ROOT / "src/programs/nvdiffrast_capture.py"}
    print(f"[LIF scene] wrapper={wrapper} sha256={sha256(wrapper)[:16]} views={len(views)} px={k['scene_width']}x{k['scene_height']} programs={ {name: sha256(path)[:16] for name, path in programs.items()} }", flush=True)
    reports = {}
    for stage_name, stage in stages.items():
        for program_name, program in programs.items():
            out = root / f"{stage_name}__{program_name}"
            report = out / "nvdiffrast_capture.json"
            if not (report.exists() and json.loads(report.read_text()).get("program_sha256") == sha256(program)):
                out.mkdir(exist_ok=True)
                argv = [sys.executable, str(program), "--stage", str(stage), "--views", str(root / "views.json"), "--out-dir", str(out), "--report", str(report),
                        "--width", str(k["scene_width"]), "--height", str(k["scene_height"]), "--clipping", k["scene_clipping"], "--timed-renders", str(k["scene_timed_renders"])]
                with (out / "nvdiffrast_capture.log").open("w") as log:
                    result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
                if result.returncode != 0:
                    print((out / "nvdiffrast_capture.log").read_text()[-4000:], flush=True)
                    raise RuntimeError(f"{program_name} on {stage_name} failed with {result.returncode}")
                held = json.loads(report.read_text())
                held["program_sha256"] = sha256(program)
                atomic_json(report, held)
            reports[(stage_name, program_name)] = (out, json.loads(report.read_text()))
            held = reports[(stage_name, program_name)][1]
            print(f"[LIF scene render] stage={stage_name} program={program_name} lights={len(held['scene']['lights'])} peak_mib={held['timing']['peak_allocated_mib']:,.0f} median_ms={np.median([c['timing']['median_total_ms'] for c in held['captures']]):.1f}", flush=True)
    device = torch.device("cuda", 0)
    weights = torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float64, device=device)
    rows = []
    for stage_name in stages:
        (old_dir, old), (new_dir, new) = reports[(stage_name, "published_v1")], reports[(stage_name, "working")]
        for old_capture, new_capture in zip(old["captures"], new["captures"], strict=True):
            name = old_capture["view"]
            row: dict[str, Any] = {"stage": stage_name, "view": name}
            for term in ("diffuse", "specular"):
                a = torch.from_numpy(np.load(old_dir / old_capture["stage_buffers"][term]["path"]).astype(np.float64)).to(device) @ weights
                b = torch.from_numpy(np.load(new_dir / new_capture["stage_buffers"][term]["path"]).astype(np.float64)).to(device) @ weights
                row[f"{term}_sum_v1"], row[f"{term}_sum_working"] = float(a.sum()), float(b.sum())
                row[f"{term}_working_over_v1"] = float(b.sum() / a.sum()) if float(a.sum()) > 0 else float("nan")
            a = torch.from_numpy(np.load(old_dir / old_capture["buffers"]["HdrColor"]["path"])[..., :3].astype(np.float64)).to(device) @ weights
            b = torch.from_numpy(np.load(new_dir / new_capture["buffers"]["HdrColor"]["path"])[..., :3].astype(np.float64)).to(device) @ weights
            covered = a > 0
            row["hdr_sum_working_over_v1"] = float(b.sum() / a.sum()) if float(a.sum()) > 0 else float("nan")
            row["hdr_p999_v1"], row["hdr_p999_working"] = float(torch.quantile(a[covered].float(), 0.999)), float(torch.quantile(b[covered].float(), 0.999))
            row["hdr_mean_abs_change_over_mean"] = float((b - a)[covered].abs().mean() / a[covered].mean())
            row["median_ms_v1"], row["median_ms_working"] = old_capture["timing"]["median_total_ms"], new_capture["timing"]["median_total_ms"]
            rows.append(row)
            print(f"[LIF scene view] stage={stage_name} view={name} specular working/v1={row['specular_working_over_v1']:.4f} diffuse working/v1={row['diffuse_working_over_v1']:.4f} hdr_sum working/v1={row['hdr_sum_working_over_v1']:.4f} p999 v1={row['hdr_p999_v1']:.4g} working={row['hdr_p999_working']:.4g} mean_abs_change={row['hdr_mean_abs_change_over_mean']:.4f} ms v1={row['median_ms_v1']:.1f} working={row['median_ms_working']:.1f}", flush=True)
    import csv

    with (root / "scene_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"schema": SCHEMA, "wrapper": str(wrapper), "wrapper_sha256": sha256(wrapper), "fill_layer": str(lit), "fill_layer_sha256": sha256(lit), "views": len(views), "rows": rows,
               "peak_mib": {f"{s}__{p}": reports[(s, p)][1]["timing"]["peak_allocated_mib"] for s, p in reports}, "lights": {f"{s}__{p}": reports[(s, p)][1]["scene"]["lights"] for s, p in reports}, "elapsed_s": time.perf_counter() - started}
    atomic_json(root / "scene_comparison.json", summary)
    print(f"[LIF scene done] csv={root / 'scene_comparison.csv'} elapsed_s={summary['elapsed_s']:.1f}", flush=True)
    return 0


def cmd_backends(attempt: Path, _knobs: dict[str, Any]) -> int:
    """Every fixture frame of the default raster output against the torch reference backend's: largest absolute and relative difference, and frame times."""
    import numpy as np
    import torch

    device = torch.device("cuda", 0)
    reference_dir = attempt / os.environ.get("DT_LIF_REFERENCE_RASTER", "raster_torch")
    rows = []
    for case in json.loads((attempt / "cases.json").read_text()):
        frames, times = [], []
        for root in (attempt / f"raster{SUFFIX}", reference_dir):
            report = json.loads((root / case["name"] / "nvdiffrast_capture.json").read_text())
            frames.append(torch.from_numpy(np.load(root / case["name"] / report["captures"][0]["buffers"]["HdrColor"]["path"])[..., :3].astype(np.float64)).to(device))
            times.append(report["captures"][0]["timing"]["median_total_ms"])
        difference = (frames[0] - frames[1]).abs()
        scale = frames[1].abs().max()
        rows.append({"case": case["name"], "max_abs": float(difference.max()), "max_over_frame_max": float(difference.max() / scale) if float(scale) > 0 else 0.0, "mean_abs_over_mean": float(difference.mean() / frames[1].abs().mean()) if float(frames[1].abs().mean()) > 0 else 0.0, "ms": times[0], "ms_reference": times[1]})
        print(f"[LIF backends] case={case['name']} max_abs={rows[-1]['max_abs']:.4g} max_over_frame_max={rows[-1]['max_over_frame_max']:.3g} mean_abs_over_mean={rows[-1]['mean_abs_over_mean']:.3g} ms={rows[-1]['ms']:.1f} reference_ms={rows[-1]['ms_reference']:.1f}", flush=True)
    atomic_json(attempt / f"backends{SUFFIX}.json", {"schema": SCHEMA, "reference": str(reference_dir), "rows": rows})
    return 0


def cmd_figure(attempt: Path, _knobs: dict[str, Any]) -> int:
    """Lay out the compared frames and profiles the compare phase prepared, with a sidecar of every number the figure shows."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    comparison = json.loads((attempt / f"comparison{SUFFIX}.json").read_text())
    rows = {row["case"]: row for row in comparison["rows"]}
    shown = [name for name in os.environ.get("DT_LIF_FIGURE_CASES", "sun_inputs,fill_angle_normalized,fill_exact,fill_angle_x2_normalized,fill_angle_normalized_usdlux,fill_angle_normalize_false_usdlux").split(",") if name in rows]
    print(f"[LIF figure] cases={shown} attempt={attempt}", flush=True)
    fig = plt.figure(figsize=(16, 3.2 * len(shown)), dpi=int(os.environ.get("DT_FIGURE_DPI", "140")))
    grid = fig.add_gridspec(len(shown), 4, width_ratios=[1.3, 1.3, 1, 1])
    sidecar: dict[str, Any] = {"attempt": str(attempt), "comparison_sha256": sha256(attempt / f"comparison{SUFFIX}.json"), "display_scale": comparison["display_scale"], "rows": []}
    for index, name in enumerate(shown):
        row = rows[name]
        for column, lane in enumerate(("rtx", "raster")):
            axis = fig.add_subplot(grid[index, column])
            axis.imshow(np.load(attempt / f"figure_inputs{SUFFIX}" / f"{name}__{lane}.npy"), cmap="gray", vmin=0, vmax=1)
            axis.set_title(f"{'RTX path traced' if lane == 'rtx' else 'raster arm'}: {name}", fontsize=9)
            axis.axis("off")
        shadow = fig.add_subplot(grid[index, 2])
        gloss = fig.add_subplot(grid[index, 3])
        record = {"case": name, "light": row["light"]}
        for lane, style in (("rtx", "-"), ("raster", "--")):
            pen = row[lane]["penumbra"]
            if pen["lit"] and math.isfinite(pen["lit"]):
                shadow.plot(pen["x"], np.asarray(pen["luma"]) / pen["lit"], style, label=lane)
            profile = row[lane]["GlossA_profile"]
            centre = profile["centre"]
            if centre and math.isfinite(centre):
                gloss.plot(profile["psi_deg"], np.asarray(profile["mean"], dtype=float) / centre, style, label=lane)
            record[lane] = {"penumbra_width_low_m": pen["width_low_m"], "penumbra_width_high_m": pen["width_high_m"], "shadow_floor_over_lit": pen["floor_over_lit"], "glossA_half_max_deg": profile["half_max_deg"], "diffuse_lit_mean": row[lane]["diffuse_lit_mean"], "glossA_sum": row[lane]["GlossA_sum"]}
        shadow.set_title("shadow profile, radiance over lit", fontsize=9)
        shadow.set_xlabel("plate x (m)", fontsize=8)
        shadow.set_ylim(-0.05, 1.15)
        shadow.legend(fontsize=7)
        gloss.set_title("roughness-A highlight over its centre", fontsize=9)
        gloss.set_xlabel("mirror direction to light (deg)", fontsize=8)
        gloss.set_ylim(-0.05, 1.15)
        gloss.legend(fontsize=7)
        sidecar["rows"].append(record)
    fig.tight_layout()
    out = attempt / f"light_inputs_comparison{SUFFIX}.png"
    fig.savefig(out)
    sidecar["figure"] = {"path": out.name, "sha256": sha256(out)}
    atomic_json(attempt / f"light_inputs_comparison{SUFFIX}.sidecar.json", sidecar)
    print(f"[LIF figure done] png={out} sidecar={attempt / f'light_inputs_comparison{SUFFIX}.sidecar.json'}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("author", "rtx", "raster", "compare", "figure", "scene", "backends"))
    parser.add_argument("--attempt", type=Path, required=True)
    args = parser.parse_args(argv)
    k = resolve(registry())
    return {"author": cmd_author, "rtx": cmd_rtx, "raster": cmd_raster, "compare": cmd_compare, "figure": cmd_figure, "scene": cmd_scene, "backends": cmd_backends}[args.phase](args.attempt, k)


if __name__ == "__main__":
    sys.exit(main())
