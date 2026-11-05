"""Measure the native HDR background transfer down to black without modifying catalog flux."""

import ast
import hashlib
import time
import types
import uuid
from pathlib import Path

import carb
import numpy as np
import omni.kit.app
import omni.ui as ui
import warp as wp
from omni.gpu_foundation_factory import TextureFormat
from omni.kit.viewport.utility import add_aov_to_viewport
from omni.kit.widget.viewport.capture import MultiAOVFileCapture
from pxr import Sdf, Usd

import observatory.calibration as calibration_module
from observatory.calibration import CalibrationGuard
from observatory.common import atomic_json, knob, sha256, utc


def tone_operator_contract(root):
    paths = {
        name: Path(knob(key, ""))
        for name, key in [("schema", "OBS_BACKGROUND_TRANSFER_TONEMAP_SCHEMA"), ("widgets", "OBS_BACKGROUND_TRANSFER_TONEMAP_WIDGETS")]
    }
    if any(not path.is_file() for path in paths.values()):
        raise RuntimeError("tone-operator matrix requires the installed schema and settings-widget source paths")
    layer = Sdf.Layer.FindOrOpen(str(paths["schema"]))
    spec = layer.GetAttributeAtPath("/OmniRtxPostTonemapAPI_1.omni:rtx:post:tonemap:operator") if layer else None
    if not spec or spec.typeName != Sdf.ValueTypeNames.Token:
        raise RuntimeError("installed tone-operator schema is unavailable or has changed type")
    tokens = list(spec.GetInfo("allowedTokens"))
    tree = ast.parse(paths["widgets"].read_text())
    cls = next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ToneMappingSettingsFrame"), None)
    method = next((node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_build_ui"), None) if cls else None
    assignments = (
        [
            node
            for node in ast.walk(method)
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "tonemapper_ops" for target in node.targets)
        ]
        if method
        else []
    )
    if len(assignments) != 1:
        raise RuntimeError("installed tone-operator widget enum is unavailable or ambiguous")
    names = ast.literal_eval(assignments[0].value)
    operators = {}
    for name, label, token in [("aces", "Aces", "acesApproximation"), ("clamp", "Clamp", "raw"), ("linear", "Linear (Off)", "none")]:
        if names.count(label) != 1 or tokens.count(token) != 1 or names.index(label) != tokens.index(token):
            raise RuntimeError("installed tone-operator setting and schema enums disagree")
        operators[name] = {"setting": names.index(label), "token": token, "label": label}
    sources = []
    for name, path in paths.items():
        retained = root / ("tonemap_schema.usda" if name == "schema" else "tonemap_widgets.py")
        retained.write_bytes(path.read_bytes())
        sources.append({"path": str(retained), "sha256": sha256(retained), "original_path": str(path)})
    return {
        "setting_key": "/rtx/post/tonemap/op",
        "product_attribute": "omni:rtx:post:tonemap:operator",
        "operators": operators,
        "sources": sources,
        "scope": "supported display operators; no reconstruction bypass or radiance correction is assumed",
    }


def source_route_contract(root):
    paths = {name: Path(knob(key, "")) for name, key in [("schema", "OBS_BACKGROUND_ROUTE_SCHEMA"), ("widgets", "OBS_BACKGROUND_ROUTE_WIDGETS")]}
    if any(not path.is_file() for path in paths.values()):
        raise RuntimeError("source-route comparison requires installed schema and settings-widget source paths")
    layer = Sdf.Layer.FindOrOpen(str(paths["schema"]))
    prefix = "/OmniRtxSettingsCommonAPI_1.omni:rtx:background:source:"
    kind = layer.GetAttributeAtPath(prefix + "type") if layer else None
    color = layer.GetAttributeAtPath(prefix + "color") if layer else None
    if not kind or kind.typeName != Sdf.ValueTypeNames.Token or not color or color.typeName != Sdf.ValueTypeNames.Color3f:
        raise RuntimeError("installed background source-route schema has changed")
    tokens = list(kind.GetInfo("allowedTokens"))
    tree = ast.parse(paths["widgets"].read_text())
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BackgroundSettingsFrame"), None)
    method = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_build_ui"), None) if cls else None
    assignments = (
        [n for n in ast.walk(method) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "background_source_op" for t in n.targets)]
        if method
        else []
    )
    if len(assignments) != 1:
        raise RuntimeError("installed background route widget enum is ambiguous")
    mapping = ast.literal_eval(assignments[0].value)
    routes = {}
    for name, label, token in [("texture", "Texture", "backplate"), ("color", "Color", "color")]:
        value = mapping.get(label)
        if type(value) is not int or not 0 <= value < len(tokens) or tokens[value] != token:
            raise RuntimeError("installed background route setting and product enums disagree")
        routes[name] = {"setting": value, "token": token, "label": label}
    sources = []
    for name, path in paths.items():
        retained = root / ("background_schema.usda" if name == "schema" else "background_widgets.py")
        retained.write_bytes(path.read_bytes())
        sources.append({"path": str(retained), "sha256": sha256(retained), "original_path": str(path)})
    return {
        "setting_type": "/rtx/background/source/type",
        "setting_color": "/rtx/background/source/color",
        "product_type": "omni:rtx:background:source:type",
        "product_color": "omni:rtx:background:source:color",
        "routes": routes,
        "sources": sources,
        "scope": "constant-color versus uniform-texture discriminator; not full-grid scientific or astronomical acceptance",
    }


def route_values(settings, attributes, contract):
    return {
        "setting_type": settings.get(contract["setting_type"]),
        "setting_color": list(settings.get(contract["setting_color"])),
        "product_type": attributes[0].Get(),
        "product_color": list(attributes[1].Get()),
    }


def transfer_cases(matrix, operators=None, routes=None):
    if matrix == "baseline":
        return [
            {"name": f"{renderer}_aa{aa}_denoiser{denoiser}", "renderer": renderer, "aa": aa, "denoiser": denoiser, "overrides": {}}
            for renderer, aa, denoiser in [
                ("RealTimePathTracing", 3, True),
                ("RealTimePathTracing", 4, True),
                ("PathTracing", 4, True),
                ("PathTracing", 4, False),
            ]
        ]
    if matrix == "source_routes":
        if routes is None:
            raise ValueError("source-route comparison requires verified installed enum definitions")
        levels = np.asarray(list(map(float, knob("OBS_BACKGROUND_ROUTE_LEVELS", "0,1e-7").split(","))), dtype=np.float32)
        if len(levels) != 2 or levels[0] != 0 or not np.isfinite(levels).all() or levels[1] <= 0:
            raise ValueError("source-route discriminator requires black and one positive finite level")
        aa = knob("OBS_BACKGROUND_TRANSFER_AA", 4)
        return [
            {
                "name": f"{renderer}_{route}_{index}",
                "renderer": renderer,
                "aa": aa,
                "denoiser": False,
                "overrides": {},
                "source_route": routes[route],
                "source_route_name": route,
                "level": float(level),
            }
            for renderer in ("RealTimePathTracing", "PathTracing")
            for route in ("texture", "color")
            for index, level in enumerate(levels)
        ]
    if matrix == "tone_operators":
        if operators is None:
            raise ValueError("tone-operator matrix requires verified installed enum definitions")
        aa = knob("OBS_BACKGROUND_TRANSFER_AA", 4)
        return [
            {
                "name": f"{renderer}_{name}",
                "renderer": renderer,
                "aa": aa,
                "denoiser": False,
                "overrides": {"/rtx/post/tonemap/op": operators[name]["setting"]},
                "tone_operator": operators[name],
            }
            for renderer, name in [
                ("RealTimePathTracing", "aces"),
                ("RealTimePathTracing", "clamp"),
                ("RealTimePathTracing", "linear"),
                ("PathTracing", "aces"),
            ]
        ]
    if matrix != "compositor":
        raise ValueError("background transfer matrix must be baseline, compositor, tone_operators or source_routes")
    registered = "/rtx/post/registeredCompositing"
    alpha = "/rtx/post/backgroundZeroAlpha"
    native = {alpha + "/enabled": True, alpha + "/backgroundComposite": True, alpha + "/postTonemapBackgroundComposite": False}
    cases = [
        ("baseline", {}),
        ("registered_disabled", {registered + "/enabled": False}),
        ("inverse_tonemap_disabled", {registered + "/invertToneMap": False}),
        ("native_alpha", native),
        ("native_alpha_registered_disabled", {**native, registered + "/enabled": False}),
    ]
    aa = knob("OBS_BACKGROUND_TRANSFER_AA", 4)
    return [{"name": name, "renderer": "RealTimePathTracing", "aa": aa, "denoiser": False, "overrides": values} for name, values in cases] + [
        {"name": "path_reference", "renderer": "PathTracing", "aa": aa, "denoiser": False, "overrides": {}}
    ]


def apply_case(settings, case, baseline):
    for key, value in baseline.items():
        kind = int if key == "/rtx/post/tonemap/op" else bool
        if type(value) is not kind:
            raise RuntimeError(f"background control is not registered as {kind.__name__}: {key}={value!r}")
        settings.set(key, value)
    for key, value in case["overrides"].items():
        settings.set(key, value)
    observed = {key: settings.get(key) for key in baseline}
    expected = {**baseline, **case["overrides"]}
    if observed != expected:
        raise RuntimeError(f"background compositor setting did not take effect: observed={observed} expected={expected}")
    return observed


def retain_sources(runtime, root):
    executed = globals().get("observatory_validation_source")
    if executed is None and getattr(runtime, "execution_mode", None) == "headless calibration":
        path = Path(runtime.spec["source_root"]) / "src/observatory/native/native_background_transfer.py"
        raw = path.read_bytes()
        expected = runtime.spec["source_files"]["src/observatory/native/native_background_transfer.py"]
        if hashlib.sha256(raw).hexdigest() != expected:
            raise RuntimeError("headless background source differs from the pinned specification")
        executed = {"path": str(path), "sha256": expected, "text": raw.decode("utf-8")}
    if executed is None or hashlib.sha256(executed["text"].encode("utf-8")).hexdigest() != executed["sha256"]:
        raise RuntimeError("background calibration requires exact execution-source provenance from the maintained runner")
    source = Path(executed["path"])
    retained = root / source.name
    retained.write_bytes(executed["text"].encode("utf-8"))
    sources = [{"path": str(retained), "sha256": executed["sha256"], "original_path": str(source)}]
    helper = source.parents[3] / "src/observatory/calibration_state.py"
    raw = helper.read_bytes()
    retained_helper = root / helper.name
    retained_helper.write_bytes(raw)
    analysis = source.parents[1] / "cli/validate/analyze_background_transfer.py"
    retained_analysis = root / analysis.name
    retained_analysis.write_bytes(analysis.read_bytes())
    guard_source = Path(calibration_module.__file__)
    retained_guard = root / guard_source.name
    retained_guard.write_bytes(guard_source.read_bytes())
    for original, copied in ((helper, retained_helper), (analysis, retained_analysis), (guard_source, retained_guard)):
        sources.append({"path": str(copied), "sha256": sha256(copied), "original_path": str(original)})
    module = types.ModuleType("observatory.calibration_state")
    module.__package__ = "observatory"
    module.__file__ = str(retained_helper)
    exec(compile(raw, str(retained_helper), "exec"), module.__dict__)
    hdr = source.parents[3] / "src/observatory/hdr_capture.py"
    retained_hdr = root / hdr.name
    hdr_raw = hdr.read_bytes()
    retained_hdr.write_bytes(hdr_raw)
    sources.append({"path": str(retained_hdr), "sha256": sha256(retained_hdr), "original_path": str(hdr)})
    capture = types.ModuleType("observatory.hdr_capture")
    capture.__package__ = "observatory"
    capture.__file__ = str(retained_hdr)
    exec(compile(hdr_raw, str(retained_hdr), "exec"), capture.__dict__)
    return module.CalibrationState, sources, capture


def exposure_values(mode):
    if mode == "daylight":
        return [knob("OBS_EXPOSURE_FNUMBER", 16.0), knob("OBS_EXPOSURE_ISO", 100.0), 1 / knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0)]
    if mode == "dark_sky":
        return [knob("OBS_DARK_SKY_FNUMBER", 2.8), knob("OBS_DARK_SKY_ISO", 1600.0), knob("OBS_DARK_SKY_EXPOSURE_S", 1.0)]
    raise ValueError("background exposure mode is not supported")


async def check(runtime=None):
    if runtime is None:
        from observatory.runtime import Runtime

        runtime = Runtime.active_instance
    r = runtime
    settings = carb.settings.get_settings()
    app = omni.kit.app.get_app()
    if (
        not r.first_frame
        or r.playing
        or r.transition
        or r.tour
        or r.flyover
        or r.physics.future
        or getattr(r, "capture_hold", None)
        or getattr(getattr(r, "recorder", None), "busy", False)
        or r.recording.active
    ):
        raise RuntimeError("background calibration requires a ready settled paused session without recording")
    if str(r.view.camera_path) != str(r.camera.GetPath()):
        raise RuntimeError("background calibration requires the active operator camera for verified exposure")
    kind = "headless_background_transfer" if getattr(r, "execution_mode", None) == "headless calibration" else "background_transfer"
    root = r.root / "outputs/validation" / kind / r.session / uuid.uuid4().hex
    root.mkdir(parents=True)
    state_type, sources, capture_module = retain_sources(r, root)
    reader, reader_identity = capture_module.openexr_reader()
    matrix = knob("OBS_BACKGROUND_TRANSFER_MATRIX", "baseline")
    tone = tone_operator_contract(root) if matrix == "tone_operators" else None
    if tone:
        sources.extend(tone["sources"])
    route = source_route_contract(root) if matrix == "source_routes" else None
    if route:
        sources.extend(route["sources"])
    plan = transfer_cases(matrix, None if tone is None else tone["operators"], None if route is None else route["routes"])
    control_keys = sorted({key for case in plan for key in case["overrides"]})
    baseline = {key: settings.get(key) for key in control_keys}
    keys = [
        "/rtx/rendermode",
        "/rtx/post/aa/op",
        "/rtx/pathtracing/optixDenoiser/enabled",
        "/rtx/background/source/type",
        "/rtx/background/source/texture/path",
        "/rtx/background/source/texture/colorSpace",
        "/rtx/background/source/texture/textureMode",
        "/rtx/background/source/texture/luminanceScale",
        *control_keys,
    ]
    precision_keys = ["/rtx/rtpt/fp32Target", "/rtx/raytracing/fp32Target"]
    exposure_keys = ["/rtx/post/tonemap/" + name for name in ("fNumber", "filmIso", "exposureTime", "responsivity")]
    state = state_type(r, settings, [*keys, *precision_keys, *exposure_keys, *([route["setting_color"]] if route else [])])
    guard = CalibrationGuard(r)
    guard.camera_ready()
    gpu = None
    provider = None
    failure = None
    tone_attr = state.product.GetPrim().GetAttribute(tone["product_attribute"]) if tone else None
    if tone:
        if not tone_attr or tone_attr.GetTypeName() != Sdf.ValueTypeNames.Token:
            raise RuntimeError("tone-operator product attribute is not registered as a token")
        state.retain_property(tone_attr)
        original_tone = tone_attr.Get()
    route_attrs = None
    if route:
        route_attrs = [state.product.GetPrim().GetAttribute(route[name]) for name in ("product_type", "product_color")]
        if any(not attr or attr.GetTypeName() != kind for attr, kind in zip(route_attrs, (Sdf.ValueTypeNames.Token, Sdf.ValueTypeNames.Color3f), strict=False)):
            raise RuntimeError("source-route product attributes are unavailable or have changed type")
        if type(settings.get(route["setting_type"])) is not int or not np.isfinite(list(settings.get(route["setting_color"]))).all():
            raise RuntimeError("source-route global controls are unavailable")
        for attr in route_attrs:
            state.retain_property(attr)
        original_route = route_values(settings, route_attrs, route)
        route_tone_attr = state.product.GetPrim().GetAttribute("omni:rtx:post:tonemap:operator")
        if not route_tone_attr or type(settings.get("/rtx/post/tonemap/op")) is not int:
            raise RuntimeError("source-route comparison requires observable unchanged tone controls")
        route_tone = {"setting": settings.get("/rtx/post/tonemap/op"), "product_token": route_tone_attr.Get()}
    levels = np.array(list(map(float, knob("OBS_BACKGROUND_TRANSFER_LEVELS", "0,1e-7,1e-6,1e-5,3e-5,1e-4,3e-4,1e-3,0.01,0.1").split(","))), dtype=np.float32)
    if len(levels) < 2 or levels[0] != 0 or not np.isfinite(levels).all() or np.any(np.diff(levels) <= 0):
        raise ValueError("background levels must begin with zero and increase finitely")
    if route:
        levels = np.asarray(sorted({case["level"] for case in plan}), dtype=np.float32)
    width, height = map(int, r.view.resolution)
    columns = np.arange(width) * len(levels) // width
    pixels = np.ones((height, width, 4), dtype=np.float32)
    pixels[:, :, :3] = levels[columns][None, :, None]
    acceptance = {
        "relative_tolerance": knob("OBS_BACKGROUND_TRANSFER_RTOL", 0.02),
        "black_absolute_tolerance": knob("OBS_BACKGROUND_TRANSFER_BLACK_ATOL", 1e-12),
        "roi_margin": knob("OBS_BACKGROUND_TRANSFER_ROI_MARGIN", 0.15),
    }
    if not all(np.isfinite(value) and value > 0 for value in acceptance.values()) or acceptance["roi_margin"] >= 0.5:
        raise ValueError("background acceptance parameters are invalid")
    modes = knob(
        "OBS_BACKGROUND_TRANSFER_EXPOSURES",
        "daylight,dark_sky" if matrix in ("compositor", "tone_operators") else knob("OBS_BACKGROUND_TRANSFER_EXPOSURE_MODE", "daylight"),
    ).split(",")
    if route and modes != ["daylight"]:
        raise ValueError("source-route discriminator requires the existing daylight exposure")
    if not modes or len(set(modes)) != len(modes) or any(mode not in ("daylight", "dark_sky") for mode in modes):
        raise ValueError("background exposures must select unique daylight or dark_sky modes")
    cases = []
    metadata = {
        "schema": "observatory-background-transfer-v3",
        "session": r.identity(),
        "matrix": matrix,
        "plan": plan,
        "exposure_modes": modes,
        "baseline_compositor_settings": baseline,
        "acceptance": acceptance,
        "levels": levels.tolist(),
        "width": width,
        "height": height,
        "sources": sources,
        "source_path": sources[0]["path"],
        "source_sha256": sources[0]["sha256"],
        "input": "already exposure-scaled linear RGB diagnostic stripes; no catalog gains, black subtraction or astronomical calibration claim",
        "scope": "isolated native HDR transfer; foreground transmission, body occultation, reflections and scientific-buffer invariance require separate validation",
    }
    metadata["exr_reader"] = reader_identity
    if route:
        metadata.update(
            source_route_contract=route,
            original_source_route=original_route,
            input_layout="uniform per case",
            input="identical declared linear RGB through constant-color and uniform-texture routes; no gain or subtraction",
            scope=route["scope"],
        )
    if tone:
        metadata["tone_operator_contract"] = tone
        metadata["original_tone_operator"] = {"setting": baseline[tone["setting_key"]], "product_token": original_tone}
    metadata["capture_contract"] = (
        "one HdrColor resource and frame submitted to native callback and EXR writer; exact original bytes and dtype preserved; complete file decode and all-pixel dtype-conversion equality required"
    )
    metadata["input_buffer"] = {
        "sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        "shape": list(pixels.shape),
        "dtype": str(pixels.dtype),
        "order": "C",
        "texture_format": "RGBA32_SFLOAT",
    }
    if route:
        metadata.pop("input_buffer")
        metadata["matched_tone_operator"] = route_tone
    metadata["execution_mode"] = getattr(r, "execution_mode", "native viewport")
    metadata["native_viewport_acceptance"] = False
    metadata.update(status="in progress", cases=cases)
    atomic_json(root / "manifest.json", metadata)
    try:
        state.suspend()
        add_aov_to_viewport(r.view, "HdrColor")
        if knob("OBS_BACKGROUND_TRANSFER_FP32", 0):
            for key in precision_keys:
                if not isinstance(settings.get(key), bool):
                    raise RuntimeError(f"native renderer precision setting unavailable: {key}")
                settings.set(key, True)
                if settings.get(key) is not True:
                    raise RuntimeError(f"native renderer precision change did not take effect: {key}")
        provider = ui.DynamicTextureProvider("transfer_" + root.name)
        gpu = wp.array(pixels, dtype=wp.float32, device="cuda:0")
        provider.set_bytes_data_from_gpu(gpu.ptr, [width, height], format=ui.TextureFormat.RGBA32_SFLOAT, strict=True)
        background = {
            "/rtx/background/source/type": 1,
            "/rtx/background/source/texture/path": "dynamic://transfer_" + root.name,
            "/rtx/background/source/texture/colorSpace": 1,
            "/rtx/background/source/texture/textureMode": 2,
            "/rtx/background/source/texture/luminanceScale": 1.0,
        }
        wanted_background = {
            "type": "backplate",
            "texture:path": background["/rtx/background/source/texture/path"],
            "texture:colorSpace": "lin_rec709",
            "texture:textureMode": "clamp",
            "texture:luminanceScale": 1.0,
        }
        for key, value in background.items():
            settings.set(key, value)
        for mode, case in [(mode, case) for mode in modes for case in plan]:
            guard.check()
            r.set_exposure(mode=mode)
            if route:
                pixels[:, :, :3] = case["level"]
                gpu = wp.array(pixels, dtype=wp.float32, device="cuda:0")
                provider.set_bytes_data_from_gpu(gpu.ptr, [width, height], format=ui.TextureFormat.RGBA32_SFLOAT, strict=True)
                input_buffer = {
                    "sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
                    "shape": list(pixels.shape),
                    "dtype": str(pixels.dtype),
                    "order": "C",
                    "texture_format": "RGBA32_SFLOAT",
                }
                rgb = [case["level"]] * 3
                background[route["setting_type"]] = case["source_route"]["setting"]
                background[route["setting_color"]] = rgb
                wanted_background["type"] = case["source_route"]["token"]

            for attr, value in zip(state.camera_attrs, exposure_values(mode), strict=False):
                expected = float(np.float32(value)) if attr.GetTypeName() == Sdf.ValueTypeNames.Float else value
                if attr.Get() != expected:
                    raise RuntimeError(f"background camera exposure did not take effect: {attr.GetName()} expected={expected} actual={attr.Get()}")
            camera_values = [attr.Get() for attr in state.camera_attrs]
            if not np.isfinite(camera_values).all() or any(value <= 0 for value in camera_values):
                raise RuntimeError("background camera exposure is not finite and positive")
            exposure = dict(zip(exposure_keys, camera_values, strict=False))
            renderer, aa, denoiser = case["renderer"], case["aa"], case["denoiser"]
            expected = {**background, **exposure, "/rtx/rendermode": renderer, "/rtx/post/aa/op": aa, "/rtx/pathtracing/optixDenoiser/enabled": denoiser}
            for key, value in expected.items():
                settings.set(key, value)
            compositor_settings = apply_case(settings, case, baseline)
            if route:
                with Usd.EditContext(r.stage, state.edit_target):
                    route_attrs[0].Set(case["source_route"]["token"])
                    route_attrs[1].Set(tuple(rgb))
                wanted_route = {
                    "setting_type": case["source_route"]["setting"],
                    "setting_color": rgb,
                    "product_type": case["source_route"]["token"],
                    "product_color": rgb,
                }
                if route_values(settings, route_attrs, route) != wanted_route:
                    raise RuntimeError("source-route product/global opinions did not take effect")
                if {"setting": settings.get("/rtx/post/tonemap/op"), "product_token": route_tone_attr.Get()} != route_tone:
                    raise RuntimeError("source-route comparison tone controls changed")

            if tone:
                with Usd.EditContext(r.stage, state.edit_target):
                    tone_attr.Set(case["tone_operator"]["token"])
                if tone_attr.Get() != case["tone_operator"]["token"]:
                    raise RuntimeError("tone-operator product opinion did not take effect")
            if any(settings.get(key) != value for key, value in expected.items()):
                raise RuntimeError("background render or exposure controls did not take effect")
            applied = state.observed()
            state.verify(applied)
            observations = []
            product_ready = False

            def observe(phase, require_product=False):
                nonlocal product_ready
                guard.check()
                state.verify(applied)
                product = state.background()
                matched = product == wanted_background
                observations.append(
                    {
                        "phase": phase,
                        "frame_number": r.view.frame_info.get("frame_number"),
                        "world_visibility": str(state.world.ComputeVisibility()),
                        "render_product_path": str(state.product.GetPath()),
                        "background": product,
                        "product_matches": matched,
                    }
                )
                if route:
                    observations[-1]["source_route"] = route_values(settings, route_attrs, route)
                    observations[-1]["matched_tone_operator"] = {"setting": settings.get("/rtx/post/tonemap/op"), "product_token": route_tone_attr.Get()}
                    if observations[-1]["matched_tone_operator"] != route_tone:
                        raise RuntimeError("source-route comparison tone controls changed across an await")
                    if observations[-1]["source_route"] != wanted_route:
                        raise RuntimeError("source-route controls changed across an await")
                if tone:
                    observations[-1]["tone_operator"] = {"setting": settings.get(tone["setting_key"]), "product_token": tone_attr.Get()}
                    if observations[-1]["tone_operator"] != {"setting": case["tone_operator"]["setting"], "product_token": case["tone_operator"]["token"]}:
                        raise RuntimeError("tone-operator global or product control changed across an await")
                if require_product or product_ready:
                    state.verify_background(wanted_background)
                product_ready = product_ready or matched

            print(
                f"Background transfer case={case['name']} exposure={mode} renderer={renderer} capture={len(cases) + 1}/{len(modes) * len(plan)} path={root}",
                flush=True,
            )
            settled = 0
            previous = r.view.frame_info.get("frame_number")
            progress = time.perf_counter()
            while settled < knob("OBS_BACKGROUND_TRANSFER_SETTLE_FRAMES", 24):
                await app.next_update_async()
                observe("settle")
                current = r.view.frame_info.get("frame_number")
                if current != previous:
                    settled += 1
                    previous = current
                    progress = time.perf_counter()
                if time.perf_counter() - progress > knob("OBS_BACKGROUND_RENDER_STALL_S", 30.0):
                    raise RuntimeError("background renderer stopped producing frames")
            observe("before capture", True)
            path = root / f"{len(cases):03d}.exr"
            capture_record = await capture_module.capture_hdr(r.view, path, app, observe, reader, MultiAOVFileCapture, TextureFormat)
            if route and knob("OBS_BACKGROUND_TRANSFER_FP32", 0) and np.dtype(capture_record["dtype"]) != np.dtype(np.float32):
                raise RuntimeError("source-route capture is not the requested native float32 buffer")
            cases.append(
                {
                    "native_capture": capture_record,
                    "name": case["name"],
                    "exposure_mode": mode,
                    "path": str(path),
                    "sha256": sha256(path),
                    "renderer": renderer,
                    "aa": aa,
                    "denoiser": denoiser,
                    "compositor_settings": compositor_settings,
                    "applied_settings": applied["settings"],
                    "applied_controls": applied,
                    "isolation": state.verify_background(wanted_background),
                    "isolation_observations": observations,
                    "camera_exposure": applied["camera_exposure"],
                    "camera_linear_exposure_scale": r.camera.ComputeLinearExposureScale(),
                    "precision_settings": {key: settings.get(key) for key in precision_keys},
                    "frame_info": {k: v for k, v in r.view.frame_info.items() if k != "metadata"},
                }
            )
            if route:
                cases[-1].update(
                    source_route=case["source_route"],
                    source_route_name=case["source_route_name"],
                    level=case["level"],
                    input_buffer=input_buffer,
                    source_route_readback=route_values(settings, route_attrs, route),
                )
            if tone:
                cases[-1]["tone_operator"] = {"setting": settings.get(tone["setting_key"]), "product_token": tone_attr.Get()}
            atomic_json(root / "manifest.json", metadata)
        metadata["status"] = "captures ready; restoration pending"
    except BaseException as exc:
        failure = exc
        metadata["status"] = "cancelled" if type(exc).__name__ == "CancelledError" else "interrupted" if guard.interrupted else "failed"
        metadata["primary_error"] = f"{type(exc).__name__}: {exc}"
        atomic_json(root / "failure.json", {"error": metadata["primary_error"], "status": metadata["status"], "cases": cases})
        raise
    finally:
        try:
            metadata["restoration"] = state.restore()
            restored = False
            previous = r.view.frame_info.get("frame_number")
            progress = time.perf_counter()
            settled = 0
            last_error = None
            while settled < knob("OBS_BACKGROUND_TRANSFER_SETTLE_FRAMES", 24):
                await app.next_update_async()
                current = r.view.frame_info.get("frame_number")
                try:
                    metadata["restoration_readback"] = state.verify_restored()
                    restored = True
                    break
                except RuntimeError as exc:
                    last_error = exc
                if current != previous:
                    settled += 1
                    previous = current
                    progress = time.perf_counter()
                if time.perf_counter() - progress > knob("OBS_BACKGROUND_RENDER_STALL_S", 30.0):
                    raise RuntimeError("background renderer stopped producing frames during restoration")
            if not restored:
                raise RuntimeError(f"background restoration product did not settle: {last_error}")
            if tone:
                metadata["restoration_readback"]["tone_operator"] = {"setting": settings.get(tone["setting_key"]), "product_token": tone_attr.Get()}
                if metadata["restoration_readback"]["tone_operator"] != metadata["original_tone_operator"]:
                    raise RuntimeError("tone-operator resolved controls were not restored")
            if route:
                metadata["restoration_readback"]["source_route"] = route_values(settings, route_attrs, route)
                if metadata["restoration_readback"]["source_route"] != original_route:
                    raise RuntimeError("source-route resolved controls were not restored")
            metadata["restored_at"] = utc()
            if failure is None:
                guard.check()
                metadata["status"] = "captures complete"
        except BaseException as exc:
            metadata["status"] = "restoration failed"
            metadata["restoration_error"] = f"{type(exc).__name__}: {exc}"
            if failure is None:
                raise
        finally:
            metadata["physical_snapshot_preserved"] = r.snapshot is guard.snapshot
            metadata["interrupted"] = guard.interrupted
            atomic_json(root / "manifest.json", metadata)
    print(f"Background transfer captures complete path={root}/manifest.json", flush=True)
    return root / "manifest.json"


if not globals().get("OBS_CALIBRATION_LIBRARY", False):
    from observatory.runtime import Runtime

    validation_task = Runtime.active_instance.track_task(check(), "background_transfer_validation")
