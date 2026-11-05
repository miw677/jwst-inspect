"""Guard interactive calibration and run isolated headless matrices in one default context."""

import ast
import asyncio
import json
import os
import runpy
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from observatory.common import Activity, atomic_json, knob, sha256, utc
from observatory.layout import package_root
from observatory.readiness import snapshot_source


class CalibrationGuard:
    def __init__(self, runtime):
        self.runtime = runtime
        self.action = runtime.activity.last_action
        self.snapshot = runtime.snapshot
        self.expected_camera = None
        self.interrupted = False

    def camera_ready(self):
        self.expected_camera = self.camera_pose()

    def camera_pose(self):
        runtime = self.runtime
        matrix = np.array(runtime.camera_op.Get())
        return runtime.origin + runtime.frame_r @ (matrix[3, :3] * runtime.units), runtime.frame_r @ matrix[:3, :3].T

    def check(self):
        runtime = self.runtime
        reason = None
        if runtime.activity.last_action is not self.action:
            reason = "a director or connector action occurred during calibration"
        elif runtime.snapshot is not self.snapshot:
            reason = "the physical snapshot changed during calibration"
        elif self.expected_camera is not None:
            eye, rotation = self.camera_pose()
            expected_eye, expected_rotation = self.expected_camera
            tolerance = np.maximum(np.abs(np.spacing(expected_eye)) * knob("OBS_CALIBRATION_CAMERA_ULPS", 8), knob("OBS_CALIBRATION_CAMERA_ABS_TOL_M", 1e-6))
            if np.any(abs(eye - expected_eye) > tolerance) or not np.allclose(
                rotation, expected_rotation, rtol=0, atol=np.finfo(float).eps * knob("OBS_CALIBRATION_ROTATION_ULPS", 16)
            ):
                reason = "native camera navigation interrupted calibration"
        if reason:
            self.interrupted = True
            runtime.activity.emit("validation.interrupted", reason=reason)
            raise RuntimeError(reason)


def _settings_leaves(tree, prefix=""):
    result = {}
    for name, value in tree.items():
        key = prefix + "/" + name if prefix else name
        if isinstance(value, dict):
            result.update(_settings_leaves(value, key))
        elif value is not None:
            result[key] = value
    return result


def apply_settings(settings, values):
    missing = [key for key in values if settings.get(key) is None]
    if missing:
        raise RuntimeError(f"headless runtime lacks captured settings: {missing}")
    for key, value in values.items():
        settings.set(key, value)
    observed = {key: settings.get(key) for key in values}
    if json.loads(json.dumps(observed)) != values:
        raise RuntimeError("headless renderer settings differ from the requested retained values")
    return observed


def prepare_headless(attempt, state_path, quality_path, inputs_path, output, diagnostics=("ocean", "background")):
    """Freeze a source-linked minimal camera/light scene without opening a renderer."""
    from pxr import Sdf, Usd, UsdGeom

    attempt = Path(attempt).resolve()
    output = Path(output).resolve()
    state_path = Path(state_path)
    quality_path = Path(quality_path)
    inputs_path = Path(inputs_path)
    if not output.is_relative_to(attempt / "outputs/validation") or output.exists():
        raise ValueError("headless preparation requires a new directory under attempt outputs/validation")
    if not diagnostics or len(set(diagnostics)) != len(diagnostics) or any(name not in ("ocean", "background") for name in diagnostics):
        raise ValueError("choose unique supported calibration matrices")
    state = json.loads(state_path.read_text())
    quality = json.loads(quality_path.read_text())
    inputs = json.loads(inputs_path.read_text())
    stage_path = Path(state["identity"]["stage"])
    completion = state_path.parent / "manifest.json"
    completion_data = json.loads(completion.read_text())
    row = next((row for row in completion_data["files"] if Path(row["path"]).resolve() == state_path.resolve()), None)
    if not row or row["sha256"] != sha256(state_path):
        raise ValueError("headless calibration requires a hash-verified completed scientific state capture")
    if sha256(stage_path) != inputs["scene_sha256"]:
        raise ValueError("retained scene differs from its recorded input identity")
    capture = state["capture_configuration"]
    resolution = state["camera"]["resolution"]
    if list(capture["resolution"]) != list(resolution) or list(quality["resolution"]) != list(resolution):
        raise ValueError("capture and retained renderer resolution differ; do not reduce or guess the diagnostic resolution")
    quality_leaves = _settings_leaves(quality["quality"])
    settings = {
        **{key: value for key, value in quality_leaves.items() if key.startswith("/rtx/")},
        **quality["radiometry"],
        **_settings_leaves(capture["renderer"]),
    }
    if any(not key.startswith("/rtx/") for key in settings):
        raise ValueError("calibration settings must contain only the retained RTX renderer subtree")
    output.mkdir(parents=True)
    source = Usd.Stage.Open(str(stage_path))
    if source.GetCompositionErrors():
        raise ValueError("retained source stage has composition errors")
    destination = Usd.Stage.CreateNew(str(output / "diagnostic.usda"))
    UsdGeom.SetStageMetersPerUnit(destination, UsdGeom.GetStageMetersPerUnit(source))
    UsdGeom.SetStageUpAxis(destination, UsdGeom.GetStageUpAxis(source))
    for path in ("/World", "/World/Bodies", "/World/Bodies/Sun"):
        UsdGeom.Xform.Define(destination, path)
    flat = source.Flatten()
    paths = (state["camera"]["path"], "/World/Bodies/Sun/SolarRadiance")
    for path in paths:
        if not source.GetPrimAtPath(path):
            raise ValueError(f"calibration source prim is missing: {path}")
        Sdf.CreatePrimInLayer(destination.GetRootLayer(), path)
        if not Sdf.CopySpec(flat, path, destination.GetRootLayer(), path):
            raise RuntimeError(f"could not retain calibration source: {path}")
    camera = UsdGeom.Camera(destination.GetPrimAtPath(paths[0]))
    for name, entry in capture["camera"].items():
        dtype = Sdf.ValueTypeNames.Find(entry["type"])
        if not dtype:
            raise ValueError(f"captured camera type is unavailable: {entry['type']}")
        value = entry["value"] if entry["type"] in ("string", "token") else ast.literal_eval(entry["value"])
        camera.GetPrim().CreateAttribute(name, dtype, custom=True).Set(value)
    destination.GetRootLayer().Save()
    frozen = output / "source"
    # freeze the owned package subtrees under a root that mirrors the package layout
    frozen, _ = snapshot_source(package_root(), frozen)
    sources = {
        str(path.relative_to(frozen)): sha256(path)
        for path in sorted(frozen.rglob("*"))
        if path.is_file() and path.suffix in (".py", ".json", ".mdl", ".toml", ".yaml", ".txt")
    }
    spec = {
        "schema": "observatory-headless-calibration-v2",
        "session": uuid.uuid4().hex,
        "attempt": str(attempt),
        "directory": str(output),
        "source_root": str(frozen),
        "created_at": utc(),
        "source_files": sources,
        "diagnostics": list(diagnostics),
        "stage": {"path": str(output / "diagnostic.usda"), "sha256": sha256(output / "diagnostic.usda")},
        "sources": [{"path": str(path.resolve()), "sha256": sha256(path)} for path in (state_path, completion, quality_path, inputs_path, stage_path)],
        "runtime_image_sha256": inputs["runtime_image_sha256"],
        "native_identity": state["identity"],
        "snapshot": state["snapshot"],
        "body_names": state["body_names"],
        "camera": state["camera"],
        "resolution": resolution,
        "settings": settings,
        "settings_scope": "captured render contract overrides the retained startup RTX quality; unavailable settings fail; other runtime defaults are recorded, not asserted equal",
        "scope": "separate headless default-context renderer for isolated matrix calibration; no observatory, physical worker, MCP server or visible window; native interactive viewport acceptance remains separate",
        "parameters": {key: value for key, value in os.environ.items() if key.startswith(("OBS_OCEAN_", "OBS_BACKGROUND_", "OBS_EXPOSURE_", "OBS_DARK_SKY_"))},
    }
    spec["parameters"].update({key: value for key, value in os.environ.items() if key.startswith(("OBS_CALIBRATION_", "OBS_CAPTURE_WRITE_"))})
    spec["excluded_presentation_settings"] = {key: value for key, value in quality_leaves.items() if not key.startswith("/rtx/")}
    atomic_json(output / "spec.json", spec)
    atomic_json(
        output / "launch_plan.json",
        {
            "kind": "scheduled headless calibration, not submitted",
            "kit_command": headless_command(output / "spec.json", frozen),
            "runtime_image_sha256": spec["runtime_image_sha256"],
            "resolution": resolution,
            "workers": 1,
            "diagnostics": list(diagnostics),
            "gpu_grant": "caller must use the established pinned-image Slurm launch path and supply an authorized UUID, memory grant and sizing record",
            "native_viewport_acceptance": False,
        },
    )
    return output / "spec.json"


def headless_command(spec_path, study):
    entry = Path(study) / "src/observatory/calibration.py"
    if any(any(char.isspace() for char in str(path)) for path in (entry, spec_path)):
        raise ValueError("Kit --exec script arguments require paths without whitespace")
    return [
        "/isaac-sim/isaac-sim.sh",
        "--no-window",
        "--/renderer/multiGpu/enabled=false",
        "--/rtx/multiGpu/enabled=false",
        "--/renderer/activeGpu=0",
        "--/app/renderer/skipWhileMinimized=false",
        f"--/observatory/calibration/spec={spec_path}",
        "--exec",
        f"{entry} --headless-spec {spec_path}",
    ]


def require_headless_owner(settings, spec_path, existing_runtime):
    runtime_class = getattr(existing_runtime, "Runtime", None)
    if settings.get("/observatory/calibration/spec") != str(spec_path) or getattr(runtime_class, "active_instance", None) is not None:
        raise RuntimeError("refuse headless calibration or application shutdown inside a native observatory process")


class _AbsentCatalogSky:
    suspended = False

    def update(self, force=False):
        return {"catalog": "excluded from isolated calibration; diagnostic source supplies background"}


class HeadlessCalibrationSession:
    def __init__(self, spec, stage, view):
        from pxr import UsdGeom

        self.spec = spec
        self.stage = stage
        self.view = view
        self.root = Path(spec["attempt"])
        self.session = spec["session"]
        self.execution_mode = "headless calibration"
        self.units = UsdGeom.GetStageMetersPerUnit(stage)
        self.directory = Path(spec["directory"])
        self.activity = Activity(self.directory)
        self.snapshot = spec["snapshot"]
        self.snapshot["states"] = np.asarray(self.snapshot["states"], dtype=np.float64)
        self.ref = SimpleNamespace(names=spec["body_names"], indices={name: index for index, name in enumerate(spec["body_names"])})
        self.camera = UsdGeom.Camera(stage.GetPrimAtPath(spec["camera"]["path"]))
        self.camera.ClearXformOpOrder()
        self.camera_op = self.camera.AddTransformOp(UsdGeom.XformOp.PrecisionDouble)
        self.eye = np.asarray(spec["camera"]["eye_eclipj2000_m"])
        self.target = np.asarray(spec["camera"]["target_eclipj2000_m"])
        self.rotation = np.asarray(spec["camera"]["camera_to_eclipj2000"])
        self.origin = self.eye.copy()
        self.frame_r = np.eye(3)
        self.playing = False
        self.transition = None
        self.flyover = None
        self.tour = None
        self.capture_hold = False
        self.physics = SimpleNamespace(future=None)
        self.recording = SimpleNamespace(active=False)
        self.camera_owned = True
        self.focus = "Sun"
        self.preset = "body"
        self.first_frame = None
        self.sky = _AbsentCatalogSky()
        self.terrain = SimpleNamespace(
            pool=ThreadPoolExecutor(max_workers=knob("OBS_CALIBRATION_CPU_WORKERS", 1)), ocean_startup_utc=self.snapshot["clock"]["utc"]
        )
        self.sun = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Bodies/Sun"))
        self.sun.ClearXformOpOrder()
        self.sun_op = self.sun.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        self._render()

    def identity(self):
        from pxr import Usd

        return {
            "session": self.session,
            "pid": os.getpid(),
            "stage": self.spec["stage"]["path"],
            "scheduler_job_id": os.environ.get("SLURM_JOB_ID"),
            "requested_gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "execution_mode": self.execution_mode,
            "native_viewport_acceptance": False,
            "spec_path": str(self.directory / "spec.json"),
            "spec_sha256": sha256(self.directory / "spec.json"),
            "retained_native_identity": self.spec["native_identity"],
            "resolution": list(self.view.resolution),
            "settings_scope": self.spec["settings_scope"],
            "python": sys.version,
            "numpy": np.__version__,
            "usd": list(Usd.GetVersion()),
            "gpu_identity_qualification": "scheduler and process GPU verification belong to the launch receipt; environment UUID alone is not measured renderer identity",
        }

    def _render(self):
        from pxr import Gf

        matrix = np.eye(4)
        matrix[:3, :3] = self.rotation.T
        matrix[3, :3] = (self.eye - self.origin) / self.units
        self.camera_op.Set(Gf.Matrix4d(*matrix.ravel().tolist()))
        self.sun_op.Set(Gf.Vec3d(*((self.snapshot["states"][self.ref.indices["Sun"], :3] - self.origin) / self.units)))

    def set_exposure(self, mode):
        if mode == "daylight":
            values = [knob("OBS_EXPOSURE_FNUMBER", 16.0), knob("OBS_EXPOSURE_ISO", 100.0), 1 / knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0)]
        elif mode == "dark_sky":
            values = [knob("OBS_DARK_SKY_FNUMBER", 2.8), knob("OBS_DARK_SKY_ISO", 1600.0), knob("OBS_DARK_SKY_EXPOSURE_S", 1.0)]
        else:
            raise ValueError("diagnostic exposure mode is not supported")
        for attribute, value in zip(
            (self.camera.GetExposureFStopAttr(), self.camera.GetExposureIsoAttr(), self.camera.GetExposureTimeAttr()), values, strict=False
        ):
            attribute.Set(value)


async def run_headless(spec_path):
    import carb
    import omni.kit.app
    import omni.usd
    from omni.kit.viewport.utility import get_active_viewport

    spec_path = Path(spec_path)
    spec = json.loads(spec_path.read_text())
    app = omni.kit.app.get_app()
    directory = Path(spec["directory"])
    session = None
    context = None
    result = {"status": "starting", "started_at": utc(), "spec_sha256": sha256(spec_path), "matrices": [], "native_viewport_acceptance": False}
    settings = carb.settings.get_settings()
    require_headless_owner(settings, spec_path, sys.modules.get("observatory.runtime"))
    try:
        if spec.get("schema") != "observatory-headless-calibration-v1":
            raise ValueError("unsupported headless calibration specification")
        if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
            raise RuntimeError("headless calibration requires an authorized scheduled GPU UUID")
        for source in spec["sources"] + [spec["stage"]]:
            if sha256(source["path"]) != source["sha256"]:
                raise ValueError(f"calibration source changed: {source['path']}")
        for relative, digest in spec["source_files"].items():
            if sha256(Path(spec["source_root"]) / relative) != digest:
                raise ValueError(f"calibration code changed: {relative}")
        for key, value in spec["parameters"].items():
            os.environ[key] = value
        sys.path.insert(0, str(Path(spec["attempt"]) / "runtime_deps"))
        context = omni.usd.get_context()
        if context.get_stage() is not None and list(context.get_stage().Traverse()):
            raise RuntimeError("headless calibration requires its own empty default USD context")
        result["applied_settings"] = apply_settings(settings, spec["settings"])
        result["renderer_defaults"] = {key: settings.get(key) for key in ("/rtx", "/renderer")}
        success = await context.open_stage_async(spec["stage"]["path"])
        if not success[0]:
            raise RuntimeError(f"headless diagnostic stage failed to open: {success}")
        view = get_active_viewport()
        if view is None:
            raise RuntimeError("pinned headless application has no default viewport; do not create another context as a fallback")
        view.resolution = tuple(spec["resolution"])
        view.camera_path = spec["camera"]["path"]
        session = HeadlessCalibrationSession(spec, context.get_stage(), view)
        began = time.perf_counter()
        previous = view.frame_info.get("frame_number")
        while view.frame_info.get("frame_number") == previous:
            await app.next_update_async()
            if time.perf_counter() - began > knob("OBS_CALIBRATION_FIRST_FRAME_STALL_S", 60.0):
                raise RuntimeError("headless diagnostic viewport did not deliver its first frame")
        session.first_frame = {"frame_info": {key: value for key, value in view.frame_info.items() if key != "metadata"}}
        result["identity"] = session.identity()
        result["first_frame"] = session.first_frame
        atomic_json(directory / "result.json", result)
        for name in spec["diagnostics"]:
            session.activity.emit("validation.headless.started", matrix=name, resolution=list(view.resolution))
            apply_settings(settings, spec["settings"])
            script = Path(spec["source_root"]) / "src/observatory/native" / ("native_ocean_checks.py" if name == "ocean" else "native_background_transfer.py")
            namespace = runpy.run_path(str(script), init_globals={"OBS_CALIBRATION_LIBRARY": True})
            receipt = await namespace["checks" if name == "ocean" else "check"](session)
            result["matrices"].append({"name": name, "path": str(receipt), "sha256": sha256(receipt)})
            atomic_json(directory / "result.json", result)
        result["status"] = "captures complete; independent analysis required"
        result["completed_at"] = utc()
    except Exception as exc:
        import traceback

        result.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        print(f"Headless calibration failed: {result['error']}", flush=True)
    finally:
        if session:
            session.terrain.pool.shutdown(wait=True, cancel_futures=True)
        if session and context:
            context.set_pending_edit(False)
        atomic_json(directory / "result.json", result)
        print(f"Headless calibration finished status={result['status']} result={directory / 'result.json'}", flush=True)
        app.post_quit(1 if result["status"] == "failed" else 0)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--headless-spec", required=True, type=Path)
    arguments = parser.parse_args()
    validation_task = asyncio.ensure_future(run_headless(arguments.headless_spec))
