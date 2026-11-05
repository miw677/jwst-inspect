"""Inspection and data collection for the demo session: Isaac Sim's own tools opened and driven from the director.

Opens the PhysX debug and statistics surfaces, the Physics Inspector when the build ships it, the Semantics Schema
Editor with class labels applied from the published label set, the Synthetic Data Recorder writing a BasicWriter
bundle from the director camera, and the Script Editor pre-loaded with a script that prints PhysX statistics and the
telemetry snapshot; and appends one JSON line per cadence to inspect_log.jsonl with fps, instance VRAM, PhysX scene
statistics, renderer mode, epoch, camera, marker and path presentation and the dynamics residual. Every window name,
setting key and API used here was read off the running 6.0.1 build over the control socket before it was written.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import carb
import carb.settings
import omni.kit.app
import omni.ui as ui
import omni.usd
from pxr import Usd, UsdGeom

WINDOW_PHYSICS_DEBUG = "Physics Debug"
WINDOW_PHYSICS_SETTINGS = "Physics Stage Settings"
WINDOW_STATISTICS = "Statistics"
WINDOW_SEMANTICS = "Semantics Schema Editor"
WINDOW_RECORDER = "Synthetic Data Recorder"
WINDOW_SCRIPT_EDITOR = "Script Editor"
WINDOW_PHYSICS_INSPECTOR = "Physics Inspector"
# Isaac Sim 6.0 ships no separately-toggleable "Physics Inspector" window (omni.physx.inspector folds into the
# omni.physx package); the live per-prim physics browser is the Physics API Editor, used when the classic one is absent
WINDOW_PHYSICS_API_EDITOR = "Physics API Editor"
EXT_PHYSICS_INSPECTOR = "omni.physx.inspector"

INSPECT_SCRIPT = '''# dt.demo.director inspection script: PhysX scene statistics and the telemetry snapshot of the open demo stage
import json, omni.physx, omni.physx.bindings._physx as pb, omni.usd
from pxr import UsdPhysics
stage = omni.usd.get_context().get_stage()
scenes = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
stats = pb.acquire_physx_statistics_interface()
for scene in scenes:
    s = stats.get_physx_scene_statistics(scene)
    print("physx scene", scene, {k: getattr(s, k) for k in dir(s) if k.startswith(("nb_", "gpu_mem_heap"))})
from dt_demo_director import extension as dde
d = dde.ACTIVE
print("director", json.dumps({k: d.state()[k] for k in ("stage", "kind", "crafts", "focus", "epoch_tdb", "preset")}, default=str))
print("telemetry", json.dumps(d.telemetry_snapshot().get("crafts", {}).get(d.focus, {}).get("telemetry", {}), default=str)[:1500])
'''


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


class Inspector:
    """Owns the inspection log, the recorder handle, and the label application for one director."""

    def __init__(self, director) -> None:
        self.d = director
        self.settings = carb.settings.get_settings()
        self.root = Path(knob("DT_DEMO_INSPECT_ROOT", f"{os.environ.get('JWST_SCRATCH_ROOT') or '/data/scratch2'}/{os.environ.get('USER', 'apmc5')}/digital_twin/demo_inspect")) / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        self.log_path = self.root / "inspect_log.jsonl"
        self.log_cadence_s = float(knob("DT_DEMO_INSPECT_LOG_S", "5"))
        self.label_file = Path(knob("DT_DEMO_LABELS_JSON", str(Path(__file__).resolve().parents[4] / "interface" / "v1" / "semantic_labels_v1.json")))
        self.record_frames = int(knob("DT_DEMO_SDG_FRAMES", "24"))
        self.record_res = (int(knob("DT_DEMO_SDG_WIDTH", "1920")), int(knob("DT_DEMO_SDG_HEIGHT", "1080")))
        self._last_log = 0.0
        self.logging = False
        self.recorder = None
        self.labels_applied = 0
        self.opened: dict[str, bool] = {}
        self._nvml = None
        self._frame_times: list[float] = []

    # ------------------------------------------------------------------ windows
    def _window(self, name: str):
        """The workspace window of that title, or None; used to pick a replacement when a tool window is absent."""
        return ui.Workspace.get_window(name)

    def _show(self, name: str) -> bool:
        ok = bool(ui.Workspace.show_window(name))
        window = ui.Workspace.get_window(name)
        shown = window is not None and bool(getattr(window, "visible", True))
        self.opened[name] = shown or ok
        return self.opened[name]

    def open_tools(self, which: list[str] | None = None) -> dict:
        """Open the requested tool windows (default all) and switch on the PhysX debug visualisation."""
        which = which or ["physics_debug", "physics_settings", "statistics", "physics_inspector", "semantics", "recorder", "script_editor"]
        # accept the friendly names the MCP verb and the panel use
        aliases = {"sdg_recorder": "recorder", "synthetic_data_recorder": "recorder", "sdg": "recorder", "physics": "physics_debug", "physx_debug": "physics_debug", "semantics_editor": "semantics", "script": "script_editor"}
        which = [aliases.get(w, w) for w in which]
        result = {}
        manager = omni.kit.app.get_app().get_extension_manager()
        if "physics_inspector" in which:
            shown = False
            if manager.is_extension_enabled(EXT_PHYSICS_INSPECTOR) or self._window(WINDOW_PHYSICS_INSPECTOR):
                shown = self._show(WINDOW_PHYSICS_INSPECTOR)
            if not shown and self._window(WINDOW_PHYSICS_API_EDITOR):
                shown = self._show(WINDOW_PHYSICS_API_EDITOR)  # 6.0 replacement: the per-prim physics schema browser
                result["physics_inspector_window"] = WINDOW_PHYSICS_API_EDITOR
            result["physics_inspector"] = shown
        if "physics_debug" in which:
            result["physics_debug"] = self._show(WINDOW_PHYSICS_DEBUG)
            # PhysX debug visualisation: colliders, mass properties and joints drawn over the scene
            for key, value in (("visualizationDisplayColliders", 1), ("visualizationDisplayMassProperties", 1), ("visualizationDisplayJoints", True)):
                self.settings.set(f"/persistent/physics/{key}", value)
        if "physics_settings" in which:
            result["physics_settings"] = self._show(WINDOW_PHYSICS_SETTINGS)
        if "statistics" in which:
            result["statistics"] = self._show(WINDOW_STATISTICS)
        if "semantics" in which:
            result["semantics"] = self._show(WINDOW_SEMANTICS)
        if "recorder" in which:
            result["recorder"] = self._show(WINDOW_RECORDER)
        if "script_editor" in which:
            result["script_editor"] = self._show(WINDOW_SCRIPT_EDITOR)
            result["script_loaded"] = self.load_script()
        self.logging = True
        carb.log_warn(f"[dt.demo.director] inspect tools opened: {result}; log {self.log_path}")
        return {"opened": result, "log": str(self.log_path)}

    def load_script(self) -> bool:
        """Put the inspection script into the Script Editor's current tab (the widget's own load_content API)."""
        import gc
        try:
            from omni.kit.window.script_editor.script_editor_widget import ScriptEditorWidget
        except Exception:  # noqa: BLE001 - fall back to the type-name scan below
            ScriptEditorWidget = None
        if ScriptEditorWidget is not None:
            for obj in gc.get_objects():
                if isinstance(obj, ScriptEditorWidget) and hasattr(obj, "load_content"):
                    obj.load_content(INSPECT_SCRIPT)
                    return True
        for obj in gc.get_objects():
            if type(obj).__name__ == "ScriptEditorWindow":
                widget = getattr(obj, "_script_editor_widget", None)
                if widget is not None and hasattr(widget, "load_content"):
                    widget.load_content(INSPECT_SCRIPT)
                    return True
        return False

    # ------------------------------------------------------------------ semantics
    def apply_labels(self) -> dict:
        """Apply UsdSemantics class labels to the crafts' geometry by the label set's subtree rule; nothing is hard-coded here."""
        from pxr import UsdSemantics

        if not self.label_file.exists():
            raise FileNotFoundError(f"label set missing: {self.label_file}")
        spec = json.loads(self.label_file.read_text(encoding="utf-8"))
        classes = spec.get("classes", {})
        stage = omni.usd.get_context().get_stage()
        applied, per_class = 0, {}
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for craft in self.d.crafts:
                root = stage.GetPrimAtPath(f"/World/Spacecraft/{craft}")
                if not root:
                    continue
                for prim in Usd.PrimRange(root):
                    path = str(prim.GetPath()).lower()
                    for name, entry in classes.items():
                        token = str(entry.get("subtree") or name).lower()
                        if f"/{token}" in path and prim.IsA(UsdGeom.Gprim):
                            api = UsdSemantics.LabelsAPI.Apply(prim, "class")
                            api.CreateLabelsAttr([name])
                            applied += 1
                            per_class[name] = per_class.get(name, 0) + 1
                            break
            # the bodies carry their own class so segmentation masks separate Sun, Earth and Moon from the spacecraft
            for body in ("Sun", "Earth", "Moon"):
                prim = stage.GetPrimAtPath(f"/World/Bodies/{body}")
                if prim:
                    UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr([body.lower()])
                    applied += 1
        self.labels_applied = applied
        return {"applied": applied, "per_class": per_class, "label_set": str(self.label_file), "classes_in_set": len(classes)}

    # ------------------------------------------------------------------ recorder
    def record(self, frames: int | None = None) -> dict:
        """Write a BasicWriter bundle (rgb, distance, semantic and instance segmentation, 2D boxes, camera params) from the director camera."""
        from isaacsim.replicator.synthetic_recorder.synthetic_recorder import SyntheticRecorder

        from .director import DIRECTOR_CAMERA
        camera = self.d.camera_path or DIRECTOR_CAMERA
        stage = omni.usd.get_context().get_stage()
        if not stage.GetPrimAtPath(camera):
            raise ValueError(f"director camera {camera} is not in the stage; apply a preset first")
        if self.labels_applied == 0:
            self.apply_labels()
        out = self.root / "sdg" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        out.mkdir(parents=True, exist_ok=True)
        rec = SyntheticRecorder()
        rec.writer_name = "BasicWriter"
        rec.writer_params = {"rgb": True, "distance_to_camera": True, "semantic_segmentation": True, "instance_segmentation": True, "bounding_box_2d_tight": True, "camera_params": True, "colorize_semantic_segmentation": True, "colorize_instance_segmentation": True}
        rec.backend_type = "DiskBackend"
        rec.backend_params = {"output_dir": str(out)}
        rec.rp_data = [(camera, self.record_res[0], self.record_res[1], "director")]
        rec.num_frames = int(frames or self.record_frames)
        rec.rt_subframes = int(knob("DT_DEMO_SDG_RT_SUBFRAMES", "8"))
        rec.control_timeline = False
        rec.verbose = True
        self.recorder = rec
        asyncio.ensure_future(rec.start_stop_async())
        carb.log_warn(f"[dt.demo.director] synthetic data recorder started: {rec.num_frames} frames from {camera} at {self.record_res} into {out}")
        return {"output_dir": str(out), "frames": rec.num_frames, "camera": camera, "resolution": list(self.record_res), "writer": rec.writer_name, "annotators": sorted(k for k, v in rec.writer_params.items() if v is True)}

    def recorder_state(self) -> dict | None:
        if self.recorder is None:
            return None
        return {"state": str(self.recorder.get_state()), "frame": getattr(self.recorder, "_current_frame", None), "frames": self.recorder.num_frames}

    # ------------------------------------------------------------------ telemetry
    def gpu_memory(self) -> dict:
        try:
            import pynvml
            if self._nvml is None:
                pynvml.nvmlInit()
                uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
                self._nvml = pynvml.nvmlDeviceGetHandleByUUID(uuid.encode()) if uuid else pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(self._nvml)
            return {"used_mib": int(info.used) // 2**20, "total_mib": int(info.total) // 2**20}
        except Exception as exc:  # NVML is telemetry; its absence is reported, never masked
            return {"error": f"{type(exc).__name__}: {exc}"}

    def physx_stats(self) -> dict:
        # the interface fills a PhysicsSceneStats struct per scene, keyed by the encoded stage id and path int
        try:
            import omni.physx.bindings._physx as pb
            from omni.physx import get_physx_simulation_interface  # noqa: F401 - ensures the physx runtime is up
            from pxr import UsdPhysics, UsdUtils, PhysicsSchemaTools
            stage = omni.usd.get_context().get_stage()
            stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
            stats = pb.acquire_physx_statistics_interface()
            fields = [f for f in dir(pb.PhysicsSceneStats) if not f.startswith("_")]
            out = {}
            for prim in stage.Traverse():
                if prim.IsA(UsdPhysics.Scene):
                    s = pb.PhysicsSceneStats()
                    path_int = PhysicsSchemaTools.sdfPathToInt(prim.GetPath())
                    ok = stats.get_physx_scene_statistics(stage_id, path_int, s)
                    row = {f: getattr(s, f) for f in fields if isinstance(getattr(s, f, None), (int, float))}
                    row["ok"] = bool(ok)
                    out[str(prim.GetPath())] = row
            if not out:
                out["note"] = "no UsdPhysics.Scene on the stage; replay poses from time samples, PhysX is idle"
            return out
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def fps(self) -> float | None:
        try:
            from omni.kit.viewport.utility import get_active_viewport
            return float(get_active_viewport().fps)
        except Exception:
            return None

    def snapshot(self) -> dict:
        d = self.d
        dyn = getattr(d, "dynamics", None)
        presentation = getattr(d, "presentation", {}) or {}
        return {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stage": d.stage_path, "kind": d.kind, "epoch_tdb": d._tdb_string_from_jd(d.jd) if d.jd else None, "preset": d.preset, "focus": d.focus, "playing": d.playing, "rate_key": d.rate_key, "renderer": self.settings.get("/rtx/rendermode"), "pt_spp": self.settings.get("/rtx/pathtracing/spp"), "fps": self.fps(), "gpu": self.gpu_memory(), "physx": self.physx_stats(), "markers_visible": sum(1 for m in presentation.get("markers", {}).values() if m.get("visible")), "paths_visible": sum(1 for p in presentation.get("paths", {}).values() if p.get("visible")), "eye_to_focus_km": presentation.get("eye_to_focus_km"), "dynamics": dyn.status() if dyn is not None and dyn.enabled else None, "recorder": self.recorder_state(), "labels_applied": self.labels_applied, "last_error": d.last_error}

    def tick(self) -> None:
        if not self.logging:
            return
        now = time.time()
        if now - self._last_log < self.log_cadence_s:
            return
        self._last_log = now
        self.root.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(self.snapshot(), default=str) + "\n")

    def status(self) -> dict:
        return {"root": str(self.root), "log": str(self.log_path), "logging": self.logging, "log_lines": sum(1 for _ in self.log_path.open()) if self.log_path.exists() else 0, "opened": self.opened, "labels_applied": self.labels_applied, "recorder": self.recorder_state(), "label_set": str(self.label_file)}


def command(director, params: dict) -> dict:
    """Dispatch: open (tools), labels, record, log_start, log_stop, snapshot, status."""
    if getattr(director, "inspector", None) is None:
        director.inspector = Inspector(director)
    insp = director.inspector
    action = str(params.get("action") or "status")
    if action == "open":
        return insp.open_tools(params.get("tools"))
    if action == "labels":
        return insp.apply_labels()
    if action == "record":
        return insp.record(params.get("frames"))
    if action == "log_start":
        insp.logging = True
        return insp.status()
    if action == "log_stop":
        insp.logging = False
        return insp.status()
    if action == "snapshot":
        return insp.snapshot()
    if action == "status":
        return insp.status()
    raise ValueError(f"unknown inspect action {action!r}; known: open, labels, record, log_start, log_stop, snapshot, status")
