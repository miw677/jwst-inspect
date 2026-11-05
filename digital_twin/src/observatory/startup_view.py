"""The composition the application opens on: source-configured actions dispatched through the runtime's own waited path once the stage, terrain and epoch are ready, before the first-frame capture, with a receipt."""

import json
import time
import uuid
from pathlib import Path

import numpy as np

from .common import atomic_json, knob, sha256, utc
from .layout import package_root

SCHEMA = "observatory-startup-view-receipt-v1"


def load_startup_view(path=None):
    """Read the startup composition; the path knob lets a session open on another declared view without editing source."""
    path = Path(path or knob("OBS_STARTUP_VIEW", str(package_root() / "config/observatory/startup_view.json")))
    data = json.loads(path.read_text())
    if data.get("schema") != "observatory-startup-view-v1":
        raise ValueError(f"unknown startup view schema in {path}")
    actions = data.get("actions")
    if not isinstance(actions, list) or not actions or any(not isinstance(item, list) or len(item) != 2 for item in actions):
        raise ValueError(f"startup view {path} needs a list of [action, params] pairs")
    return {"path": str(path), "sha256": sha256(path), **data}


class StartupView:
    """Dispatch the configured actions in order, wait for each accepted one, then let the renderer settle; the receipt names what ran and where the camera ended."""

    def __init__(self, runtime, view=None):
        self.runtime = runtime
        self.view = view or load_startup_view()
        self.history = []
        self.started = time.perf_counter()

    def dispatch_all(self):
        """Dispatch every action; an accepted action's operation id is returned so the caller can wait for it before the next."""
        pending = []
        for action, params in self.view["actions"]:
            params = dict(params)
            if action in ("focus", "preset") and "transition_s" not in params and self.view.get("transition_s"):
                params["transition_s"] = float(self.view["transition_s"])
            result = self.runtime.dispatch(action, source="startup", **params)
            if result["status"] == "error":
                raise RuntimeError(f"startup view action {action} failed: {result.get('message')}")
            self.history.append({"action": action, "params": params, "status": result["status"], "operation": result.get("operation")})
            if result["status"] == "accepted":
                pending.append(result["operation"])
        return pending

    def pending_done(self, operations):
        """True once every accepted startup action has completed; a cancelled or failed one is loud."""
        for identifier in operations:
            record = self.runtime.activity.operation(identifier)
            if record["event"] in ("action.failed", "action.cancelled"):
                raise RuntimeError(f"startup view action did not complete: {record['event']} {record.get('message', '')}")
            if record["event"] != "action.completed":
                return False
        return True

    def receipt(self, root, session, first_frame):
        """Write the receipt beside the other native startup evidence and return it."""
        r = self.runtime
        record = {
            "schema": SCHEMA,
            "utc": utc(),
            "session": session,
            "view": {key: self.view[key] for key in ("path", "sha256", "actions", "transition_s", "settle_frames") if key in self.view},
            "history": self.history,
            "camera": {
                "focus": r.focus,
                "preset": getattr(r, "preset", None),
                "eye_m": [float(v) for v in np.asarray(r.eye, dtype=float)],
                "target_m": [float(v) for v in np.asarray(r.target, dtype=float)],
                "distance_m": float(np.linalg.norm(np.asarray(r.eye, dtype=float) - np.asarray(r.target, dtype=float))),
                "resolution": list(map(int, r.view.resolution)),
            },
            "transport": {"playing": bool(r.playing), "rate_s_per_s": float(getattr(r, "rate", 1.0))},
            "exposure_mode": getattr(r, "exposure_mode", None),
            "enhanced_sky": bool(getattr(r, "sky_enhanced", False)),
            "epoch_utc": r.snapshot["clock"]["utc"],
            "first_frame": first_frame,
            "elapsed_s": time.perf_counter() - self.started,
        }
        path = Path(root) / "outputs/validation/native_startup_epoch" / session / uuid.uuid4().hex / "result.json"
        atomic_json(path, record)
        return {"path": str(path), **record}
