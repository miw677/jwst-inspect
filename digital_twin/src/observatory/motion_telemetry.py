"""Image-free native drawable-ready timing with the renderer's frame and camera identity."""

import os
import time
from collections import deque

import omni.hydratexture
from carb.eventdispatcher import get_eventdispatcher
from omni.kit.widget.viewport.capture import Capture


def _matrix(value):
    if value is None:
        return None
    rows = list(value)
    if len(rows) == 16:
        return [float(item) for item in rows]
    return [float(item) for row in rows for item in row]


class DrawableTimeline:
    """Observe the viewport drawable-ready event without reading or saving image buffers."""

    def __init__(self, viewport, max_frames=None):
        self.viewport = viewport
        self.max_frames = int(os.environ.get("OBS_MOTION_TELEMETRY_MAX_FRAMES", 120000)) if max_frames is None else int(max_frames)
        if self.max_frames <= 0:
            raise ValueError(f"drawable timeline capacity must be positive, detected={self.max_frames}")
        self.rows = deque(maxlen=self.max_frames)
        self.dropped = 0
        self.observer = None
        self.texture = None
        self.active = True
        self.error = None
        self.phase = "startup"
        self.started_s = time.perf_counter()
        self.last_s = None
        self.last_frame = None
        timeline = self

        class Bootstrap(Capture):
            def capture(self, aov_map, frame_info, hydra_texture, result_handle):
                if timeline.active:
                    timeline.texture = hydra_texture
                    timeline.observer = get_eventdispatcher().observe_event(observer_name="observatory.motion.DrawableTimeline", event_name=omni.hydratexture.GLOBAL_EVENT_DRAWABLE_CHANGED, on_event=timeline._on_drawable, filter=hydra_texture.get_event_key())
                    timeline._record(frame_info, time.perf_counter(), None)
                self._set_completed(True)

        self.bootstrap = viewport.schedule_capture(Bootstrap())

    def _on_drawable(self, event):
        observed = time.perf_counter()
        if not self.active:
            return
        try:
            frame_info = self.texture.get_frame_info(event["result_handle"])
            self._record(frame_info, observed, event["presentation_key"])
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            raise

    def _record(self, info, observed, presentation_key):
        frame = (info.get("frame_number"), info.get("swh_frame_number"), info.get("subframe_count"))
        if frame == self.last_frame:
            return
        if len(self.rows) == self.max_frames:
            self.dropped += 1
        self.rows.append({"perf_counter_s": observed, "since_start_s": observed - self.started_s, "interval_s": observed - self.last_s if self.last_s is not None else None, "phase": self.phase, "frame_number": frame[0], "swh_frame_number": frame[1], "subframe_count": frame[2], "presentation_key": presentation_key, "resolution": list(info.get("resolution", ())), "view": _matrix(info.get("view")), "projection": _matrix(info.get("projection")), "progression": info.get("progression")})
        self.last_s = observed
        self.last_frame = frame

    def state(self, include_rows=True):
        result = {"schema": "observatory-drawable-timeline-v1", "metric": "renderer_drawable_ready", "qualification": "Renderer produced a native viewport drawable; operating-system presentation and scanout are not measured.", "active": self.active, "subscribed": self.observer is not None, "frames": len(self.rows), "dropped_frames": self.dropped, "capacity": self.max_frames, "error": self.error}
        if include_rows:
            result["rows"] = list(self.rows)
        return result

    def close(self):
        self.active = False
        if self.observer is not None:
            self.observer.reset()
            self.observer = None
        self.texture = None
        return self.state()
