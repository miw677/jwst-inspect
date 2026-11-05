"""Depth-tested renderer annotation lines with pixel widths and explicit capture exclusion."""

import time

import omni.kit.app


class NativePathLines:
    """Own the native application's persistent world-line batch without authoring USD geometry."""

    def __init__(self):
        manager = omni.kit.app.get_app().get_extension_manager()
        if not manager.is_extension_enabled("isaacsim.util.debug_draw"):
            manager.set_extension_enabled_immediate("isaacsim.util.debug_draw", True)
        from isaacsim.util.debug_draw import _debug_draw

        self.module = _debug_draw
        self.draw = _debug_draw.acquire_debug_draw_interface()
        if self.draw.get_num_lines():
            _debug_draw.release_debug_draw_interface(self.draw)
            raise RuntimeError("native observatory paths require an unowned line batch in this application")
        self.suspension = 0
        self.payload = None
        self.count = 0
        self.metrics = {"backend": "isaacsim.util.debug_draw", "depth_test": "native_renderer", "width_units": "pixels", "lines": 0, "updates": 0, "suspended": False}

    def _check_owned(self):
        """Refuse another owner's lines; an emptied batch is not one, because Kit clears the whole batch whenever the timeline stops, the quit sequence included."""
        actual = self.draw.get_num_lines()
        if actual not in (0, self.count):
            raise RuntimeError(f"native annotation line ownership changed: expected={self.count} detected={actual}")
        if self.count and not actual:
            self.metrics["host_clears"] = self.metrics.get("host_clears", 0) + 1

    def update(self, payload):
        self.payload = payload
        if self.suspension:
            return
        self._paint()

    def _paint(self):
        started = time.perf_counter()
        self._check_owned()
        self.draw.clear_lines()
        self.count = 0
        if self.payload is not None:
            starts, ends, colors, widths = self.payload
            if starts:
                self.draw.draw_lines(starts, ends, colors, widths)
                self.count = len(starts)
        self.metrics.update(lines=self.count, updates=self.metrics["updates"] + 1, upload_s=time.perf_counter() - started, suspended=bool(self.suspension))

    def suspend(self):
        token = self.suspension
        self._check_owned()
        self.draw.clear_lines()
        self.suspension += 1
        self.count = 0
        self.metrics.update(lines=0, suspended=True)
        return token

    def restore(self, token):
        if self.suspension != token + 1:
            raise RuntimeError(f"native annotation capture holds must unwind in order: token={token} depth={self.suspension}")
        self.suspension = token
        if not self.suspension:
            self._paint()

    def close(self):
        self.suspend()
        self.payload = None
        self.module.release_debug_draw_interface(self.draw)
