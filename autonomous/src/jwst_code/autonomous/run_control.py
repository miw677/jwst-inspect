"""Handle run commands and stop signals at control-step boundaries."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
import signal
import time


class RunControl:
    """Cooperative control at control-step boundaries; never OS-suspend Isaac."""

    def __init__(self, root):
        self.path = Path(root)/"control.json"
        self.stop_requested = False
        self.pause_context = nullcontext
        self.handlers = {}
        import threading
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGINT", "SIGTERM", "SIGUSR1"):
                sig = getattr(signal, name, None)
                if sig is not None:
                    self.handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, self._stop)

    def _stop(self, *_):
        self.stop_requested = True

    def command(self):
        if self.stop_requested:
            return "stop"
        try:
            return json.loads(self.path.read_text(encoding="utf-8")).get("command", "resume")
        except FileNotFoundError:
            return "resume"

    def checkpoint(self, recorder):
        command = self.command()
        if command == "pause":
            with self.pause_context() as service_display:
                recorder.flush(state="paused")
                while command == "pause":
                    if service_display is not None:
                        service_display()
                    time.sleep(.1)
                    command = self.command()
        if command == "stop":
            return False
        if recorder.state == "paused":
            recorder.flush(state="running")
        return True

    def close(self):
        for sig, handler in self.handlers.items():
            signal.signal(sig, handler)
