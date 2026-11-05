"""Overlap native PNG persistence with the other renderer inside one frozen pair."""
import functools
import inspect
from pathlib import Path

from handoff import digest


class PairQueue:
    """Retain capture delegates until both unchanged PNG validation tails finish."""

    def __init__(self, factory, trace, drain):
        self.factory, self.trace, self.drain = factory, trace, drain
        self.pending = []
        self.active = False

    def enqueue(self, path, resolution, capture, finish):
        if not self.active or any(item[0] == path for item in self.pending):
            raise ValueError('Native PNG queue is outside its pair or repeats a path')
        expected = (self.factory.realtime_renderer, self.factory.pathtraced_renderer)
        if len(self.pending) >= len(expected):
            raise ValueError('Native PNG queue exceeded the paired renderer count')
        mode = self.factory.settings.get('/rtx/rendermode')
        if mode != expected[len(self.pending)] or tuple(capture.resolution) != tuple(resolution):
            raise ValueError('Native PNG delegate disagrees with its renderer or resolution')
        self.pending.append((path, resolution, capture, finish, mode))
        with self.trace.span('png_deferred', mode) as metrics:
            metrics.update(path=str(path), frame_number=capture.frame_number, resolution=list(capture.resolution), pending=len(self.pending))
        return path

    def attach(self):
        original = self.factory.capture_pair_steps
        source = Path(inspect.getsourcefile(original)).resolve()
        self.trace.bindings.append({'stage': 'paired_png_completion', 'method': 'capture_pair_steps',
                                    'source': str(source), 'sha256': digest(source),
                                    'adapter_source': __file__, 'adapter_sha256': digest(__file__)})

        @functools.wraps(original)
        def paired(*args, **kwargs):
            if self.active or self.pending:
                raise ValueError('Native PNG queue retained an unfinished pair')
            self.active = True
            completed = False
            try:
                result = yield from original(*args, **kwargs)
                expected = (self.factory.realtime_renderer, self.factory.pathtraced_renderer)
                if tuple(item[-1] for item in self.pending) != expected:
                    raise ValueError('Native PNG queue omitted a renderer')
                with self.trace.span('pair_png_completion'):
                    with self.trace.span('native_capture_drain'):
                        self.drain()
                    for path, resolution, capture, finish, mode in self.pending:
                        with self.trace.span('deferred_png_validation', mode) as metrics:
                            actual = yield from finish(path, resolution)
                            if actual != path or not path.is_file() or not path.stat().st_size:
                                raise ValueError('Native PNG completion omitted its file')
                            metrics.update(path=str(path), frame_number=capture.frame_number, bytes=path.stat().st_size)
                completed = True
                return result
            finally:
                try:
                    if self.pending and not completed:
                        with self.trace.span('failed_pair_capture_drain'):
                            self.drain()
                finally:
                    self.pending.clear()
                    self.active = False

        self.factory.capture_pair_steps = paired
        self.trace.restores.append((self.factory, 'capture_pair_steps', original))
