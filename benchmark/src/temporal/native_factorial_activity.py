"""Retain native factorial callback intervals without changing control decisions."""
import json
import time

from handoff import digest, install
from native_independent_controls import ControlCallbacks
from native_process_activity import check_active, close_active


class ActivityCallbacks(ControlCallbacks):
    """Bracket actual callbacks and preserve interrupted timing evidence."""

    def __init__(self, hook, session, controller):
        super().__init__(hook, session, controller)
        self.activity_root = self.root/'factorial-activity'
        try:
            self.activity_root.mkdir()
            self.activity_stream = (self.activity_root/'spans.jsonl').open('x')
        except BaseException:
            super().close()
            raise
        self.activity_count = 0
        self.activity_failed = False

    def before_step(self, **kwargs):
        start, status = time.monotonic_ns(), 'interrupted'
        try:
            check_active('callback_start', role=self.root.name)
            result = super().before_step(**kwargs)
            check_active('callback_end', role=self.root.name)
            status = 'completed'
            return result
        finally:
            self.activity_failed |= status != 'completed'
            self.activity_stream.write(json.dumps({'role': self.root.name, 'step': kwargs['step'],
                'start_ns': start, 'end_ns': time.monotonic_ns(), 'status': status})+'\n')
            self.activity_stream.flush()
            self.activity_count += 1

    def close(self):
        try:
            close_active(self.root.name)
            super().close()
        finally:
            self.activity_stream.close()
            install(self.activity_root/'receipt.json', {'schema': 'g2_factorial_callback_activity_v1',
                'spans': self.activity_count, 'failed': self.activity_failed,
                'trace_sha256': digest(self.activity_root/'spans.jsonl'), 'implementation_sha256': digest(__file__)})
