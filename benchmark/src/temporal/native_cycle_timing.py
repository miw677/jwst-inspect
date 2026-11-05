"""Retain complete native decision cycles inside a bounded profiling window."""
import inspect
import os
from pathlib import Path
import sys
import time

from handoff import digest, install
from native_stage_timing import StageTrace


class CycleTiming:
    """Trace existing calls while preserving their order, arguments and results."""

    def __init__(self, root, controller):
        self.count = int(os.environ.get('G2_TIMELINE_CYCLES', '0'))
        self.first = int(os.environ['G2_TIMELINE_STEP'])
        if self.count <= 0 or self.first < 0 or os.environ.get('G2_NATIVE_TIMELINE', '0') != '1':
            raise ValueError('Complete cycle timing requires a positive window and native timeline')
        self.root = Path(root)/'loop'
        self.root.mkdir()
        self.trace = StageTrace(self.root)
        self.context, self.profile = None, False
        self.completed, self.reached, self.bound, self.closed = 0, False, False, False
        self.failure, self.begin_ns, self.end_ns, self.last_boundary = None, None, None, None
        self.sources = {str(inspect.getsourcefile(StageTrace)): digest(inspect.getsourcefile(StageTrace))}
        try:
            environment = controller.environment
            for target, method, stage in (
                    (environment, 'get_controller_inputs', 'controller_inputs'),
                    (controller, 'act', 'controller_action'),
                    (environment, 'request_flight_command', 'flight_command'),
                    (environment, 'step', 'environment_step'),
                    (environment, 'get_last_telemetry', 'telemetry_readback'),
                    (environment.sim, 'step', 'physics_step'),
                    (environment.sim, 'render', 'physics_render'),
                    (environment.scene, 'write_data_to_sim', 'physics_write'),
                    (environment.scene, 'update', 'physics_readback')):
                self.trace.wrap(target, method, stage)
        except BaseException as error:
            self.close(error)
            raise

    def bind_loop(self, recorder, control):
        """Bind recorder and command boundaries before the first native decision."""
        if self.bound or self.last_boundary is not None:
            raise ValueError('Cycle timing loop objects must be bound once before decisions')
        for target, method, stage in (
                (recorder, 'append', 'recorder_append'), (recorder, 'flush', 'recorder_flush'),
                (control, 'checkpoint', 'control_checkpoint'),
                (control, 'consume_flight_request', 'control_request')):
            self.trace.wrap(target, method, stage)
        from autonomous.environment.inspection_environment import run_inspection
        source = inspect.getsourcefile(run_inspection)
        self.sources[source] = digest(source)
        self.bound = True
        install(self.root/'identity.json', {'schema':'g2_native_cycle_timing_identity_v1',
            'role':self.root.parent.name, 'first_step':self.first, 'cycles':self.count,
            'thread_id':self.trace.owner, 'sources':self.sources, 'bindings':self.trace.bindings,
            'implementation_sha256':digest(__file__),
            'qualification':'Existing native calls are delegated unchanged; no additional tensor reads or synchronization'})

    def note_failure(self, error):
        """Retain the first failure without replacing its native exception."""
        if self.failure is None:
            self.failure = {'type':type(error).__name__, 'message':str(error)}

    def boundary(self, step):
        """Close each preceding cycle at the next pre-action callback entry."""
        if not self.bound or self.closed or type(step) is not int:
            raise ValueError('Native cycle boundary requires a bound open integer step')
        if self.last_boundary is not None and step != self.last_boundary+1:
            raise ValueError('Native cycle callbacks must retain consecutive decision boundaries')
        self.last_boundary = step
        if self.context is not None:
            context, self.context = self.context, None
            context.__exit__(None, None, None)
            self.completed += 1
            if self.completed == self.count:
                self.end_ns = time.monotonic_ns()
                self.trace.nvtx.range_pop()
                self.profile = False
                self.trace.step = None
                self.reached = True
        if step == self.first:
            self.begin_ns = time.monotonic_ns()
            self.trace.nvtx.range_push('g2_capture_profile')
            self.profile = True
        if self.profile:
            self.trace.step = step
            self.context = self.trace.span('decision_cycle')
            self.context.__enter__()

    def close(self, error=None):
        """Unwind an incomplete range and retain its explicit interrupted outcome."""
        if self.closed:
            return
        self.closed = True
        error = error or sys.exc_info()[1]
        if not self.reached:
            error = error or RuntimeError('Native execution ended before the complete cycle window boundary')
            self.note_failure(error)
        try:
            if self.context is not None:
                context, self.context = self.context, None
                context.__exit__(type(error), error, error.__traceback__)
        finally:
            try:
                if self.profile:
                    self.trace.nvtx.range_pop()
                    self.profile = False
            finally:
                self.trace.step = None
                self.trace.close()
                install(self.root/'receipt.json', {'schema':'g2_native_cycle_timing_v1',
                    'role':self.root.parent.name, 'first_step':self.first, 'requested_cycles':self.count,
                    'completed_cycles':self.completed, 'end_boundary_reached':self.reached,
                    'complete':self.reached and self.failure is None, 'failure':self.failure,
                    'start_ns':self.begin_ns, 'end_ns':self.end_ns, 'last_boundary':self.last_boundary,
                    'trace_sha256':digest(self.trace.root/'spans.jsonl'),
                    'stage_receipt_sha256':digest(self.trace.root/'receipt.json'),
                    'implementation_sha256':digest(__file__), 'sources':self.sources,
                    'bindings':self.trace.bindings,
                    'qualification':'Complete means every selected cycle reached its next callback boundary; host timings and GPU traces are diagnostic, not trajectory acceptance'})
