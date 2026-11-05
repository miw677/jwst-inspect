"""Instrument factorial capture phases without changing control or sampler authority."""
import inspect
import os
import sys

from handoff import digest, install
from native_capture_phases import install_phases
from native_factorial_activity import ActivityCallbacks
from native_stage_timing import StageTrace


class TimedActivityCallbacks(ActivityCallbacks):
    """Retain the original factorial callbacks inside nested native timing spans."""

    def __init__(self, hook, session, controller):
        super().__init__(hook, session, controller)
        self.trace, self.cycle = None, None
        try:
            cycles = int(os.environ.get('G2_TIMELINE_CYCLES', '0'))
            if cycles < 0:
                raise ValueError('Native timeline cycle count must be nonnegative')
            if os.environ.get('G2_NATIVE_PNG_COMPLETION', 'updates') != 'updates':
                raise ValueError('Factorial timing requires unchanged native PNG completion')
            self.trace = StageTrace(self.root)
            owner = hook.capture_owner
            for target, method, stage in (
                    (hook, 'capture', 'capture'), (owner, 'capture', 'native_capture'),
                    (owner, '_prepare_sensor_frame', 'sensor_pose_preparation'),
                    (owner.storage, 'commit_pair', 'native_pair_persistence'),
                    (self, '_prepare', 'observation_preparation'),
                    (self.proxy, 'acquire', 'rgb_proxy_acquisition'),
                    (self, '_decide', 'decision'), (session, 'infer', 'model_inference')):
                self.trace.wrap(target, method, stage)
            readback = getattr(hook, 'target_readback', None)
            if readback is not None:
                for method, stage in (('read', 'target_readback'), ('_read_mount', 'target_mount_transform'),
                                      ('record', 'target_validation')):
                    self.trace.wrap(readback, method, stage)
                self.trace.wrap(readback, '_check_static_scene', 'target_scene_scan', result_metrics=True)
            module = inspect.getmodule(type(owner))
            self.trace.wrap_driver(module)
            self.trace.wrap(module, 'wait_for_viewport_frames_steps', 'viewport_wait')
            install_phases(owner, module, self.trace)
            import group3_capture
            self.trace.wrap(group3_capture, 'retain_pair', 'benchmark_pair_retention')
            sources = {str(inspect.getsourcefile(component)): digest(inspect.getsourcefile(component))
                       for component in (ActivityCallbacks, StageTrace, install_phases)}
            install(self.trace.root/'identity.json', {'schema': 'g2_native_factorial_stage_timing_v1',
                'role': self.root.name, 'clock': controller.clock, 'bindings': self.trace.bindings,
                'implementation_sha256': digest(__file__), 'thread_id': self.trace.owner,
                'sources': sources, 'target_readback': readback is not None,
                'qualification': 'Nested host timing retains ActivityCallbacks control and sampler checks; CPU progress and renderer waits do not establish native GPU execution or repair stale NVML timestamps'})
            if cycles:
                from native_cycle_timing import CycleTiming
                self.cycle = CycleTiming(self.root, controller)
        except BaseException:
            try:
                try:
                    if self.cycle is not None:
                        self.cycle.close()
                finally:
                    if self.trace is not None:
                        self.trace.close()
            finally:
                super().close()
            raise

    def bind_loop(self, recorder, control):
        """Attach native loop boundaries only when cycle profiling is selected."""
        if self.cycle is not None:
            self.cycle.bind_loop(recorder, control)

    def before_step(self, **kwargs):
        """Delegate the complete callback so its original sampler checks remain intact."""
        self.trace.step = kwargs['step']
        profile = False
        try:
            if self.cycle is not None:
                self.cycle.boundary(kwargs['step'])
            if self.cycle is None and self.trace.nvtx and self.trace.step == int(os.environ['G2_TIMELINE_STEP']):
                self.trace.nvtx.range_push('g2_capture_profile')
                profile = True
            with self.trace.span('before_step'):
                return super().before_step(**kwargs)
        except BaseException as error:
            if self.cycle is not None:
                self.cycle.note_failure(error)
            raise
        finally:
            try:
                if profile:
                    self.trace.nvtx.range_pop()
            finally:
                self.trace.step = None

    def after_step(self, step, action, telemetry):
        """Retain post-physics work under the preceding pre-action decision index."""
        if self.cycle is None:
            return super().after_step(step, action, telemetry)
        try:
            with self.cycle.trace.span('after_step'):
                return super().after_step(step, action, telemetry)
        except BaseException as error:
            self.cycle.note_failure(error)
            raise

    def close(self):
        """Preserve inherited completion evidence and restore every timing wrapper."""
        error = sys.exc_info()[1]
        try:
            super().close()
        except BaseException as failure:
            error = failure
            raise
        finally:
            try:
                if self.cycle is not None:
                    self.cycle.close(error)
            finally:
                if self.trace is not None:
                    self.trace.close()
