"""Observe real viewport capture waits without changing renderer settings."""
import json
from pathlib import Path
import time


def install_trace(destination):
    from interface.group2 import group2_capture as capture
    from interface.isaac.isaac_camera_display import RENDER_SETTINGS_TO_RESTORE
    import torch

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    builder = capture.build_viewport_factory_class
    active = {}
    sequence = 0

    def count_steps(generator, name):
        count = 0
        started = time.monotonic()
        process_started = time.process_time()
        thread_started = time.thread_time()
        resumed_wall = resumed_thread = 0.0
        try:
            while True:
                try:
                    resume_wall = time.monotonic()
                    resume_thread = time.thread_time()
                    try:
                        value = next(generator)
                    finally:
                        resumed_wall += time.monotonic()-resume_wall
                        resumed_thread += time.thread_time()-resume_thread
                except StopIteration as done:
                    return done.value
                count += 1
                yield value
        finally:
            generator.close()
            if active:
                active[name] = {'updates':count, 'elapsed_s':time.monotonic()-started, 'process_cpu_s':time.process_time()-process_started, 'thread_cpu_s':time.thread_time()-thread_started, 'generator_resume_wall_s':resumed_wall, 'generator_resume_thread_cpu_s':resumed_thread, 'cpu_scope':'Process includes all native threads; thread includes caller work between yields. Nested phases overlap and must not be added to total.'}

    for name in ('wait_for_viewport_frames_steps', '_write_viewport_png_steps'):
        original = getattr(capture, name)
        def wrapped(*args, _original=original, _name=name, **kwargs):
            return (yield from count_steps(_original(*args, **kwargs), _name))
        setattr(capture, name, wrapped)

    def traced_builder(*args, **kwargs):
        cls = builder(*args, **kwargs)
        original = cls._capture_renderer_steps

        def traced(self, camera_path, renderer_mode, output_name, path_trace_spp=None):
            nonlocal sequence
            if active:
                raise ValueError('Render tracing requires the existing single scene owner')
            active.update(sequence=sequence, camera_path=camera_path, renderer_mode=renderer_mode, output_name=output_name, path_trace_spp=path_trace_spp, torch_seed=torch.initial_seed(), settings_before={key:self.settings.get(key) for key in RENDER_SETTINGS_TO_RESTORE}, complete=False)
            sequence += 1
            try:
                result = yield from count_steps(original(self, camera_path, renderer_mode, output_name, path_trace_spp), 'total')
                active['complete'] = True
                return result
            finally:
                active['settings_after'] = {key:self.settings.get(key) for key in RENDER_SETTINGS_TO_RESTORE}
                target = destination/f'capture_{active["sequence"]:06d}.json'
                temporary = target.with_suffix('.tmp')
                temporary.write_text(json.dumps(active, indent=2, allow_nan=False)+'\n')
                temporary.replace(target)
                print(f'Render trace sequence={active["sequence"]} renderer={renderer_mode} complete={active["complete"]} path={target}', flush=True)
                active.clear()

        cls._capture_renderer_steps = traced
        return cls

    capture.build_viewport_factory_class = traced_builder
    print(f'Render tracing installed destination={destination} changes_settings={False}', flush=True)
