"""Hold sensor rendering after the real capture callback during PNG completion."""
import json
from pathlib import Path


def install_boundary(destination):
    from interface.group2 import group2_capture as module
    from omni.kit.widget.viewport.capture import MultiAOVFileCapture

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    original = module._write_viewport_png_steps
    sequence = 0

    def bounded(viewport, path, resolution, capture_to_file):
        nonlocal sequence
        index = sequence
        sequence += 1
        previous = viewport.updates_enabled
        record = {'sequence':index,'path':str(path),'updates_before':previous,'callback_received':False,'complete':False}

        class Capture(MultiAOVFileCapture):
            def capture(self, aov_map, frame_info, hydra_texture, result_handle):
                record['callback_received'] = True
                record['captured_frame'] = frame_info.get('frame_number')
                record['captured_swh_frame'] = frame_info.get('swh_frame_number')
                viewport.updates_enabled = False
                record['updates_at_callback'] = viewport.updates_enabled
                return super().capture(aov_map, frame_info, hydra_texture, result_handle)

        def save(api, filename):
            return api.schedule_capture(Capture(['LdrColor'], [str(filename)], viewport=api))

        try:
            result = yield from original(viewport, path, resolution, save)
            record['completion_frame'] = viewport.frame_info.get('frame_number')
            record['completion_swh_frame'] = viewport.frame_info.get('swh_frame_number')
            record['updates_at_completion'] = viewport.updates_enabled
            if not record['callback_received'] or record['updates_at_callback'] or record['updates_at_completion']:
                raise ValueError('Readback boundary did not hold viewport updates')
            record['complete'] = True
            return result
        finally:
            viewport.updates_enabled = previous
            record['updates_restored'] = viewport.updates_enabled == previous
            target = destination/f'capture_{index:06d}.json'
            temporary = target.with_suffix('.tmp')
            temporary.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
            temporary.replace(target)
            print(f'Readback boundary sequence={index} complete={record["complete"]} restored={record["updates_restored"]}',flush=True)

    module._write_viewport_png_steps = bounded
    print(f'Readback boundary installed destination={destination}',flush=True)
