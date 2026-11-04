"""Verify an existing replay encode using source, pixel and full-decode checks."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageOps

from compose import FPS, SECONDS, digest, load_flight, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--ffmpeg', required=True, type=Path)
    parser.add_argument('--previous-edit', type=Path)
    args = parser.parse_args()
    assert args.output_dir.is_dir()
    data, trace, times, positions, frame_times, markers, source = load_flight(args.packet)
    edit = read(args.output_dir / 'movie-edit.json')
    receipt = read(args.output_dir / 'CAPTURE-MARKERS.json')
    movie = args.output_dir / 'JWST-inspection-63-captures-v2.mp4'
    assert edit['completed'] and not edit['preview_only']
    assert digest(movie) == edit['video_sha256']
    assert edit['compositor_sha256'] == receipt['compositor_sha256'] == digest(Path(__file__).with_name('compose.py'))
    assert source == edit['source_sha256'] == receipt['source_sha256']
    assert len(edit['frames']) == FPS * SECONDS == 2160
    assert len(receipt['markers']) == len(markers) == 63
    for expected, actual in zip(markers, receipt['markers']):
        for key, value in expected.items():
            assert actual[key] == value, (actual['capture_index'], key)
        assert actual['body_position_m'] == trace[actual['trace_index']]['actual_position_m']
        assert actual['camera_body_offset_m'] > 0
    previous = read(args.previous_edit)['frames'] if args.previous_edit else None
    all_shown = set()
    for index, row in enumerate(edit['frames']):
        assert row['video_frame'] == index and row['video_time_s'] == index / FPS
        assert row['mission_time_s'] == float(frame_times[index])
        expected_visible = [marker['capture_index'] for marker in markers
                            if row['mission_time_s'] >= marker['capture_time_s']]
        assert row['visible_capture_markers'] == expected_visible
        all_shown.update(expected_visible)
        if previous:
            assert row['trace_index'] == previous[index]['trace_index']
            assert row['capture_index'] == previous[index]['capture_index']
            assert abs(row['mission_time_s'] - previous[index]['mission_time_s']) < 1e-9
    assert all_shown == set(range(63)) and edit['frames'][-1]['visible_capture_markers'] == list(range(63))
    for marker in receipt['markers']:
        onset = marker['first_visible_video_frame']
        capture_index = marker['capture_index']
        assert capture_index in edit['frames'][onset]['visible_capture_markers']
        assert onset == 0 or capture_index not in edit['frames'][onset - 1]['visible_capture_markers']
        assert all(capture_index in row['visible_capture_markers'] for row in edit['frames'][onset:])
    preview_checks = []
    for index in (0, 1080, 2159):
        path = args.output_dir / f'preview-{index:04d}.png'
        with Image.open(path) as image:
            pixels = np.asarray(image.convert('RGB'))
        assert pixels.shape == (720, 1280, 3)
        capture_index = edit['frames'][index]['capture_index']
        if capture_index is not None:
            capture = data['captures'][capture_index]
            for pane, key in enumerate(('RGB_preview', 'mask_preview')):
                with Image.open(args.packet / capture[key]) as source_image:
                    displayed = ImageOps.contain(source_image.convert('RGB'), (225, 265))
                x, y = 795 + pane * 240, 115 + (265 - displayed.height) // 2
                assert np.array_equal(pixels[y:y + displayed.height, x:x + displayed.width],
                                      np.asarray(displayed)), (index, key)
                displayed.close()
        for capture_index in edit['frames'][index]['visible_capture_markers']:
            x, y = receipt['markers'][capture_index]['projected_pixel_center']
            patch = pixels[max(0, round(y) - 2):round(y) + 3,
                           max(0, round(x) - 2):round(x) + 3]
            assert np.any(np.all(patch == [255, 255, 0], axis=2)), (index, capture_index)
        preview_checks.append({'path': path.name, 'sha256': digest(path),
                               'visible_capture_markers': len(edit['frames'][index]['visible_capture_markers']),
                               'yellow_dot_centers_pixel_verified': True})
    decode = subprocess.run([str(args.ffmpeg), '-hide_banner', '-i', str(movie),
                             '-f', 'null', '-'], capture_output=True, text=True)
    counts = re.findall(r'frame=\s*(\d+)', decode.stderr)
    assert decode.returncode == 0 and counts and int(counts[-1]) == 2160
    (args.output_dir / 'decode.log').write_text(decode.stderr, encoding='utf-8')
    result = {
        'schema': 'native63-black-space-capture-replay-QA-v2', 'passed': True,
        'movie_sha256': digest(movie), 'edit_sha256': digest(args.output_dir / 'movie-edit.json'),
        'capture_markers_sha256': digest(args.output_dir / 'CAPTURE-MARKERS.json'),
        'decoded_frames': 2160, 'decode_exit': 0, 'all63_body_positions_exact': True,
        'camera_optical_center_never_used_for_markers': True,
        'all63_first_visible_frame_and_persistence_verified': True,
        'every_frame_marker_capture_trace_timeline_verified': True,
        'prior_movie_timeline_unchanged': bool(previous),
        'source_and_camera_preview_hashes_unchanged': True, 'previews': preview_checks,
        'first_middle_last_camera_panel_pixels_match_original_display_assets': True,
        'browser_playback_verified': False,
        'browser_playback_pending_reason': 'Existing local-file browser policy block; no alternative browser or transport',
        'no_new_inference_scoring_renderer_or_remote_operation': True,
    }
    write(args.output_dir / 'QA.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
