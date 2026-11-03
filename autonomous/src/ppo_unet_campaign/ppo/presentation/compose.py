"""Compose a display-only native-flight replay from existing, qualified local assets.

No simulator, model, network, or browser is invoked. Camera images and predictions
are retained display assets. Yellow capture markers use physical craft positions,
not the offset camera optical center. See README.md for the CLI and evidence scope.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT, FPS, SECONDS, HOLD = 1280, 720, 24, 90, 4
CAPTURE_YELLOW = '#ffff00'
MATERIAL_NAMES = ('goldanodised', 'silverblanket', 'goldkapton', 'titanium', 'solarcell')


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def bound_preview(packet, relative):
    path = (packet / relative).resolve()
    assert path.is_relative_to(packet.resolve()) and path.is_file()
    return path


def load_flight(packet):
    data = read(packet / 'data.json')
    trace_path = packet / 'source/physical-trace.jsonl'
    captures_path = packet / 'source/captures.json'
    poses_path = packet / 'recognition/evidence/full/metadata/POSES.json'
    trace = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    captures = read(captures_path)
    poses = read(poses_path)['pairs']
    assert len(captures) == len(poses) == len(data['captures']) == 63
    assert data['stats']['decisions'] == 127
    times = np.array([row['t_s'] for row in trace])
    positions = np.array([row['actual_position_m'] for row in trace])
    frame_times = times[0] + (times[-1] - times[0]) * np.minimum(
        np.arange(FPS * SECONDS) / FPS / (SECONDS - HOLD), 1)
    markers = []
    for index, (capture, pose, display) in enumerate(zip(captures, poses, data['captures'])):
        assert pose['capture_index'] == display['capture_index'] == index
        time = capture['t_s']
        assert time == pose['sim_time_s'] == display['t_s']
        trace_index = int(np.argmin(np.abs(times - time)))
        body = pose['body_state']
        assert abs(times[trace_index] - time) < 1e-7 and abs(body['t_s'] - time) < 1e-7
        assert body['actual_position_m'] == trace[trace_index]['actual_position_m']
        assert pose['camera_position_m'] == capture['actual_camera_position_m']
        assert pose['source_rgb_sha256'] == display['rgb']['sha256'] == capture['image_sha256']
        first_frame = int(np.searchsorted(frame_times, time, side='left'))
        assert first_frame < len(frame_times) and frame_times[first_frame] >= time
        assert first_frame == 0 or frame_times[first_frame - 1] < time
        markers.append({
            'capture_index': index, 'capture_time_s': time,
            'trace_index': trace_index, 'trace_time_s': float(times[trace_index]),
            'body_position_m': positions[trace_index].tolist(),
            'pose_body_state': body,
            'camera_optical_center_m_not_used': pose['camera_position_m'],
            'camera_body_offset_m': float(np.linalg.norm(
                positions[trace_index] - np.asarray(pose['camera_position_m']))),
            'source_RGB_sha256': display['rgb']['sha256'],
            'flown_mask_sha256': display['flown_mask']['sha256'],
            'RGB_preview_sha256': digest(bound_preview(packet, display['RGB_preview'])),
            'mask_preview_sha256': digest(bound_preview(packet, display['mask_preview'])),
            'first_visible_video_frame': first_frame,
            'first_visible_video_time_s': first_frame / FPS,
            'first_visible_mission_time_s': float(frame_times[first_frame]),
            'persists_through_final_frame': True,
        })
    source = {name: digest(path) for name, path in {
        'data.json': packet / 'data.json', 'physical-trace.jsonl': trace_path,
        'captures.json': captures_path, 'POSES.json': poses_path}.items()}
    return data, trace, times, positions, frame_times, markers, source


def make_background(args, positions, home):
    geometry = np.load(args.geometry)
    mesh, path_ids = geometry['triangles'], geometry['path_ids']
    metadata = read(args.geometry_metadata)
    right = np.array([.70710678, .70710678, 0])
    up = np.array([-.35355339, .35355339, .8660254])
    depth = np.cross(right, up)
    combined = np.concatenate([positions, mesh.reshape(-1, 3), home[None, :]])
    projected = np.stack([combined @ right, combined @ up], 1)
    low, high = projected.min(0), projected.max(0)
    center = (low + high) / 2
    scale = min(740 / (high[0] - low[0]), 500 / (high[1] - low[1])) * .84

    def project(points):
        projected = (np.stack([points @ right, points @ up], -1) - center) * scale
        return np.stack([395 + projected[..., 0], 365 - projected[..., 1]], -1)

    fonts = {size: ImageFont.truetype(str(args.font), size) for size in (14, 17)}
    fonts[25] = ImageFont.truetype(str(args.bold_font), 25)
    image = Image.new('RGB', (WIDTH, HEIGHT), '#000000')
    backdrop = {'kind': 'solid black', 'drawn_stars': False}
    if args.backdrop:
        with Image.open(args.backdrop) as source:
            sky = ImageOps.fit(source.convert('RGB'), (740, 500), Image.Resampling.LANCZOS)
        sky = ImageEnhance.Brightness(sky).enhance(.32)
        image.paste(sky, (25, 115))
        backdrop = {
            'kind': 'existing astronomical photograph', 'sha256': digest(args.backdrop),
            'credit': 'ESO/S. Brunier', 'license': 'CC BY 4.0',
            'source': 'https://www.eso.org/public/images/eso0932a/',
            'transform': 'Center crop/resize to740x500; brightness0.32; left pane only',
            'scope': 'Illustrative, not calibrated sky or simulated camera evidence',
            'drawn_stars': False,
        }
    draw = ImageDraw.Draw(image)
    draw.text((25, 15), 'PPO inspection of JWST', font=fonts[25], fill='white')
    draw.text((25, 58), 'Recorded mission replay / actual camera images and model predictions', font=fonts[17], fill='#b8dce1')
    draw.text((25, 88), '3D schematic from recorded trajectory and canonical JWST geometry', font=fonts[14], fill='#aac4cc')
    materials = {}
    for name in MATERIAL_NAMES:
        source = next(args.material_assets.glob('*_' + name + '_basecolor.png'))
        with Image.open(source) as texture:
            mean = np.asarray(texture.convert('RGB')).reshape(-1, 3).mean(0)
        materials[name] = {'sha256': digest(source), 'mean_RGB': mean.tolist()}
    components = []
    for path in metadata['paths']:
        components.append('goldanodised' if 'Mirror/' in path else
                          'silverblanket' if '/Sunshield/' in path else
                          'solarcell' if '/SolarArray/' in path else
                          'goldkapton' if '/Bus/' in path else 'titanium')
    normals = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
    shade = np.abs(normals @ depth) / np.maximum(np.linalg.norm(normals, axis=1), 1e-10)
    triangles = project(mesh)
    for index in np.argsort(mesh.mean(1) @ depth):
        base = np.array(materials[components[path_ids[index]]]['mean_RGB'])
        color = tuple((base * (.55 + .45 * shade[index])).astype(int))
        draw.polygon([tuple(point) for point in triangles[index]], fill=color)
    draw.ellipse((26, 113, 31, 118), fill=CAPTURE_YELLOW)
    draw.text((38, 109), 'Capture positions', font=fonts[14], fill='#d3dadd')
    if args.backdrop:
        draw.text((25, 622), 'Illustrative sky: ESO/S. Brunier · CC BY 4.0', font=fonts[14], fill='#aac4cc')
    draw.text((795, 88), 'Actual RGB input', font=fonts[17], fill='#f0b83e')
    draw.text((1035, 88), 'Flown prediction', font=fonts[17], fill='#f0b83e')
    legend = [('Mirror', '#57b5f5'), ('Sunshield', '#f0b83e'), ('Body', '#e6575c'),
              ('Other labels', '#919191'), ('Background', '#141920')]
    for index, (label, color) in enumerate(legend):
        x, y = 795 + (index % 3) * 155, 385 + (index // 3) * 25
        draw.rectangle((x, y + 2, x + 12, y + 14), fill=color, outline='#c3cdd2')
        draw.text((x + 19, y), label, font=fonts[14], fill='#b8dce1')
    draw.text((25, 655), '63 captures | 127 decisions | 548.5 m flown | 0 contacts | 8.9 cm home error', font=fonts[17], fill='white')
    draw.text((25, 687), 'Recognition scores are reported separately; no navigation benefit shown.', font=fonts[14], fill='#b8dce1')
    return image, project, fonts, {'geometry_sha256': digest(args.geometry),
                                  'geometry_metadata_sha256': digest(args.geometry_metadata),
                                  'materials': materials, 'backdrop': backdrop}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('packet', 'geometry', 'geometry-metadata', 'material-assets', 'output-dir'):
        parser.add_argument('--' + flag, required=True, type=Path)
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/arial.ttf'))
    parser.add_argument('--bold-font', type=Path, default=Path('C:/Windows/Fonts/arialbd.ttf'))
    parser.add_argument('--backdrop', type=Path)
    parser.add_argument('--ffmpeg', type=Path)
    parser.add_argument('--preview-index', type=int, default=1080)
    parser.add_argument('--encode', action='store_true')
    args = parser.parse_args()
    assert 0 <= args.preview_index < FPS * SECONDS
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        prior_marker = args.output_dir / 'CAPTURE-MARKERS.json'
        assert prior_marker.is_file() and read(prior_marker).get('schema') == 'native63-exact-body-capture-markers-v2', 'Fresh output folder or this compositor preview folder required'
    assert not (args.output_dir / 'JWST-inspection-63-captures-v2.mp4').exists(), 'Existing movie must be preserved'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data, trace, times, positions, frame_times, markers, sources = load_flight(args.packet)
    home = np.array(data['route']['home_m'])
    background, project, fonts, context = make_background(args, positions, home)
    projected_trace, projected_home = project(positions), project(home[None, :])[0]
    for marker in markers:
        marker['projected_pixel_center'] = project(np.array([marker['body_position_m']]))[0].tolist()
    marker_receipt = {
        'schema': 'native63-exact-body-capture-markers-v2', 'captures': 63,
        'position_rule': 'Exact physical-trace sample atcapturetime; equal to retained POSES.body_state.actual_position_m; never camera optical center',
        'visibility_rule': 'First frame whose missiontime>=capturetime, then persist throughframe2159',
        'color': CAPTURE_YELLOW, 'radius_px': 2.5, 'source_sha256': sources,
        'compositor_sha256': digest(__file__), 'markers': markers,
    }
    write(args.output_dir / 'CAPTURE-MARKERS.json', marker_receipt)
    movie = args.output_dir / 'JWST-inspection-63-captures-v2.mp4'
    process = None
    if args.encode:
        assert args.ffmpeg and args.ffmpeg.is_file() and not movie.exists()
        process = subprocess.Popen([str(args.ffmpeg), '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1280x720', '-r', '24', '-i', 'pipe:0',
            '-an', '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-crf', '20',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-n', str(movie)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    cache, edits = {}, []
    capture_times = [capture['t_s'] for capture in data['captures']]
    selected = {0, 1080, 2159}
    for frame in range(FPS * SECONDS) if args.encode else [args.preview_index]:
        time = float(frame_times[frame])
        trace_index = max(0, bisect.bisect_right(times, time) - 1)
        capture_index = bisect.bisect_right(capture_times, time) - 1
        image = background.copy()
        draw = ImageDraw.Draw(image)
        indices = list(range(0, trace_index, 30)) + [trace_index]
        if len(indices) > 1:
            draw.line([tuple(projected_trace[index]) for index in indices], fill='#57b5f5', width=3)
        inspector = projected_trace[trace_index]
        for point, color in [(projected_home, '#f0b83e'), (inspector, '#b8e771')]:
            x, y = point
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline='white')
        hx, hy = projected_home
        ix, iy = inspector
        draw.line((hx, hy, hx + 20, hy - 25), fill='#f0b83e')
        draw.text((hx + 23, hy - 36), 'Home', font=fonts[14], fill='#f0b83e')
        draw.line((ix, iy, ix - 20, iy + 25), fill='#b8e771')
        draw.text((ix - 65, iy + 26), 'Inspector', font=fonts[14], fill='#b8e771')
        visible_markers = []
        for marker in markers:
            if time >= marker['capture_time_s']:
                x, y = marker['projected_pixel_center']
                draw.ellipse((x - 2.5, y - 2.5, x + 2.5, y + 2.5), fill=CAPTURE_YELLOW)
                visible_markers.append(marker['capture_index'])
        draw.text((795, 455), f'Simulated mission {int(time // 60)}m {time % 60:04.1f}s / 112m 30.9s', font=fonts[17], fill='white')
        draw.text((795, 486), 'Replay speed 78.5x / 4 s final hold', font=fonts[14], fill='#b8dce1')
        draw.text((795, 515), 'Continuous recorded trajectory; no cuts', font=fonts[14], fill='#b8dce1')
        if capture_index >= 0:
            if capture_index not in cache:
                for cached in cache.values():
                    for picture in cached:
                        picture.close()
                capture = data['captures'][capture_index]
                cache = {capture_index: []}
                for key in ('RGB_preview', 'mask_preview'):
                    with Image.open(bound_preview(args.packet, capture[key])) as picture:
                        cache[capture_index].append(ImageOps.contain(picture.convert('RGB'), (225, 265)))
            for index, picture in enumerate(cache[capture_index]):
                image.paste(picture, (795 + index * 240, 115 + (265 - picture.height) // 2))
            draw.text((795, 552), f'Capture {capture_index + 1}/63 at {capture_times[capture_index]:,.1f} simulated s', font=fonts[17], fill='#f0b83e')
            draw.text((795, 581), f'Image age {time - capture_times[capture_index]:.1f} simulated seconds', font=fonts[14], fill='#b8dce1')
        else:
            draw.text((795, 220), 'No onboard capture yet', font=fonts[17], fill='#b8dce1')
        if not args.encode or frame in selected:
            image.save(args.output_dir / f'preview-{frame:04d}.png')
        if process:
            process.stdin.write(image.tobytes())
        edits.append({'video_frame': frame, 'video_time_s': frame / FPS, 'mission_time_s': time,
                      'trace_index': trace_index, 'capture_index': capture_index if capture_index >= 0 else None,
                      'visible_capture_markers': visible_markers})
    if process:
        process.stdin.close()
        error = process.stderr.read().decode(errors='replace')
        assert process.wait() == 0, error
    receipt = {
        'schema': 'native63-black-space-capture-replay-v2', 'completed': bool(process),
        'preview_only': not bool(process), 'seconds': SECONDS, 'fps': FPS, 'final_hold_s': HOLD,
        'cuts': False, 'video_sha256': digest(movie) if process else None,
        'compositor_sha256': digest(__file__), 'source_sha256': sources, 'context': context,
        'capture_markers_sha256': digest(args.output_dir / 'CAPTURE-MARKERS.json'),
        'scope': 'Existing qualified simulator mission; schematic CAD, exact recorded trajectory/body markers, actual retained RGB/flown masks. No new coverage, recognition or navigation advantage.',
        'browser_playback_verified': False, 'frames': edits,
    }
    write(args.output_dir / ('movie-edit.json' if process else 'preview-edit.json'), receipt)
    print(json.dumps({'encoded': bool(process), 'preview': str(args.output_dir / f'preview-{args.preview_index:04d}.png'), 'video_sha256': receipt['video_sha256']}))


if __name__ == '__main__':
    main()
