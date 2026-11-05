"""Audit retained damage geometry at delivered camera epochs without assigning visibility."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'generation'))
from run_roots import refusal


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def reference(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': digest(path), 'bytes': path.stat().st_size}


def checked(ref):
    path = Path(ref['path']).resolve()
    if digest(path) != ref['sha256'] or ('bytes' in ref and path.stat().st_size != ref['bytes']):
        raise ValueError(f'Damage geometry source changed: {path}')
    return path


def write(path, value):
    temporary = Path(path).with_suffix(Path(path).suffix + '.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


def ns(stamp):
    if set(stamp) != {'sec', 'nanosec'} or any(type(value) is not int for value in stamp.values()):
        raise ValueError('Camera timestamp is not an integer clock stamp')
    return stamp['sec'] * 10**9 + stamp['nanosec']


def resolution(path):
    """Read only the PNG dimension header without decoding an image buffer."""
    with Path(path).open('rb') as stream:
        header = stream.read(24)
    if header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
        raise ValueError('Retained RGB lacks a PNG dimension header')
    return list(struct.unpack('>II', header[16:24]))


def projection_inputs(root):
    root = Path(root).resolve()
    capture, audit = root/'full/capture/result.json', root/'full/audit/summary.json'
    result, report = load(capture), load(audit)
    if report.get('passed') is not True or not report.get('complete_input') or report['capture_sha256'] != digest(capture):
        raise ValueError('Static projection diagnostic did not pass its unchanged raw residual gate')
    cameras = []
    for item in result['frames']:
        path = capture.parent/item['directory']/'camera.json'
        if digest(path) != item['artifacts']['camera.json']:
            raise ValueError('Projection camera differs from its completed capture')
        cameras.append((path, load(path)))
    first = cameras[0][1]
    for _, camera in cameras:
        for field in ('resolution', 'meters_per_unit'):
            if camera[field] != first[field]:
                raise ValueError('Projection diagnostic contains mixed camera settings')
        if camera['frame']['camera_calibration'] != first['frame']['camera_calibration']:
            raise ValueError('Projection diagnostic contains mixed declared optics')
        if camera['geometry_pass']['camera_params']['cameraProjection'] != first['geometry_pass']['camera_params']['cameraProjection']:
            raise ValueError('Projection diagnostic contains mixed effective projection matrices')
    return {'capture': reference(capture), 'audit': reference(audit), 'camera': reference(cameras[0][0]),
            'scope': report['scope'], 'projection': first['geometry_pass']['camera_params']['cameraProjection'],
            'calibration': first['frame']['camera_calibration'], 'resolution': first['resolution'],
            'meters_per_unit': first['meters_per_unit'], 'original_live_rgb_calibrated': False}


def prepare(review, output, *, projection_root):
    """Bind every delivered damage observation and its exact retained source bytes."""
    review, output = Path(review).resolve(), Path(output).resolve()
    if output.exists() or refusal(output) or output.is_relative_to(review) or review.is_relative_to(output):
        raise ValueError('Damage geometry preparation requires new storage separate from review inputs')
    receipt_path = review/'result/receipt.json'
    receipt, manifest = load(receipt_path), load(review/'result/manifest.json')
    if not receipt.get('factorial_event_windows_verified') or not receipt.get('collection_leakage_check_passed'):
        raise ValueError('Damage geometry requires the complete reviewed factorial collection')
    projection = projection_inputs(projection_root)
    epsilon = float(os.environ.get('G2_DAMAGE_GEOMETRY_EPS', '1e-9'))
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('G2_DAMAGE_GEOMETRY_EPS must be finite and positive')
    projection['clipping_epsilon'] = epsilon
    files, frames, streams, truths, publications = {}, [], [], {}, set()
    def bind(path):
        ref = reference(path)
        files[ref['path']] = ref
        return ref
    for ref in (projection['capture'], projection['audit'], projection['camera']):
        files[ref['path']] = ref
    bind(receipt_path)
    bind(review/'result/manifest.json')
    for condition in receipt['conditions']:
        for role in condition['roles']:
            events = [event for event in role['events']['events'] if event['event_id'].endswith('/damage')]
            if not events:
                continue
            if len(events) != 1:
                raise ValueError('A retained stream has ambiguous damage event identity')
            relative = f'{condition["case"]}/temporal/{role["role"]}/episode.json'
            episode_path = review/'result'/relative
            if digest(episode_path) != manifest[relative]['sha256']:
                raise ValueError('Episode differs from its reviewed snapshot')
            episode = load(episode_path)
            temporal_receipt = checked(condition['new_temporal_receipt'])
            root = temporal_receipt.parent.parent
            native = root/'native'/role['role']
            applied_path = root/events[0]['evidence']['path']
            if digest(applied_path) != events[0]['evidence']['sha256']:
                raise ValueError('Damage event differs from applied native control')
            applied = load(applied_path)
            if not applied['damage_enabled'] or not applied['visual_override_verified']:
                raise ValueError('Damage-labelled stream lacks an effective native override')
            truth_path = checked(applied['truth'])
            truth = load(truth_path)
            if applied['effective'] != sorted(set(truth['original_hole_indices']+truth['hole_face_indices'])):
                raise ValueError('Applied native hole faces differ from the retained realization')
            scene = checked(truth['source_scene'])
            publication = scene.parent/'PUBLICATION_MANIFEST.csv'
            if not publication.is_file():
                raise ValueError('Pinned scene lacks its publication manifest')
            if publication not in publications:
                with publication.open() as stream:
                    for item in csv.DictReader(stream):
                        path = (scene.parent/item['path']).resolve()
                        if not path.is_relative_to(scene.parent) or digest(path) != item['sha256'] or path.stat().st_size != int(item['bytes']):
                            raise ValueError('Published scene composition differs from its manifest')
                        bind(path)
                reproduction_path = scene.parent/'REPRODUCE.json'
                reproduction = load(reproduction_path)
                if reproduction.get('schema') != 'jwst-asset-reproduce-v1' or str(reproduction_path) not in files:
                    raise ValueError('Published scene lacks a manifest-bound reproduction record')
                for item in reproduction['inputs']:
                    path = checked(item)
                    if not path.is_relative_to('/data/shared/raw'):
                        raise ValueError(f'Published scene external input is outside the raw archive: {path}')
                    bind(path)
                publications.add(publication)
            bind(publication)
            binding_path = native/'frame-binding.json'
            binding = load(binding_path)
            for path in (episode_path, temporal_receipt, applied_path, truth_path, binding_path, native/'condition.json'):
                bind(path)
            truths[digest(truth_path)] = {'truth': bind(truth_path), 'scene': bind(scene), 'publication': bind(publication)}
            selected = 0
            for packet in episode['packets']:
                channel = packet['temporal']['channels']['camera_rgb']
                if not channel['valid']:
                    continue
                image = (root/packet['camera_observation']['image_asset_ref']).resolve()
                if not image.is_relative_to(root) or digest(image) != episode['assets'][packet['camera_observation']['image_asset_ref']]:
                    raise ValueError('Delivered camera image differs from the episode asset')
                frame_path = image.parent/'frame.json'
                frame = load(frame_path)
                if frame['camera_calibration'] != projection['calibration'] or resolution(image) != projection['resolution']:
                    raise ValueError('Delivered camera differs from the static projection diagnostic')
                if frame['scene'] != binding['native_scene'] or frame['scene']['source_usd'] != str(scene):
                    raise ValueError('Delivered camera differs from the native scene binding')
                acquisition, arrival, decision = ns(channel['acquisition_time']), ns(channel['arrival_time']), ns(packet['temporal']['decision_time'])
                if not 0 <= acquisition <= arrival <= decision or decision-acquisition > channel['max_age_ns']:
                    raise ValueError('Damage geometry refuses a future or stale camera packet')
                frames.append({'case': condition['case'], 'role': role['role'], 'episode_id': episode['lineage']['episode_id'],
                               'step': packet['temporal']['step_index'], 'event_id': events[0]['event_id'], 'onset_ns': events[0]['onset_ns'],
                               'acquisition_ns': acquisition, 'arrival_ns': arrival, 'decision_ns': decision,
                               'image': bind(image), 'frame': bind(frame_path), 'binding': bind(binding_path), 'truth_sha256': digest(truth_path)})
                selected += 1
            streams.append({'case': condition['case'], 'role': role['role'], 'decisions': len(episode['packets']),
                            'valid_delivered_frames': selected, 'unavailable_camera_decisions': len(episode['packets'])-selected})
            print(f'Damage geometry prepared case={condition["case"]} role={role["role"]} delivered={selected} decisions={len(episode["packets"])}', flush=True)
    if not frames:
        raise ValueError('Reviewed damage streams have no delivered camera observations')
    output.mkdir(parents=True)
    result = {'schema': 'g2_damage_geometry_inputs_v1', 'implementation': reference(__file__), 'review': reference(receipt_path),
              'projection': projection, 'truths': truths, 'frames': frames, 'streams': streams, 'sources': files,
              'evaluator_only': True, 'observable_time_measured': False, 'per_acquisition_mount_verified': False,
              'mount_assumption': 'Use the retained startup mount conditionally; these historical streams contain no per-acquisition target readback'}
    write(output/'inputs.json', result)
    print(f'Damage geometry manifest frames={len(frames)} sources={len(files)} output={output/"inputs.json"}', flush=True)
    return result


def triangles(torch, truth, scene):
    """Read the real USD topology and transform all removed-face triangles on CUDA."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(scene))
    prim = stage.GetPrimAtPath(truth['prim'])
    if not prim or not prim.IsA(UsdGeom.Mesh):
        raise ValueError('Pinned damage prim is absent or is not a mesh')
    mesh = UsdGeom.Mesh(prim)
    counts = torch.tensor(list(mesh.GetFaceVertexCountsAttr().Get()), device='cuda', dtype=torch.int64)
    indices = torch.tensor(list(mesh.GetFaceVertexIndicesAttr().Get()), device='cuda', dtype=torch.int64)
    points = torch.tensor([list(point) for point in mesh.GetPointsAttr().Get()], device='cuda', dtype=torch.float64)
    holes = torch.tensor(truth['hole_face_indices'], device='cuda', dtype=torch.int64)
    if len(counts) != truth['face_count'] or list(mesh.GetHoleIndicesAttr().Get() or []) != truth['original_hole_indices']:
        raise ValueError('Pinned damage mesh topology differs from native realization')
    if not len(holes) or bool(((holes < 0) | (holes >= len(counts))).any()) or len(torch.unique(holes)) != len(holes):
        raise ValueError('Damage face identifiers are empty, duplicated or outside topology')
    if bool((counts < 3).any()) or int(counts.sum()) != len(indices) or not bool(torch.isfinite(points).all()):
        raise ValueError('Damage source geometry has invalid faces or coordinates')
    starts = counts.cumsum(0)-counts
    sizes = counts[holes]-2
    owners = torch.repeat_interleave(holes, sizes)
    offsets = torch.arange(int(sizes.sum()), device='cuda')-torch.repeat_interleave(sizes.cumsum(0)-sizes, sizes)+1
    corners = torch.stack((starts[owners], starts[owners]+offsets, starts[owners]+offsets+1), dim=1)
    cache = UsdGeom.XformCache()
    source = stage.GetPrimAtPath(truth['source_default_prim'])
    if not source or source != stage.GetDefaultPrim():
        raise ValueError('Pinned source default prim differs from the native realization')
    transform = torch.tensor([list(row) for row in cache.GetLocalToWorldTransform(prim)], device='cuda', dtype=torch.float64)
    source_transform = torch.tensor([list(row) for row in cache.GetLocalToWorldTransform(source)], device='cuda', dtype=torch.float64)
    homogeneous = torch.cat((points, torch.ones_like(points[:, :1])), dim=1)
    world = (homogeneous@transform@torch.linalg.inv(source_transform))[indices[corners]]
    return world, float(UsdGeom.GetStageMetersPerUnit(stage)), [str(layer.realPath) for layer in stage.GetUsedLayers() if layer.realPath]


def project_batch(torch, geometry, selected, projection):
    """Conservatively reject triangles only when a complete clipping half-space excludes them."""
    dtype, device = torch.float64, 'cuda'
    frames = [load(checked(row['frame'])) for row in selected]
    poses = torch.tensor([frame['camera_world_transform_gt'] for frame in frames], dtype=dtype, device=device)
    mounts = torch.tensor([load(checked(row['binding']))['mount_world_matrix'] for row in selected], dtype=dtype, device=device)
    if not bool(torch.isfinite(poses).all()) or not bool(torch.isfinite(mounts).all()):
        raise ValueError('Camera or scene mount contains nonfinite coordinates')
    local = torch.einsum('tvi,bij->btvj', geometry, mounts@torch.linalg.inv(poses))
    matrix = torch.tensor(projection['projection'], dtype=dtype, device=device).reshape(4, 4)
    clip = local@matrix
    depth = -local[..., 2]
    near, far = projection['calibration']['clipping_range']
    halfspaces = torch.stack((clip[..., 0]+clip[..., 3], clip[..., 3]-clip[..., 0], clip[..., 1]+clip[..., 3],
                             clip[..., 3]-clip[..., 1], depth-near, far-depth), dim=-1)
    epsilon = projection['clipping_epsilon']
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('Bound clipping epsilon must be finite and positive')
    outside_triangle = (halfspaces < -epsilon).all(dim=2).any(dim=-1)
    outside = outside_triangle.all(dim=1)
    straddle = ((depth < near+epsilon).any(dim=2) & (depth > near-epsilon).any(dim=2) & ~outside_triangle).any(dim=1)
    positive = (depth > near+epsilon).all(dim=(1, 2))
    denominator = clip[..., 3].clamp_min(epsilon)
    pixels = clip[..., :2]/denominator[..., None]
    width, height = projection['resolution']
    pixels = pixels*torch.tensor([width/2, -height/2], dtype=dtype, device=device)+torch.tensor([width/2, height/2], dtype=dtype, device=device)
    bounds = torch.cat((pixels.amin(dim=(1, 2)), pixels.amax(dim=(1, 2))), dim=1)
    summary = torch.stack((outside, straddle, positive, depth.amin(dim=(1, 2)), depth.amax(dim=(1, 2)), (~outside_triangle).sum(dim=1)), dim=1)
    return summary.cpu().tolist(), bounds.cpu().tolist()


def run(torch, manifest, output, *, batch_frames=None):
    """Measure every retained delivered damage view under the recorded static projection model."""
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    data = load(manifest)
    if data.get('schema') != 'g2_damage_geometry_inputs_v1' or checked(data['implementation']) != Path(__file__).resolve():
        raise ValueError('Damage geometry manifest uses another implementation')
    if output.exists() or refusal(output) or output.is_relative_to(manifest.parent) or manifest.parent.is_relative_to(output):
        raise ValueError('Geometry results require a new directory separate from prepared inputs')
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1:
        raise ValueError('Damage geometry requires a scheduled single-device CUDA allocation')
    batch = int(os.environ.get('G2_DAMAGE_GEOMETRY_BATCH_FRAMES', '32')) if batch_frames is None else int(batch_frames)
    if batch <= 0:
        raise ValueError('Damage geometry batch size must be positive')
    for ref in data['sources'].values():
        checked(ref)
    expected_uuid = os.environ['G2_DAMAGE_EXPECTED_GPU_UUID']
    detected_uuid = str(torch.cuda.get_device_properties(0).uuid)
    if detected_uuid.removeprefix('GPU-') != expected_uuid.removeprefix('GPU-'):
        raise ValueError(f'Damage geometry GPU UUID detected={detected_uuid} expected={expected_uuid}')
    start, results = time.monotonic(), []
    output.mkdir(parents=True)
    print(f'Damage geometry start frames={len(data["frames"])} batch={batch} device={torch.cuda.get_device_name(0)} uuid={detected_uuid} output={output}', flush=True)
    for identity, refs in data['truths'].items():
        truth = load(checked(refs['truth']))
        geometry, units, layers = triangles(torch, truth, checked(refs['scene']))
        missing = [str(Path(path).resolve()) for path in layers if str(Path(path).resolve()) not in data['sources']]
        if units != data['projection']['meters_per_unit'] or missing:
            raise ValueError(f'Scene binding differs units={units} expected_units={data["projection"]["meters_per_unit"]} unbound_layers={missing}')
        selected = [row for row in data['frames'] if row['truth_sha256'] == identity]
        for begin in range(0, len(selected), batch):
            group = selected[begin:begin+batch]
            summaries, bounds = project_batch(torch, geometry, group, data['projection'])
            for row, summary, box in zip(group, summaries, bounds, strict=True):
                outside, straddle, finite_bounds, minimum, maximum, candidates = summary
                status = 'outside_recorded_static_projection' if outside else 'near_plane_straddle_requires_clipping' if straddle else 'possible_intersection_requires_visibility'
                results.append({key: row[key] for key in ('case', 'role', 'episode_id', 'step', 'event_id', 'onset_ns', 'acquisition_ns', 'arrival_ns', 'decision_ns')} |
                               {'image_sha256': row['image']['sha256'], 'frame_sha256': row['frame']['sha256'], 'truth_sha256': identity,
                                'status': status, 'minimum_camera_depth_m': minimum*units, 'maximum_camera_depth_m': maximum*units,
                                'candidate_triangles': int(candidates), 'left_px': box[0] if finite_bounds else None, 'top_px': box[1] if finite_bounds else None,
                                'right_px': box[2] if finite_bounds else None, 'bottom_px': box[3] if finite_bounds else None, 'observable_ns': None})
            print(f'Damage geometry progress frames={len(results)} total={len(data["frames"])} elapsed_s={time.monotonic()-start} peak_cuda_bytes={torch.cuda.max_memory_reserved()}', flush=True)
    if len(results) != len(data['frames']):
        raise ValueError('Damage geometry omitted retained camera decisions')
    checked(data['implementation'])
    for ref in data['sources'].values():
        checked(ref)
    temporary = output/'frames.csv.tmp'
    with temporary.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    temporary.replace(output/'frames.csv')
    result = {'schema': 'g2_damage_geometry_receipt_v1', 'inputs': reference(manifest), 'implementation': reference(__file__),
              'job_id': os.environ['SLURM_JOB_ID'], 'device_uuid': detected_uuid, 'batch_frames': batch, 'frames': len(results),
              'torch_version': torch.__version__, 'cuda_runtime': torch.version.cuda,
              'status_counts': {status: sum(row['status'] == status for row in results) for status in sorted({row['status'] for row in results})},
              'measurements': reference(output/'frames.csv'), 'elapsed_s': time.monotonic()-start, 'peak_cuda_bytes': torch.cuda.max_memory_reserved(),
              'evaluator_only': True, 'projection_scope': data['projection']['scope'], 'original_live_rgb_calibrated': False,
              'per_acquisition_mount_verified': False, 'mount_assumption': data['mount_assumption'],
              'surface_visibility_measured': False, 'observable_time_measured': False, 'scientific_acceptance': False,
              'qualification': 'Conservative removed-face clipping under a verified static-replay projection and conditional fixed startup mount; no occlusion, contrast, damage detection, live mount stability or original live-image calibration claim'}
    write(output/'receipt.json', result)
    print(f'Damage geometry complete frames={len(results)} statuses={result["status_counts"]} output={output}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('prepare')
    command.add_argument('--review', required=True, type=Path)
    command.add_argument('--projection-root', required=True, type=Path)
    command.add_argument('--output', required=True, type=Path)
    command = commands.add_parser('run')
    command.add_argument('--manifest', required=True, type=Path)
    command.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.review, args.output, projection_root=args.projection_root)
    else:
        import torch
        run(torch, args.manifest, args.output)
