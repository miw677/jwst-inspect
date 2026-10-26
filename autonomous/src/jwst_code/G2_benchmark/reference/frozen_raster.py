"""Draft frozen-USD handoff to the published Raster arm; no live-flight certification."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

SCHEMA = 'factory-frozen-raster-v1'
BUFFERS = ('HdrColor', 'distance_to_camera', 'normals', 'instance_id', 'semantic_id')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def install(path, value):
    """Publish a JSON record atomically without overwriting another capture."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def camera_tolerance():
    tolerance = float(os.environ.get('FACTORY_RASTER_CAMERA_TOLERANCE', '0.000001'))
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Camera tolerance must be finite and positive')
    return tolerance


def aspect_tolerance_px():
    tolerance = float(os.environ.get('FACTORY_RASTER_ASPECT_TOLERANCE_PX', '0.5'))
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Aspect tolerance must be finite and positive')
    return tolerance


def camera_view(matrix, calibration, resolution, meters_per_unit):
    """Convert actual USD camera axes and optics without substituting a target look-at."""
    tolerance = camera_tolerance()
    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError('Invalid stage metres per unit')
    if len(resolution) != 2 or any(type(v) is not int or v <= 0 for v in resolution):
        raise ValueError('Resolution requires two positive integers')
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
        raise ValueError('Camera transform must be four by four')
    m = [[float(v) for v in row] for row in matrix]
    if not all(math.isfinite(v) for row in m for v in row):
        raise ValueError('Camera matrix contains non-finite values')
    if any(abs(m[i][3]) > tolerance for i in range(3)) or abs(m[3][3]-1) > tolerance:
        raise ValueError('Expected an affine USD row-vector camera matrix')
    axes = [row[:3] for row in m[:3]]
    dot = lambda a, b: sum(x*y for x, y in zip(a, b))
    if any(abs(dot(axes[i], axes[j])-(i == j)) > tolerance for i in range(3) for j in range(3)):
        raise ValueError('Camera rotation is not orthonormal')
    a, b, c = axes
    cross = [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
    if abs(dot(cross, c)-1) > tolerance:
        raise ValueError('Camera rotation is reflected')
    if calibration['projection'] != 'perspective':
        raise ValueError('Published Raster arm requires perspective projection')
    for key in ('horizontal_aperture_offset', 'vertical_aperture_offset'):
        if key not in calibration or float(calibration[key]) != 0:
            raise ValueError('Require recorded zero aperture offsets; off-axis projection is unsupported')
    values = [float(calibration[k]) for k in ('focal_length', 'horizontal_aperture', 'vertical_aperture')]
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError('Invalid camera optics')
    # the published arm takes its vertical focal length from the vertical aperture, so it must describe the frame's own aspect
    implied_rows = resolution[0]*values[2]/values[1]
    if abs(implied_rows-resolution[1]) > aspect_tolerance_px():
        raise ValueError(f'Vertical aperture implies {implied_rows:.2f} rows for a {resolution[0]}-pixel-wide frame, not {resolution[1]}; '
                         'set it to horizontal aperture x height / width, or the Raster frame is scaled vertically against RT/PT')
    clipping = [float(v) for v in calibration['clipping_range']]
    if len(clipping) != 2 or not all(math.isfinite(v) for v in clipping) or not 0 < clipping[0] < clipping[1]:
        raise ValueError('Invalid clipping range')
    scale = meters_per_unit*100
    position = m[3][:3]
    view = dict(position=position, look_at=[position[i]-c[i] for i in range(3)], up=b,
                focal_length_mm=values[0]*scale, horizontal_aperture_mm=values[1]*scale,
                vertical_aperture_mm=values[2]*scale)
    return view, clipping


def sampled_layer(stage, time_code):
    """Bake time samples because the published Raster extractor reads default USD values."""
    from pxr import Usd
    layer = stage.Flatten(addSourceFileComment=False)
    sampled = Usd.Stage.Open(layer)
    for prim in Usd.PrimRange(sampled.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        for attr in prim.GetAttributes():
            samples = attr.GetTimeSamples()
            if samples:
                value = attr.Get(Usd.TimeCode(time_code))
                for sample in samples:
                    attr.ClearAtTime(sample)
                if value is not None:
                    attr.Set(value)
    return layer


RENDERER_SWITCH_PROPERTIES = (
    'omni:rtx:rendermode', 'omni:rtx:pt:samplesPerPixel',
    'omni:rtx:pt:samplesPerIteration', 'omni:rtx:pt:limits:maxBounces',
    'omni:rtx:pt:denoising:enabled',
)


def frozen_state_layer(stage, time_code):
    """Compare scene state while allowing the documented RT/PT renderer switch only."""
    from pxr import Usd, UsdRender
    layer=sampled_layer(stage,time_code)
    sampled=Usd.Stage.Open(layer)
    for prim in sampled.Traverse():
        if prim.IsA(UsdRender.Product):
            for name in RENDERER_SWITCH_PROPERTIES:prim.RemoveProperty(name)
    # Kit may canonicalize transform +0 to -0; normalize only exact zero, never small motion.
    from pxr import Sdf
    for prim in sampled.Traverse():
        for attr in prim.GetAttributes():
            if attr.GetName().startswith('xformOp:') and attr.GetTypeName() in (Sdf.ValueTypeNames.Float3,Sdf.ValueTypeNames.Double3):
                value=attr.Get()
                if value is not None:attr.Set(type(value)(*[0.0 if x==0 else x for x in value]))
            elif attr.GetName().startswith('xformOp:') and attr.GetTypeName()==Sdf.ValueTypeNames.Matrix4d:
                value=attr.Get()
                if value is not None:attr.Set(type(value)(*[0.0 if x==0 else x for row in value for x in row]))
    return layer


def preview_snapshot(stage, time_code):
    """Adapt Group 1 materialvariant semantics on an isolated session before flattening."""
    from pxr import Sdf, Usd, UsdShade
    session = Sdf.Layer.CreateAnonymous('factory_raster_session.usda')
    session.TransferContent(stage.GetSessionLayer())
    clone = Usd.Stage.Open(stage.GetRootLayer(), session)
    clone.SetEditTarget(session)
    selected = []
    for prim in clone.Traverse():
        variants = prim.GetVariantSets()
        if variants.HasVariantSet('materialModel'):
            if not prim.IsA(UsdShade.Material):
                raise ValueError('Material adaptation must not select a geometry variant')
            variant = variants.GetVariantSet('materialModel')
            if 'preview' not in variant.GetVariantNames():
                continue  # Keep authored binding; raster_gaps records the backend fallback warning.
            variant.SetVariantSelection('preview')
            selected.append(str(prim.GetPath()))
    return sampled_layer(clone, time_code), dict(
        source='Group 1 dtlib.materialvariant.author_wrapper semantics, adapted for frozen session opinions',
        selection='preview', normal_inputs='keep', lane='nvdiffrast_preview_normals',
        selected_materials=selected, live_stage_modified=False,
    )


def raster_gaps(stage):
    """Record backend lighting and shading approximations without image-quality gating."""
    from pxr import Usd, UsdGeom, UsdLux, UsdShade
    gaps = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        imageable = UsdGeom.Imageable(prim)
        if imageable and imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if imageable and imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        if prim.HasAPI(UsdLux.LightAPI):
            if not prim.IsA(UsdLux.DistantLight):
                gaps.append({'prim': str(prim.GetPath()), 'reason': 'non_distant_light'})
            else:
                light = UsdLux.DistantLight(prim)
                if float(light.GetAngleAttr().Get() or 0) != 0:
                    gaps.append({'prim': str(prim.GetPath()), 'reason': 'finite_sun_angle'})
                for name in ('diffuse', 'specular'):
                    value = prim.GetAttribute('inputs:'+name).Get()
                    if value is not None and float(value) != 1:
                        gaps.append({'prim': str(prim.GetPath()), 'reason': 'per_light_'+name})
        if prim.IsA(UsdGeom.Mesh):
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            shader = material.ComputeSurfaceSource()[0] if material else None
            if not shader or shader.GetIdAttr().Get() != 'UsdPreviewSurface':
                gaps.append({'prim': str(prim.GetPath()), 'reason': 'non_preview_surface'})
    return gaps


class FrozenRasterPacket:
    """Record a candidate inside the owner's freeze; seal it only after native freeze validation."""

    def __init__(self, *, stage, directory, frame_id, camera_path, resolution, time_code, freeze_state, capture_identity, require_held=False):
        from pxr import Usd, UsdGeom
        if type(frame_id) is not int or frame_id < 0:
            raise ValueError('Invalid frame identity')
        if not math.isfinite(float(time_code)) or not freeze_state:
            raise ValueError('Require native time code and nonempty owner physics state')
        if not isinstance(capture_identity.get('run_id'), str) or not capture_identity['run_id']:
            raise ValueError('Capture run identity is required')
        for key in ('episode_id', 'seed', 'control_step'):
            if type(capture_identity.get(key)) is not int or capture_identity[key] < 0:
                raise ValueError(f'Invalid capture identity: {key}')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.frame_id, self.time_code = frame_id, float(time_code)
        self.state_hash = hashlib.sha256(canonical(freeze_state)).hexdigest()
        self.finished = False
        self.held_requested = False
        self.require_held = require_held
        self.freeze_started_ns = time.monotonic_ns()
        layer = sampled_layer(stage, self.time_code)
        self.stage_text_hash = hashlib.sha256(frozen_state_layer(stage,self.time_code).ExportToString().encode()).hexdigest()
        snapshot_path = self.directory/'scene.usdc'
        layer.Export(str(self.directory/'captured_scene.usdc'))
        prepared, preparation = preview_snapshot(stage, self.time_code)
        prepared.Export(str(snapshot_path))
        if hashlib.sha256(frozen_state_layer(stage, self.time_code).ExportToString().encode()).hexdigest() != self.stage_text_hash:
            raise ValueError('Raster material preparation changed the live captured stage')
        snapshot = Usd.Stage.Open(str(snapshot_path))
        camera = UsdGeom.Camera(snapshot.GetPrimAtPath(camera_path))
        if not camera:
            raise ValueError('Captured camera is absent from composed USD snapshot')
        calibration = dict(projection=str(camera.GetProjectionAttr().Get()),
                           focal_length=camera.GetFocalLengthAttr().Get(),
                           horizontal_aperture=camera.GetHorizontalApertureAttr().Get(),
                           vertical_aperture=camera.GetVerticalApertureAttr().Get(),
                           horizontal_aperture_offset=camera.GetHorizontalApertureOffsetAttr().Get(),
                           vertical_aperture_offset=camera.GetVerticalApertureOffsetAttr().Get(),
                           clipping_range=list(camera.GetClippingRangeAttr().Get()))
        transform = UsdGeom.XformCache().GetLocalToWorldTransform(camera.GetPrim())
        matrix = [list(row) for row in transform]
        view, clipping = camera_view(matrix, calibration, resolution, UsdGeom.GetStageMetersPerUnit(snapshot))
        view.update(name=f'frame_{frame_id:04d}', write=list(BUFFERS))
        install(self.directory/'views.json', [view])
        self.request = dict(schema=SCHEMA, frame_id=frame_id, capture_identity=capture_identity, resolution=list(resolution),
                            camera_path=camera_path, camera_world_transform=matrix, calibration=calibration,
                            clipping=clipping, time_code=self.time_code, physics_state_sha256=self.state_hash,
                            captured_stage_sha256=digest(self.directory/'captured_scene.usdc'), material_preparation=preparation,
                            required_capture_mode='held' if require_held else 'deferred', renderer_switch_properties=list(RENDERER_SWITCH_PROPERTIES), image_quality_gating=False, stage_sha256=digest(snapshot_path), views_sha256=digest(self.directory/'views.json'),
                            usd_export_scope='composed authored USD at supplied time; Fabric/PhysX state is not independently exported',
                            raster_gaps=raster_gaps(snapshot), paired_renderer_qualified=False,
                            rgb_encoding_qualified=False, semantic_mapping_qualified=False,
                            baseline_raster_limits=['No bounce light, scene reflections or ambient illumination',
                                                    'Raster raw semantic IDs are backend-local; not Group 3 family IDs'])
        install(self.directory/'request.json', self.request)
        print(f'Raster packet recorded frame={frame_id} path={self.directory} gaps={len(self.request["raster_gaps"])}', flush=True)

    def request_held_render(self, *, realtime_rgb, pathtraced_rgb):
        """Ask the scheduled worker to render before this owner's freeze may finish."""
        if self.finished or self.held_requested:
            raise ValueError('Held Raster must be requested once inside the open freeze')
        pair={name:dict(path=str(Path(path).resolve()),sha256=digest(path)) for name,path in
              [('realtime',realtime_rgb),('pathtraced',pathtraced_rgb)]}
        install(self.directory/'held_capture.json',dict(schema=SCHEMA,frame_id=self.frame_id,
                capture_identity=self.request['capture_identity'],request_sha256=digest(self.directory/'request.json'),
                pair=pair,owner_freeze_check='in_progress',capture_mode='held',
                freeze_started_ns=self.freeze_started_ns,requested_ns=time.monotonic_ns()))
        self.held_requested=True
        print(f'Raster requested inside held freeze frame={self.frame_id}',flush=True)

    def finish(self, *, stage, freeze_state):
        if self.finished:
            raise ValueError('Raster packet was already finished')
        if self.require_held and not self.held_requested:
            raise ValueError('Raster must complete before this freeze may finish')
        if hashlib.sha256(canonical(freeze_state)).hexdigest() != self.state_hash:
            raise ValueError('Owner physics state changed during paired capture')
        layer = frozen_state_layer(stage, self.time_code)
        if hashlib.sha256(layer.ExportToString().encode()).hexdigest() != self.stage_text_hash:
            raise ValueError('Composed USD changed during paired capture; do not replay this packet')
        if self.held_requested:
            result=json.loads((self.directory/'raster/result.json').read_text())
            if result.get('capture_mode')!='held' or result['pair_sha256']!=digest(self.directory/'held_capture.json'):
                raise ValueError('Held Raster result does not bind this capture window')
        self.freeze_checked_ns=time.monotonic_ns()
        self.finished = True

    def seal(self, *, frame_record, realtime_rgb, pathtraced_rgb):
        if not self.finished or frame_record.get('freeze_check') != 'passed':
            raise ValueError('Native freeze guard must pass before Raster packet publication')
        if frame_record.get('frame_id') != self.frame_id:
            raise ValueError('Pair and Raster frame identities disagree')
        if any(frame_record.get(key) != value for key, value in self.request['capture_identity'].items()):
            raise ValueError('Capture run, episode, seed or step disagrees with Raster packet')
        if frame_record.get('resolution') != self.request['resolution']:
            raise ValueError('Capture and Raster dimensions disagree')
        matrix = frame_record.get('camera_world_transform_gt')
        tolerance = camera_tolerance()
        if not isinstance(matrix, list) or len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise ValueError('Capture lacks a valid actual camera transform')
        if any(not math.isfinite(float(matrix[i][j])) or abs(float(matrix[i][j])-self.request['camera_world_transform'][i][j]) > tolerance for i in range(4) for j in range(4)):
            raise ValueError('Capture and Raster camera poses disagree')
        pair = {name: {'path': str(Path(path).resolve()), 'sha256': digest(path)} for name, path in
                [('realtime', realtime_rgb), ('pathtraced', pathtraced_rgb)]}
        if self.held_requested:
            pending=json.loads((self.directory/'held_capture.json').read_text())
            if pair!=pending['pair']:raise ValueError('Held capture RTX files changed')
            if pending['request_sha256']!=digest(self.directory/'request.json'):
                raise ValueError('Held request changed before publication')
            result=json.loads((self.directory/'raster/result.json').read_text())
            if result.get('capture_mode')!='held' or result['pair_sha256']!=digest(self.directory/'held_capture.json'):
                raise ValueError('Held Raster result does not bind this capture window')
            if not self.freeze_started_ns <= pending['requested_ns'] <= result['render_started_ns'] <= result['render_finished_ns'] <= self.freeze_checked_ns:
                raise ValueError('Raster did not finish inside the held capture window')
        install(self.directory/'paired_capture.json', dict(schema=SCHEMA, frame_id=self.frame_id, capture_identity=self.request['capture_identity'],
                request_sha256=digest(self.directory/'request.json'), pair=pair,
                owner_freeze_check='passed', paired_renderer_qualified=False))
        if self.held_requested:
            install(self.directory/'triplet_complete.json',dict(schema=SCHEMA,capture_mode='held',
                    frame_id=self.frame_id,request_sha256=digest(self.directory/'request.json'),
                    paired_capture_sha256=digest(self.directory/'paired_capture.json'),
                    raster_result_sha256=digest(self.directory/'raster/result.json'),
                    owner_freeze_check='passed',physics_state_sha256=self.state_hash,
                    freeze_started_ns=self.freeze_started_ns,raster_requested_ns=pending['requested_ns'],
                    raster_started_ns=result['render_started_ns'],raster_finished_ns=result['render_finished_ns'],
                    freeze_checked_ns=self.freeze_checked_ns,sealed_ns=time.monotonic_ns(),
                    paired_renderer_qualified=False))
        print(f'Raster packet sealed frame={self.frame_id} path={self.directory}', flush=True)
        return self.directory/'paired_capture.json'


def render_packet(packet, *, arm, python, in_freeze=False):
    """Render a held candidate or an explicit deferred packet with the pinned published backend."""
    root, arm = Path(packet).resolve(), Path(arm).resolve()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Raster rendering requires a scheduled GPU allocation')
    request = json.loads((root/'request.json').read_text())
    pair_path=root/('held_capture.json' if in_freeze else 'paired_capture.json')
    pair = json.loads(pair_path.read_text())
    if request['schema'] != SCHEMA or pair['schema'] != SCHEMA or pair['frame_id'] != request['frame_id']:
        raise ValueError('Invalid Raster packet identity')
    if pair.get('capture_identity') != request.get('capture_identity'):
        raise ValueError('Packet and RTX run identities disagree')
    if pair['request_sha256'] != digest(root/'request.json') or pair['owner_freeze_check'] != ('in_progress' if in_freeze else 'passed'):
        raise ValueError('Packet was not sealed against a passed native freeze')
    for path, key in [('scene.usdc', 'stage_sha256'), ('captured_scene.usdc', 'captured_stage_sha256'), ('views.json', 'views_sha256')]:
        if digest(root/path) != request[key]:
            raise ValueError(f'Frozen input changed: {path}')
    for row in pair['pair'].values():
        if digest(row['path']) != row['sha256']:
            raise ValueError('Retained RTX pair changed')
    if request['raster_gaps']:
        print(f'Raster model warnings={len(request["raster_gaps"])}; image_quality_gating=False', flush=True)
    started_ns=time.monotonic_ns()
    publication = json.loads((arm/'PUBLICATION.json').read_text())
    if publication.get('candidate') or publication['group'] != 'digital_twin' or publication['deliverable'] != 'rasterized_arm':
        raise ValueError('Require a published Raster arm version')
    manifest_path = arm/'PUBLICATION_MANIFEST.csv'
    if digest(manifest_path) != publication['manifest_sha256']:
        raise ValueError('Raster publication manifest changed')
    with manifest_path.open() as stream:
        rows = {r['path']: r for r in csv.DictReader(stream)}
    program = arm/'programs/nvdiffrast_capture.py'
    if digest(program) != rows['programs/nvdiffrast_capture.py']['sha256']:
        raise ValueError('Published Raster program changed')
    output = root/'raster'
    output.mkdir(exist_ok=False)
    count = int(os.environ.get('FACTORY_RASTER_TIMED_RENDERS', '1'))
    if count < 0:
        raise ValueError('Negative timed render count')
    command = [str(python), str(program), '--stage', str(root/'scene.usdc'), '--views', str(root/'views.json'),
               '--out-dir', str(output), '--report', str(output/'capture.json'),
               '--width', str(request['resolution'][0]), '--height', str(request['resolution'][1]),
               '--clipping', ','.join(map(str, request['clipping'])), '--timed-renders', str(count)]
    install(output/'invocation.json', dict(argv=command, publication=publication,
                                         program_sha256=digest(program), pair_sha256=digest(pair_path)))
    print(f'Raster render starting frame={request["frame_id"]} output={output}', flush=True)
    subprocess.run(command, check=True)
    report = json.loads((output/'capture.json').read_text())
    if report['schema'] != 'nvdiffrast_capture_v1' or len(report['captures']) != 1:
        raise ValueError('Unexpected Raster capture report')
    if set(report['captures'][0]['buffers']) != set(BUFFERS):
        raise ValueError('Missing required Raster buffers')
    if [report['width'], report['height']] != request['resolution']:
        raise ValueError('Raster resolution disagrees with capture')
    expected_name = json.loads((root/'views.json').read_text())[0]['name']
    if report['captures'][0]['view'] != expected_name:
        raise ValueError('Raster frame identity disagrees with capture')
    outputs = {}
    for name, row in report['captures'][0]['buffers'].items():
        path = (output/row['path']).resolve()
        if not path.is_relative_to(output) or not path.is_file():
            raise ValueError('Raster buffer path escapes its output directory or is missing')
        outputs[name] = digest(path)
    if digest(root/'scene.usdc') != request['stage_sha256']:
        raise ValueError('Frozen scene changed during Raster rendering')
    for row in pair['pair'].values():
        if digest(row['path']) != row['sha256']:
            raise ValueError('Retained RTX pair changed during Raster rendering')
    install(output/'result.json', dict(schema=SCHEMA, status='provisional_held' if in_freeze else 'rendered_draft', capture_mode='held' if in_freeze else 'deferred', pair_sha256=digest(pair_path), render_started_ns=started_ns, render_finished_ns=time.monotonic_ns(), image_quality_gating=False, renderer_warnings=request['raster_gaps'], semantic_classes=report['scene']['classes'], semantic_mapping_scope='backend-local label-to-id; 0 is background; no Group 3 family-ID equivalence', semantic_mapping_qualified=False, output_sha256=outputs,
                                      paired_renderer_qualified=False, report_sha256=digest(output/'capture.json')))
    print(f'Raster render completed frame={request["frame_id"]} buffers={len(outputs)} qualified=False', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--arm', type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True)
    parser.add_argument('--in-freeze', action='store_true', help='Render a provisional held request; the native owner must finalize it before advancing')
    args = parser.parse_args()
    render_packet(args.packet, arm=args.arm, python=args.python, in_freeze=args.in_freeze)
