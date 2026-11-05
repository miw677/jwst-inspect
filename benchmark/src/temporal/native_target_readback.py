"""Bind each native camera acquisition to restricted target-frame readbacks."""
import hashlib
from pathlib import Path
import time

from camera_events import reference
from handoff import canonical, digest, install, load_json
from group3_capture import Group3CaptureHook
from native_target_binding import geometry, inputs
from static_scene_validation import StaticSceneValidation


class NativeTargetReadback:
    """Read the mounted target before and after acquisition without providing model features."""

    def __init__(self, stage, config_path, root):
        self.stage, self.root = stage, Path(root).resolve()
        self.config_path = Path(config_path).resolve()
        self.config = load_json(self.config_path)
        rows, self.calibration, _ = inputs(self.config)
        paths = {row['frame']['scene']['source_contract']['mounted_world_prim'] for row in rows}
        if len(paths) != 1:
            raise ValueError('Target readback requires one verified native mount')
        self.prim_path = paths.pop()
        self.identity = {'schema': 'g2_native_target_readback_v1', 'config_sha256': digest(self.config_path),
                         'implementation_sha256': digest(__file__), 'calibration_sha256': digest(self.config['calibration']),
                         'scene_validation_sha256': digest(Path(__file__).with_name('static_scene_validation.py')),
                         'target_frame': 'JWST_BODY', 'asset_frame': 'JWST_ASSET', 'world_frame': 'native_usd_stage',
                         'privilege': 'restricted_evaluation_truth_only', 'model_input_permitted': False}
        directory = self.root/'target-readback'
        directory.mkdir(parents=True, exist_ok=True)
        install(directory/'identity.json', self.identity)
        self.static_scene = StaticSceneValidation(stage)

    def read(self):
        """Read uncached native USD state at the capture boundary."""
        validation = self._check_static_scene()
        return {**self._read_mount(), 'static_scene_validation': validation}

    def _check_static_scene(self):
        """Reject animation using a complete initial scan and native change invalidation."""
        if self.stage != self.static_scene.bound_stage:
            raise ValueError('Target stage replaced; create a new target readback')
        return self.static_scene.check()

    def close(self):
        self.static_scene.close()

    def _read_mount(self):
        """Read the current uncached target transform and stage conventions."""
        from pxr import Usd, UsdGeom
        mount = UsdGeom.Xformable(self.stage.GetPrimAtPath(self.prim_path))
        if not mount or UsdGeom.GetStageMetersPerUnit(self.stage) != 1 or UsdGeom.GetStageUpAxis(self.stage) != 'Z':
            raise ValueError('Target readback requires the declared native metre/Z-up mount')
        matrix = mount.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return {'mount_path': self.prim_path, 'matrix_convention': 'Gf_row_vector',
                'world_from_asset': [list(row) for row in matrix], 'wall_monotonic_ns': time.monotonic_ns()}

    def record(self, captured, before, after, acquired, returned):
        """Store the actual frame conversion as a separately referenced restricted sidecar."""
        from group3_capture import capture_identity
        frame = captured['frame']
        identity = capture_identity(frame)
        if frame['scene']['source_usd'] != self.calibration['scene_package'] or frame['scene']['target_override_usd'] is not None:
            raise ValueError('Acquisition target differs from the calibrated publication')
        check_interval(before, after, acquired, returned, frame)
        row = {'frame': frame, 'binding': {'mount_world_matrix': before['world_from_asset']},
               'role': self.root.name, 'path': identity, 'sha256': hashlib.sha256(canonical(frame)+b'\n').hexdigest()}
        comparison, poses = geometry(self.stage, [row], self.calibration, self.config['limits'])
        if not comparison['passed']:
            raise ValueError('Acquisition target/body conversion failed native validation')
        key = hashlib.sha256(canonical(identity)).hexdigest()
        path = self.root/'target-readback'/f'{key}.json'
        install(path, {**self.identity, 'identity': identity, 'frame_sha256': row['sha256'],
                       'before': before, 'after': after, 'acquired': acquired, 'returned': returned,
                       'capture': captured['capture'], 'image_id': captured['image_id'],
                       'comparison': comparison, 'camera_pose': poses[0], 'per_acquisition_readback': True,
                       'physical_sensor_calibrated': False, 'pose_estimate_available': False})
        print(f'Target acquisition verified role={self.root.name} step={identity["control_step"]} residual_m={comparison["maxima"]["position_m"]} path={path}', flush=True)
        return reference(path, self.root)


def check_interval(before, after, acquired, returned, frame):
    """Refuse target changes, time changes and frame-path substitution during paired capture."""
    path = frame['scene']['source_contract']['mounted_world_prim']
    if any(row['mount_path'] != path or row['matrix_convention'] != 'Gf_row_vector' for row in (before, after)):
        raise ValueError('Target readback names a different native mount or matrix convention')
    if before['world_from_asset'] != after['world_from_asset']:
        raise ValueError('Target moved during paired acquisition')
    if acquired['clock'] != returned['clock'] or acquired['mission_ns'] != returned['mission_ns']:
        raise ValueError('Paired target readback requires one frozen native acquisition epoch')
    if before['wall_monotonic_ns'] > after['wall_monotonic_ns']:
        raise ValueError('Target readback wall clock regressed')


class NativeTargetCaptureHook(Group3CaptureHook):
    """Add restricted readbacks while preserving the audited clock and camera recorder."""

    def __init__(self, *args, target_readback, **kwargs):
        super().__init__(*args, **kwargs)
        self.target_readback = target_readback

    def capture(self, **kwargs):
        acquired = self._epoch()
        before = self.target_readback.read()
        captured = super().capture(**kwargs)
        after = self.target_readback.read()
        returned = self._epoch()
        self.target_readback.record(captured, before, after, acquired, returned)
        return captured
