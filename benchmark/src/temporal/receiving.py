"""Bind native camera metadata to verified Benchmark receiving definitions."""
import copy
from pathlib import Path

import yaml

from dataset import ROOT, digest, load_json


class ReceivingMap:
    """Resolve camera identity and declared calibration without promoting truth to estimates."""

    def __init__(self, sensor=None, register=None):
        sensor = Path(sensor or ROOT / 'interface/inspector_sensor_reference_v2.json')
        register = Path(register or ROOT / 'interface/measurement_register_v1.yaml')
        self.sensor = load_json(sensor)
        self.register = yaml.safe_load(register.read_text())
        source = Path(self.sensor['source'])
        if digest(source) != self.sensor['source_sha256']:
            raise ValueError('Receiving sensor reference differs from its pinned Inspector source')
        published = yaml.safe_load(source.read_text())
        if any(published.get(key) != value for key, value in self.sensor['spec'].items()):
            raise ValueError('Receiving camera definitions differ from the pinned source')
        self.identity = {'version': 'g2_native_receiving_v1',
                         'sensor_sha256': digest(sensor), 'register_sha256': digest(register),
                         'inspector_sha256': self.sensor['source_sha256'],
                         'implementation_sha256': digest(__file__)}

    def capture(self, metadata, *, camera_path, session):
        camera = metadata['camera']
        if metadata['identity']['session'] != session or camera['path'] != camera_path:
            raise ValueError('Native capture camera or session differs from the receiving request')
        bindings = [row for row in self.sensor['camera_bindings'] if row['mount_name'] == camera['mount']['name']]
        if len(bindings) != 1:
            raise ValueError('Native camera mount has no unique receiving identity')
        binding = bindings[0]
        specification = self.sensor['spec']['camera']
        mounts = [row for row in specification['mounts'] if row['name'] == binding['mount_name']]
        if len(mounts) != 1 or camera['mount'] != mounts[0]:
            raise ValueError('Native mounted-camera declaration differs from the receiving calibration')
        if camera['resolution'] != specification['resolution_pixels']:
            raise ValueError('Native camera resolution differs from the receiving calibration')
        if any(camera['reference_instrument'].get(key) != value for key, value in specification.items()):
            raise ValueError('Native reference optics differ from the pinned receiving definitions')
        if metadata['snapshot']['et'] != metadata['truth']['inspector_packet']['et']:
            raise ValueError('Camera exposure and physical packet epochs differ')
        return {'schema': 'g2_native_camera_mapping_v1', 'identity': copy.deepcopy(self.identity),
                'camera_id': binding['camera_id'], 'camera_frame': binding['camera_frame'],
                'calibration_id': self.sensor['version'], 'native_camera_path': camera_path,
                'native_pixel_convention': camera['pixel_convention'],
                'observation_axes': copy.deepcopy(self.sensor['optical_frame_axes']),
                'pose_semantics': {key: self.register['protocol'][key] for key in
                                   ('pose_transform', 'position_semantics', 'target_frame_binding')},
                'declared_camera_mapping_verified': True, 'pose_estimate_available': False,
                'telemetry_measurements_available': False, 'sensor_calibrated': False,
                'qualification': 'Camera identity and declared reference optics only; native poses and physical packets remain restricted truth, not learned estimates or measured telemetry'}
