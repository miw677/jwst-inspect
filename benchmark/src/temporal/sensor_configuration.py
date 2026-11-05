"""Prepare source-bound sensor declarations without inventing measurement budgets."""
import argparse
import ast
import copy
from decimal import Decimal
import json
import math
from pathlib import Path

from dataset import ROOT, digest, load_json
from dynamics_reference import checked
from handoff import install, keys
from receiving import ReceivingMap

DEFAULT_SOURCES = ROOT / 'configs/g2_native_sources.json'


class NativeSources:
    """Read pinned publication documents without executing the producer package."""

    def __init__(self, config=DEFAULT_SOURCES):
        self.config = load_json(config)
        if self.config['schema'] != 'g2_native_configuration_sources_v1':
            raise ValueError('Unknown native configuration source schema')
        self.root = Path(self.config['publication']).resolve()
        if '/versions/' not in str(self.root):
            raise ValueError('Native configuration needs a pinned publication version')
        manifest = load_json(checked(self.config['manifest']))
        self.paths = {}
        for name, ref in self.config['files'].items():
            path = checked(ref).resolve()
            member = manifest['files'][path.relative_to(self.root).as_posix()]
            if member['sha256'] != ref['sha256'] or member['bytes'] != path.stat().st_size:
                raise ValueError(f'Native source differs from publication manifest: {name}')
            self.paths[name] = path
        self.identity = {'configuration_sha256': digest(config), 'manifest': self.config['manifest'],
                         'files': copy.deepcopy(self.config['files'])}

    def document(self, name):
        return load_json(self.paths[name])

    def literal(self, name, field):
        matches = [node.value for node in ast.walk(ast.parse(self.paths[name].read_text()))
                   if isinstance(node, ast.Constant) and isinstance(node.value, str) and field in node.value]
        if len(set(matches)) != 1:
            raise ValueError(f'Native declaration is absent or ambiguous: {field}')
        return matches[0]

    def knob_default(self, name, knob):
        matches = [ast.literal_eval(node.args[1]) for node in ast.walk(ast.parse(self.paths[name].read_text()))
                   if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'knob'
                   and len(node.args) > 1 and isinstance(node.args[0], ast.Constant) and node.args[0].value == knob]
        if not matches or any(type(value) is not type(matches[0]) or value != matches[0] for value in matches):
            raise ValueError(f'Native knob is absent or ambiguous: {knob}')
        return matches[0]


def declared(value, source, evidence, units, reason):
    return {'value': value, 'source': source, 'evidence': evidence, 'units': units, 'reason': reason}


def unresolved(units, reason):
    return declared(None, 'unresolved', None, units, reason)


def read_settings(path=None):
    """Accept a resolved value only when its exact source field verifies."""
    if path is None:
        return {}
    document = load_json(path)
    keys(document, ('schema', 'settings'), 'resolved configuration')
    if document['schema'] != 'g2_resolved_settings_v1':
        raise ValueError('Unknown resolved settings schema')
    for name, row in document['settings'].items():
        keys(row, ('value', 'source', 'evidence', 'pointer', 'units', 'reason'), f'setting {name}')
        if row['source'] not in ('measured', 'protocol', 'derived') or not row['reason'].strip():
            raise ValueError(f'Setting needs a source and rationale: {name}')
        value = load_json(checked(row['evidence']))
        if not isinstance(row['pointer'], str) or not row['pointer'].startswith('/'):
            raise ValueError(f'Setting requires a JSON pointer: {name}')
        for key in row['pointer'].split('/')[1:]:
            key = key.replace('~1', '/').replace('~0', '~')
            value = value[int(key)] if isinstance(value, list) else value[key]
        if type(value) is not type(row['value']) or value != row['value'] or value is None:
            raise ValueError(f'Setting differs from its evidence field: {name}')
        json.dumps(row, allow_nan=False)
    return document['settings']


def resolve_settings(defaults, overrides):
    unknown = set(overrides) - set(defaults)
    if unknown:
        raise ValueError(f'Unknown setting names: {sorted(unknown)}')
    result = copy.deepcopy(defaults)
    for name, row in overrides.items():
        if row['units'] != result[name]['units']:
            raise ValueError(f'Setting units changed: {name}')
        result[name] = copy.deepcopy(row)
    return result


def seconds_ns(value):
    ns = Decimal(str(value)) * Decimal(10 ** 9)
    if not ns.is_finite() or ns <= 0 or ns != int(ns):
        raise ValueError('Source period must be exactly representable as positive integer nanoseconds')
    return int(ns)


def optical_axes(native_convention, observation_axes):
    if 'camera forward -Z and up +Y' not in native_convention:
        raise ValueError('Unrecognized native camera axes; explicit mapping required')
    if observation_axes != {'right': '+X', 'down': '+Y', 'forward': '+Z'}:
        raise ValueError('Unrecognized receiving optical axes')
    return {'x_optical': '+x_native', 'y_optical': '-y_native', 'z_optical': '-z_native'}


def sensor_plan(sources=DEFAULT_SOURCES, settings=None):
    native, receiving = NativeSources(sources), ReceivingMap()
    camera, body = receiving.sensor['spec']['camera'], receiving.sensor['spec']['frame']
    source = {'path': receiving.sensor['source'], 'sha256': receiving.sensor['source_sha256']}
    convention = native.literal('capture', 'pixel centers at column+0.5')
    defaults = {name: unresolved(unit, reason) for name, unit, reason in (
        ('camera.sample_period_ns', 'ns', 'Hardware maximum rate is not the scheduled capture cadence'),
        ('camera.max_age_ns', 'ns', 'Freeze the causal policy age budget before the evaluated pair'),
        ('camera.alignment_budget_ns', 'ns', 'Needs a declared budget and measured alignment residuals'),
        ('camera.latency_ns', 'ns', 'Held-state capture does not measure detector or transport latency'),
        ('camera.dropout_probability', 'probability', 'No validated packet loss model is supplied'),
        ('camera.bias', 'pixel_value', 'No calibrated detector bias is supplied'),
        ('camera.drift_per_s', 'pixel_value/s', 'No calibrated detector drift is supplied'))}
    resolved = resolve_settings(defaults, read_settings(settings))
    for name, row in resolved.items():
        value = row['value']
        if value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'Sensor setting must be finite numeric: {name}')
        if row['units'] == 'ns' and (type(value) is not int or value < 0):
            raise ValueError(f'Timing setting must be nonnegative integer nanoseconds: {name}')
        if name == 'camera.sample_period_ns' and (value <= 0 or Decimal(value) * Decimal(str(camera['maximum_rate_hz'])) < Decimal(10 ** 9)):
            raise ValueError('Capture cadence exceeds the declared hardware maximum rate')
        if row['units'] == 'probability' and not 0 <= value <= 1:
            raise ValueError('Dropout probability is outside the unit interval')
    parameters = native.document('encounter')['parameters']
    frames = {'native_camera_to_optical': optical_axes(convention, receiving.sensor['optical_frame_axes']),
              'native_pixel_convention': convention, 'body': body,
              'camera_mounts': camera['mounts'], 'pose_semantics': receiving.register['protocol']['pose_transform'],
              'position_semantics': receiving.register['protocol']['position_semantics'],
              'rotation_rule': 'R_OC = diag(+1,-1,-1); R_OJ = R_OC transpose(R_IC) R_IJ',
              'position_rule': 'p_J = transpose(R_IJ) (camera_eye_I - target_origin_I)',
              'translation_units': 'metre', 'native_quaternion': 'No native quaternion assumed; camera metadata supplies a rotation matrix',
              'output_quaternion': receiving.register['protocol']['orientation_order'],
              'target_transform': unresolved('metre and rotation matrix', 'Pin target origin and attitude at the acquisition epoch; do not substitute COM for model origin'),
              'numerical_transform_validated': False, 'model_pose_available': False}
    return {'schema': 'g2_sensor_configuration_v1', 'sources': native.identity, 'receiving': receiving.identity,
            'camera': {'source': source, 'bindings': receiving.sensor['camera_bindings'],
                       'reference': camera, 'classification': 'rendered_observation_candidate',
                       'maximum_rate_hz': declared(camera['maximum_rate_hz'], 'published_reference', source, 'Hz', 'Hardware reference ceiling only'),
                       'settings': resolved},
            'frames': frames, 'clock': {'domain': 'simulation', 'native_scale': 'TDB',
                'representation': 'binary64 seconds encoded as relative integer nanoseconds; precision is not increased',
                'exposure_model': native.literal('recorder', 'instantaneous held state; photometric exposure'),
                'integration_step_ns': seconds_ns(parameters['integration_step_s']),
                'control_period_ns': seconds_ns(parameters['control_period_s']),
                'source': native.config['files']['encounter']},
            'channels': {scope: {'availability': 'unavailable', 'model_input': False, 'source': source,
                              'reason': reason} for scope, reason in (
                ('inspector', 'Native state is truth; no calibrated measured estimator channel is connected'),
                ('environment', 'No measured environment channel is connected'),
                ('target', 'Disabled; published target state is privileged truth'))},
            'target_enabled': False, 'telemetry_registry': {'version': 'g2_18_channel_registry_v1', 'channels': {}},
            'unresolved': [name for name, row in resolved.items() if row['value'] is None] + ['frames.target_transform', 'sensor_residual_validation'],
            'sensor_calibrated': False, 'operational_ready': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, default=DEFAULT_SOURCES)
    parser.add_argument('--settings', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(f'Preparing sensor configuration sources={args.sources} output={args.output} native_execution={False}', flush=True)
    plan = sensor_plan(args.sources, args.settings)
    install(args.output, plan)
    print(f'Sensor configuration written unresolved={plan["unresolved"]} output={args.output}', flush=True)


if __name__ == '__main__':
    main()
