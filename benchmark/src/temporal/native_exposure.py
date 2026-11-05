"""Bind prospective exposure families to native configuration and renderer readback."""
import argparse
import copy
from pathlib import Path
import shutil

from handoff import digest, install, load_json, verify_reference
from independent_controls import checked
from pilot_assets import current_assets
from run_roots import refusal
from sensor_configuration import read_settings
from sensor_operating_profile import absolute_reference, read_operating_profile
from split_registry import identity, resolve


def configuration(registry_path, family_id, descriptor_path):
    """Verify immutable membership and allow only the registered healthy exposure changes."""
    registry, descriptor = load_json(registry_path), load_json(descriptor_path)
    family = resolve(registry, family_id, purpose='development')
    if (descriptor['schema'] != 'g2_exposure_configuration_v1' or family_id != 'exposure:'+identity(descriptor)
            or family['generation_profile_sha256'] != digest(descriptor_path)
            or family['assignment_timing'] != 'pre_generation' or any(descriptor['factors'].values())):
        raise ValueError('Exposure descriptor differs from its prospective healthy family')
    profile = read_operating_profile(checked(descriptor['profile']))
    source = load_json(checked(profile['source_admission']))
    protocol = descriptor['protocol_template']
    if {k: v for k, v in protocol.items() if k != 'arms'} != {k: v for k, v in source['protocol'].items() if k != 'arms'}:
        raise ValueError('Exposure family changed unrelated native protocol fields')
    common = descriptor['common_experiment']
    if (common['runtime'] != source['runtime'] or common['scene_manifest_sha256'] != source['scene']['manifest_sha256']
            or family['asset_sha256'] != common['scene_manifest_sha256'] or common['view_selection'] != protocol['view_selection']
            or common['factors'] != descriptor['factors'] or common['project_seed'] != registry['policy']['seed']
            or common['seed_rule'] != 'registry_split_seed'):
        raise ValueError('Exposure configuration changed native sources or seed policy')
    if any(family['lineage'][k] != identity(common) for k in ('trajectory_family', 'environment_realization')):
        raise ValueError('Exposure configuration changed paired ancestry')
    settings = descriptor['settings_template']['settings']
    if settings != source['settings_evidence']:
        raise ValueError('Exposure family changed source mission settings')
    scene = Path(source['scene']['root'])
    manifest = scene/'PUBLICATION_MANIFEST.csv'
    exposure_path = scene/protocol['exposure_file']
    override = descriptor['exposure_override']
    if digest(manifest) != family['asset_sha256'] or digest(exposure_path) != override['source_sha256'] or override['source_sha256'] != common['exposure_source_sha256']:
        raise ValueError('Exposure publication changed')
    presets = load_json(exposure_path)['presets']
    mapping, varied = override['by_preset'], override['varied_preset']
    if (set(protocol['arms']) != set(source['protocol']['arms']) or len(set(protocol['arms'].values())) != len(protocol['arms'])
            or set(mapping) != set(protocol['arms'].values()) or not set(mapping) <= set(presets)
            or mapping != common['exposure_time_s_by_preset'] or varied not in mapping):
        raise ValueError('Exposure mapping differs from the registered paired arms')
    point = override['published_point']
    if point not in presets[varied]['ladder']['points'] or mapping[varied] != point['exposure_time_s']:
        raise ValueError('Exposure override is not its published measured point')
    changed = {name for name, value in mapping.items() if value != presets[name]['exposure_time_s']}
    if changed != {varied}:
        raise ValueError('Exposure family must change exactly its registered nuisance factor')
    return family, descriptor, source


def expected_settings(registry_path, family, descriptor):
    """Replace only the seed with its exact registry field and retain every other setting."""
    registry = load_json(registry_path)
    index = next(i for i, row in enumerate(registry['families']) if row['family_id'] == family['family_id'])
    settings = copy.deepcopy(descriptor['settings_template'])
    settings['settings']['seed'] = {'value': family['split_seed'], 'source': 'protocol',
        'evidence': absolute_reference(registry_path), 'pointer': f'/families/{index}/split_seed',
        'units': 'integer', 'reason': 'Prospective family seed from the unchanged split registry'}
    return settings


def prepare(registry_path, family_id, descriptor_path, protocol_source, native_root, output, assets, *, healthy_source=None):
    """Prepare an attempt binding without generating observations or replacing measurements."""
    registry_path, descriptor_path, protocol_source, native_root, output = map(lambda p: Path(p).resolve(),
        (registry_path, descriptor_path, protocol_source, native_root, output))
    if native_root.exists() or output.exists() or refusal(output) or refusal(native_root):
        raise ValueError('Exposure enrollment requires fresh allowed attempt and configuration paths')
    if any(output == p or output in p.parents or p.parent == output for p in (registry_path, descriptor_path, protocol_source)):
        raise ValueError('Exposure output overlaps its input evidence')
    family, descriptor, source = configuration(registry_path, family_id, descriptor_path)
    publication = current_assets(assets, ['jwst_inspect_scene'])['assets']['jwst_inspect_scene']
    if not publication['admitted'] or publication['manifest_sha256'] != family['asset_sha256']:
        raise ValueError('Exposure enrollment must use the current verified scene')
    if load_json(protocol_source) != source['protocol']:
        raise ValueError('Original protocol locator differs from the measured admission')
    protocol = copy.deepcopy(descriptor['protocol_template'])
    for key in ('settings',):
        if Path(protocol[key]).name != protocol[key]:
            raise ValueError('Attempt settings must use a local filename')
    view = verify_reference(protocol['view_selection_evidence'], protocol_source.parent)
    view_name = protocol['view_selection_evidence']['path']
    if Path(view_name).name != view_name:
        raise ValueError('Attempt view evidence must use a local filename')
    output.mkdir(parents=True)
    shutil.copyfile(view, output/view_name)
    install(output/protocol['settings'], expected_settings(registry_path, family, descriptor))
    install(output/'protocol.json', protocol)
    read_settings(output/protocol['settings'])
    enrollment = {'schema': 'g2_native_temporal_enrollment_v1', 'native_root': str(native_root),
        'family_id': family_id, 'registry': absolute_reference(registry_path),
        'identity': {'profile': descriptor['profile'], 'protocol': absolute_reference(output/'protocol.json'),
                     'scene': absolute_reference(Path(publication['root'])/'PUBLICATION_MANIFEST.csv'),
                     'runtime': source['runtime'], 'seed': family['split_seed']},
        'exposure': {'configuration': absolute_reference(descriptor_path),
                     'settings': absolute_reference(output/protocol['settings']),
                     'view_selection': absolute_reference(output/view_name)},
        'implementation_sha256': digest(__file__),
        'qualification': 'Prospective healthy exposure probe; full calibration requires healthy telemetry realization and complete trajectories'}
    if healthy_source is not None:
        from healthy_realization import prepare as prepare_healthy
        enrollment['healthy_telemetry'] = prepare_healthy(enrollment, healthy_source, output.parent/'healthy')
    install(output/'enrollment.json', enrollment)
    verify(enrollment)
    print(f'Exposure enrolled family={family_id} role={family["role"]} seed={family["split_seed"]} native={native_root} full_flight_ready={False}', flush=True)
    return enrollment


def verify(enrollment):
    """Recheck descriptor, registry and attempt files before native execution or reuse."""
    registry_path = checked(enrollment['registry'])
    descriptor_path = checked(enrollment['exposure']['configuration'])
    family, descriptor, source = configuration(registry_path, enrollment['family_id'], descriptor_path)
    binding = enrollment['identity']
    protocol_path = checked(binding['protocol'])
    protocol = load_json(protocol_path)
    settings_path = checked(enrollment['exposure']['settings'])
    if protocol != descriptor['protocol_template'] or settings_path != (protocol_path.parent/protocol['settings']).resolve():
        raise ValueError('Exposure attempt changed its registered protocol or settings path')
    if load_json(settings_path) != expected_settings(registry_path, family, descriptor):
        raise ValueError('Exposure attempt changed the registry seed or mission fidelity')
    read_settings(settings_path)
    if checked(enrollment['exposure']['view_selection']) != verify_reference(protocol['view_selection_evidence'], protocol_path.parent):
        raise ValueError('Exposure attempt changed its published view selection')
    if (binding['profile'] != descriptor['profile'] or binding['seed'] != family['split_seed']
            or binding['runtime'] != source['runtime'] or binding['scene']['sha256'] != family['asset_sha256']):
        raise ValueError('Exposure attempt changed its measured profile or registered seed')
    checked(binding['scene'])
    return family, descriptor


def apply_condition(stage, metadata, preset, values, enrollment_path, role):
    """Apply only the registered exposure through the native setter and retain readback."""
    from group3_pilot_scene import apply_condition as native_apply
    import carb.settings
    enrollment = load_json(enrollment_path)
    family, descriptor = verify(enrollment)
    if descriptor['protocol_template']['arms'][role] != preset:
        raise ValueError('Exposure role differs from its registered lighting preset')
    source_path = Path(enrollment['identity']['scene']['path']).parent/descriptor['protocol_template']['exposure_file']
    if values != load_json(source_path)['presets'][preset]:
        raise ValueError('Native exposure inputs differ from the published preset')
    configured = {**values, 'exposure_time_s': descriptor['exposure_override']['by_preset'][preset]}
    result = native_apply(stage, metadata, preset, configured)
    settings = carb.settings.get_settings()
    defaults = {path.replace('/rtx/', '/rtx-defaults/', 1): value for path, value in result['renderer_settings'].items()}
    held = {path: settings.get(path) for path in defaults}
    if held != defaults or result['renderer_settings']['/rtx/post/tonemap/exposureTime'] != configured['exposure_time_s']:
        raise ValueError('Native renderer exposure readback differs from the registered override')
    result['exposure_enrollment'] = absolute_reference(enrollment_path)
    result['registered_family'] = family['family_id']
    result['renderer_defaults'] = held
    return result


def adapt_exposure(name, source):
    """Connect the registered override to the pinned native condition setter."""
    from prepare_live_delivery import replace
    if name == 'run_group3_pilot.py':
        source = replace(source, '    from native_temporal_admission import admit',
            '    import native_exposure\n    args.exposure_adapter_sha256 = sha256(native_exposure.__file__)\n    from native_temporal_admission import admit')
        source = replace(source, '            condition = apply_condition(stage, native.scene_metadata, preset, exposure[preset])',
            "            from native_exposure import apply_condition as registered_condition\n            condition = registered_condition(stage, native.scene_metadata, preset, exposure[preset], os.environ['G2_TEMPORAL_ENROLLMENT'], role)")
    return source


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('registry', 'configuration', 'protocol-source', 'native-root', 'output', 'assets'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--family', required=True)
    args = parser.parse_args()
    prepare(args.registry, args.family, args.configuration, args.protocol_source, args.native_root, args.output, args.assets)
