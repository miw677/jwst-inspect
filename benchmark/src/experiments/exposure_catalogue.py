"""Enroll complete source-measured exposure sweeps without changing existing splits."""
import argparse
import itertools
import math
from pathlib import Path
from tqdm import tqdm

from calibration_families import digest, load_json, read_plan, current_assets, member, write, refusal
from split_registry import build_registry, identity, validate_registry


def scenarios(exposure):
    """Enumerate every non-nominal one-factor exposure point and reversed arm pair."""
    presets = exposure['presets']
    if exposure['schema'] != 'lighting_exposure_v1' or exposure['presets_failed'] or exposure['blocker'] != 'none':
        raise ValueError('Require the complete published exposure calibration')
    for name, preset in presets.items():
        points = preset['ladder']['points']
        values = [point['exposure_time_s'] for point in points]
        indices = [point['index'] for point in points]
        if not values or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError(f'Invalid measured exposure ladder: {name}')
        if len(set(values)) != len(values) or len(set(indices)) != len(indices) or preset['exposure_time_s'] not in values:
            raise ValueError(f'Duplicate or missing nominal exposure: {name}')
    for pair in itertools.combinations(sorted(presets), 2):
        for varied in pair:
            for point in presets[varied]['ladder']['points']:
                if point['exposure_time_s'] == presets[varied]['exposure_time_s']:
                    continue
                exposures = {name: presets[name]['exposure_time_s'] for name in pair}
                exposures[varied] = point['exposure_time_s']
                for order in itertools.permutations(pair):
                    yield order, exposures, varied, point


def prepare(plan_path, previous_path, output, assets):
    """Freeze the complete prospective catalogue before applying the unchanged policy."""
    plan_path, previous_path, output = (Path(p).resolve() for p in (plan_path, previous_path, output))
    if refusal(output) or output.exists() or any(output.is_relative_to(p.parent) or p.is_relative_to(output) for p in (plan_path, previous_path)):
        raise ValueError('Exposure preparation requires a fresh separate output')
    plan, previous = read_plan(plan_path), load_json(previous_path)
    validate_registry(previous)
    protocol = load_json(plan['sources']['protocol']['path'])
    publications = current_assets(assets, ['jwst_inspect_scene'])
    publication = publications['assets']['jwst_inspect_scene']
    if not publication['admitted'] or publication['manifest_sha256'] != plan['sources']['scene_manifest']['sha256']:
        raise ValueError('Exposure catalogue requires the current verified source scene')
    exposure_path = member(Path(publication['root']), protocol['exposure_file'])
    exposure = load_json(exposure_path)
    candidates = list(scenarios(exposure))
    roles = sorted(protocol['arms'])
    if len(roles) != 2 or len(set(protocol['arms'].values())) != len(roles) or not candidates:
        raise ValueError('Require distinct paired arms and measured exposure candidates')
    settings_path = Path(plan['sources']['protocol']['path']).parent/protocol['settings']
    settings = load_json(settings_path)
    profile = load_json(plan['sources']['profile']['path'])
    admission_path = profile['source_admission']['path']
    if digest(admission_path) != profile['source_admission']['sha256']:
        raise ValueError('Source admission changed')
    admission = load_json(admission_path)
    factors = {name: False for name in next(iter(plan['cases'].values()))}
    sources = {name: {'path': str(path), 'sha256': digest(path)} for name, path in
               [('plan', plan_path), ('previous_registry', previous_path), ('exposure', exposure_path), ('settings', settings_path)]}
    campaign = {'schema': 'g2_exposure_campaign_v1', 'sources': sources, 'policy': previous['policy'],
                'selection_rule': 'Every unordered published lighting pair; vary each preset through its complete measured exposure ladder except nominal, hold the other nominal, retain both arm orders in one component. Freeze all candidates before allocation; never retry names or seeds by role.',
                'factors': factors, 'horizon_ns': plan['horizon_ns'], 'candidate_count': len(candidates),
                'measurement_scope': 'Published static exposure calibration only; ladder quality and image statistics do not measure prospective native trajectories',
                'quality_rule': 'Retain every original mission setting; never substitute static ladder_spp for native pt_spp',
                'qualification': 'Prospective configurations only; generated lineage and empirical independence remain unverified'}
    output.mkdir(parents=True)
    write(output/'campaign.json', campaign)
    write(output/'publication.json', publications)
    catalogue = {'schema_version': 'split_catalogue_v1', 'families': [{k: v for k, v in row.items() if k not in ('role', 'component_id', 'split_seed')} for row in previous['families']]}
    prior_tokens = {value for row in previous['families'] for value in row['lineage'].values() if value is not None}
    proposals = []
    for order, exposures, varied, point in tqdm(candidates, desc='Exposure configurations', unit='family'):
        common = {'scene_manifest_sha256': publication['manifest_sha256'], 'exposure_source_sha256': sources['exposure']['sha256'],
                  'exposure_time_s_by_preset': exposures, 'view_selection': protocol['view_selection'],
                  'runtime': admission['runtime'], 'project_seed': previous['policy']['seed'],
                  'seed_rule': 'registry_split_seed', 'factors': factors}
        experiment = identity(common)
        descriptor = {'schema': 'g2_exposure_configuration_v1', 'protocol_template': {**protocol, 'arms': dict(zip(roles, order, strict=True))},
                      'settings_template': settings, 'profile': plan['sources']['profile'], 'common_experiment': common,
                      'exposure_override': {'by_preset': exposures, 'varied_preset': varied, 'published_point': point,
                                            'source_sha256': sources['exposure']['sha256']},
                      'seed_binding': 'Use this family registry split_seed before native preparation; template seed is not launch authorization',
                      'horizon_ns': plan['horizon_ns'], 'factors': factors}
        identifier = identity(descriptor)
        path = output/'families'/identifier/'configuration.json'
        write(path, descriptor)
        lineage = {'anomaly_realization': None, 'damage_history': None, 'trajectory_family': experiment,
                   'environment_realization': experiment, 'capture_session': identifier}
        if prior_tokens & {value for value in lineage.values() if value is not None}:
            raise ValueError('Exposure candidate shares previously registered ancestry')
        catalogue['families'].append({'family_id': 'exposure:'+identifier, 'target': 'jwst', 'assignment_timing': 'pre_generation',
            'eligibility': 'eligible', 'evidence': f'{path} sha256={digest(path)}', 'asset_sha256': publication['manifest_sha256'],
            'generation_profile_sha256': digest(path), 'lineage': lineage,
            'null_reasons': {'anomaly_realization': 'Radiation and damage disabled before generation',
                             'damage_history': 'Healthy geometry with no damage history'}})
        proposals.append({'family_id': 'exposure:'+identifier, 'configuration': str(path), 'experiment': experiment})
    write(output/'catalogue.json', catalogue)
    registry = build_registry(catalogue, previous['policy'], previous=previous)
    validate_registry(registry)
    write(output/'registry.json', registry)
    assigned = {row['family_id']: row for row in registry['families']}
    for proposal in proposals:
        proposal.update({key: assigned[proposal['family_id']][key] for key in ('role', 'split_seed', 'component_id')})
    result = {'schema': 'g2_exposure_preparation_v1', 'implementation_sha256': digest(__file__),
              'campaign_sha256': digest(output/'campaign.json'), 'catalogue_sha256': digest(output/'catalogue.json'),
              'registry_sha256': digest(output/'registry.json'), 'families': proposals,
              'validation_families': [row['family_id'] for row in proposals if row['role'] == 'validation'],
              'prior_assignments_preserved': True, 'policy_unchanged': True, 'prospective_enrollment': True,
              'native_launch_ready': False, 'observations_generated': False, 'calibration_admitted': False,
              'remaining': ['Bind registered exposure overrides, protocol and assigned seed to native pre-start admission and readback',
                            'Realize healthy controls with the assigned seed while retaining the measured profile unchanged',
                            'Measure the new native workload before full-fidelity independent healthy trajectory generation',
                            'Verify generated lineage and full-flight calibration admission before detector fitting'],
              'qualification': 'Split membership reserves prospective configurations; it does not establish native execution or independent observations'}
    write(output/'receipt.json', result)
    print(f'Exposure catalogue families={len(proposals)} components={len({r["component_id"] for r in proposals})} validation={len(result["validation_families"])} native_launch_ready={False} output={output}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'previous-registry', 'output', 'assets'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.plan, args.previous_registry, args.output, args.assets)
