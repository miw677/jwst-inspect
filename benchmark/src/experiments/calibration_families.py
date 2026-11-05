"""Prepare prospective healthy families without selecting identities by split outcome."""
import argparse
import itertools
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
from handoff import digest, load_json
from independent_controls import read_plan
from pilot_assets import current_assets
from portable_temporal import member, write
from run_roots import refusal
from split_registry import build_registry, identity, validate_registry


def prepare(plan_path, previous_path, output, assets):
    """Enroll the complete published nuisance-pair catalogue before observing assignments."""
    plan_path, previous_path, output = (Path(p).resolve() for p in (plan_path, previous_path, output))
    if refusal(output) or output.exists() or any(output.is_relative_to(p.parent) or p.is_relative_to(output) for p in (plan_path, previous_path)):
        raise ValueError('Calibration preparation requires a fresh separate output')
    plan = read_plan(plan_path)
    previous = load_json(previous_path)
    validate_registry(previous)
    protocol = load_json(plan['sources']['protocol']['path'])
    publications = current_assets(assets, ['jwst_inspect_scene'])
    publication = publications['assets']['jwst_inspect_scene']
    scene = Path(publication['root'])
    if not publication['admitted'] or publication['manifest_sha256'] != plan['sources']['scene_manifest']['sha256']:
        raise ValueError('Calibration requires current verified scene inputs; rebind changed publications explicitly')
    exposure_path = member(scene, protocol['exposure_file'])
    presets = sorted(load_json(exposure_path)['presets'])
    roles = sorted(protocol['arms'])
    if len(roles) != 2 or len(set(protocol['arms'].values())) != len(roles):
        raise ValueError('Calibration requires the original distinct paired-arm protocol')
    profile = load_json(plan['sources']['profile']['path'])
    source_admission = load_json(profile['source_admission']['path'])
    if digest(profile['source_admission']['path']) != profile['source_admission']['sha256']:
        raise ValueError('Calibration source admission changed')
    training = [row for row in previous['families'] if row['generation_profile_sha256'] == plan['sources']['profile']['sha256']]
    if not training or any(row['role'] != 'train' for row in training):
        raise ValueError('Calibration comparison requires the registered source training family')
    settings_path = Path(plan['sources']['protocol']['path']).parent/protocol['settings']
    settings = load_json(settings_path)
    old_pair = sorted(protocol['arms'].values())
    specification = {'schema': 'g2_healthy_calibration_campaign_v1',
                     'sources': {'plan': {'path': str(plan_path), 'sha256': digest(plan_path)},
                                 'previous_registry': {'path': str(previous_path), 'sha256': digest(previous_path)},
                                 'exposure': {'path': str(exposure_path), 'sha256': digest(exposure_path)},
                                 'settings': {'path': str(settings_path), 'sha256': digest(settings_path)}},
                     'selection_rule': 'All ordered pairs of distinct published presets, excluding the existing unordered training pair; reversed pairs share ancestry. Never retry identities or seeds by assigned role.',
                     'presets': presets, 'excluded_training_pair': old_pair,
                     'factors': {name: False for name in next(iter(plan['cases'].values()))},
                     'horizon_ns': plan['horizon_ns'], 'policy': previous['policy'],
                     'qualification': 'Prospective configuration ancestry only; no generated observations or empirical independence claim'}
    output.mkdir(parents=True)
    write(output/'campaign.json', specification)
    write(output/'publication.json', publications)
    catalogue = {'schema_version': 'split_catalogue_v1', 'families': [{k: v for k, v in row.items() if k not in ('role', 'component_id', 'split_seed')} for row in previous['families']]}
    proposals = []
    for pair in itertools.permutations(presets, len(roles)):
        if sorted(pair) == old_pair:
            continue
        configured = {**protocol, 'arms': dict(zip(roles, pair, strict=True))}
        common = {'scene_manifest_sha256': publication['manifest_sha256'], 'lighting_pair': sorted(pair),
                  'view_selection': protocol['view_selection'], 'runtime': source_admission['runtime'],
                  'project_seed': previous['policy']['seed'], 'seed_rule': 'registry_split_seed', 'factors': specification['factors']}
        experiment = identity(common)
        descriptor = {'schema': 'g2_healthy_calibration_configuration_v1', 'protocol': configured,
                      'settings_template': settings, 'profile': plan['sources']['profile'], 'common_experiment': common,
                      'seed_binding': 'Resolve from this family in the prospective registry before launch; template seed is not execution authorization',
                      'horizon_ns': plan['horizon_ns'], 'factors': specification['factors']}
        identifier = identity(descriptor)
        family_id = 'calibration:'+identifier
        directory = output/'families'/identifier
        write(directory/'configuration.json', descriptor)
        lineage = {'anomaly_realization': None, 'damage_history': None, 'trajectory_family': experiment,
                   'environment_realization': experiment, 'capture_session': identifier}
        prior_tokens = {value for row in previous['families'] for value in row['lineage'].values() if value is not None}
        if prior_tokens & {value for value in lineage.values() if value is not None}:
            raise ValueError('New calibration configuration shares registered ancestry')
        catalogue['families'].append({'family_id': family_id, 'target': 'jwst', 'assignment_timing': 'pre_generation',
            'eligibility': 'eligible', 'evidence': f'{directory/"configuration.json"} sha256={digest(directory/"configuration.json")}',
            'asset_sha256': publication['manifest_sha256'], 'generation_profile_sha256': digest(directory/'configuration.json'),
            'lineage': lineage, 'null_reasons': {'anomaly_realization': 'Both radiation and damage disabled before generation',
                                              'damage_history': 'Healthy nominal geometry with no damage history'}})
        proposals.append({'family_id': family_id, 'configuration': str(directory/'configuration.json'), 'experiment': experiment})
    registry = build_registry(catalogue, previous['policy'], previous=previous)
    validate_registry(registry)
    write(output/'registry.json', registry)
    assigned = {row['family_id']: row for row in registry['families']}
    for proposal in proposals:
        family = assigned[proposal['family_id']]
        proposal.update(role=family['role'], split_seed=family['split_seed'], component_id=family['component_id'])
    eligible = [row for row in proposals if row['role'] == 'validation']
    result = {'schema': 'g2_calibration_family_preparation_v1', 'implementation_sha256': digest(__file__),
              'campaign_sha256': digest(output/'campaign.json'), 'registry_sha256': digest(output/'registry.json'),
              'families': proposals, 'validation_families': [row['family_id'] for row in eligible],
              'prior_assignments_preserved': True, 'policy_unchanged': True, 'prospective_enrollment': True,
              'native_launch_ready': False, 'observations_generated': False, 'calibration_admitted': False,
              'remaining': ['Bind the prospective registry, assigned seed and changed protocol to native pre-start admission without rewriting a measured sensor profile',
                            'Prepare healthy count realization using its registered seed with both factors disabled',
                            'Measure the new native workload before generating complete independent calibration trajectories',
                            'Validate actual source identity, observation lineage and calibration admission after generation'],
              'qualification': 'Prepared source-backed registry enrollment; native execution and statistical independence are not yet verified'}
    if not eligible:
        result['remaining'].insert(0, 'No validation component was assigned by this fixed catalogue; do not rename or reseed candidates to force a split')
        request = {'schema': 'g2_calibration_allocation_proposal_v1', 'status': 'proposal_not_assigned',
                   'requested_role': 'validation', 'campaign_sha256': result['campaign_sha256'],
                   'registry_sha256': result['registry_sha256'], 'observations_generated': False,
                   'existing_policy': previous['policy'],
                   'components': {component: [row['family_id'] for row in proposals if row['component_id'] == component]
                                  for component in sorted({row['component_id'] for row in proposals})},
                   'required_decision': 'Define a versioned prospective calibration allocation protocol, or an independently justified new scenario catalogue, before preparing additional identities. Preserve all existing families and assignments.',
                   'forbidden_shortcuts': ['Relabel existing training observations', 'Search seeds or names for a desired hash split',
                                           'Separate reversed lighting pairs', 'Claim native or calibration admission from this proposal']}
        write(output/'allocation-proposal.json', request)
        result['allocation_proposal_sha256'] = digest(output/'allocation-proposal.json')
    write(output/'receipt.json', result)
    print(f'Calibration prepared families={len(proposals)} components={len({row["component_id"] for row in proposals})} validation_families={len(eligible)} native_launch_ready={False} output={output}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'previous-registry', 'output', 'assets'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.plan, args.previous_registry, args.output, args.assets)
