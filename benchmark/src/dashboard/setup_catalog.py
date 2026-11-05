"""Read source-backed setup choices without importing policies or running models."""
import ast
import getpass
from pathlib import Path
from .config import ROOT, contained, digest, read_json

def load_setup(config):
    settings = config.get('generation_workspace', {})
    result = dict(settings)
    result.update(flights=[], models=[], recipes=[], errors=[], model_datasets=[])
    for source in config.get('datasets', []):
        row={k:source.get(k) for k in ('id','root','split_file','split_sha256','prior_use')}
        if source.get('split_file'):
            try:
                split=contained(source['split_file'],config['data_roots'])
                if digest(split)!=source['split_sha256']:raise ValueError('Split pin changed')
                from collections import Counter
                row['counts']=dict(Counter(read_json(split).values()))
            except (OSError,ValueError,TypeError) as error:result['errors'].append(str(error))
        result['model_datasets'].append(row)
    defaults = dict(settings.get('defaults', {}))
    defaults['output_root'] = defaults.get('output_root_template', '').format(user=getpass.getuser(), username=getpass.getuser())
    result['defaults'] = defaults
    scene = dict(settings.get('locked_scene', {}))
    scene['verified'] = False
    if scene:
        try:
            for key, sha_key in (('manifest', 'manifest_sha256'), ('root_file', 'root_sha256')):
                path = contained(scene[key], config['data_roots'])
                if digest(path) != scene[sha_key]:
                    raise ValueError('Fixed scene pin mismatch')
            scene['verified'] = True
        except (OSError, ValueError, KeyError) as error:
            result['errors'].append(f'Fixed scene: {error}')
    result['locked_scene'] = scene
    # Read supported cadence choices from the pinned Group 3 configuration source.
    ref = next((r for r in config['references'] if r['id'] == 'g3_run_config'), None)
    result['capture_intervals'] = []
    if ref:
        path = ROOT.parent / ref['path']
        if digest(path) == ref['sha256']:
            for node in ast.parse(path.read_text()).body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'CADENCES' for t in node.targets):
                    result['capture_intervals'] = list(ast.literal_eval(node.value))
    # Read the authored directional preset without importing the simulation runtime.
    result['directional_fill_defaults'] = {}
    ref = next((r for r in config['references'] if r['id'] == 'g3_lighting'), None)
    if ref:
        path = ROOT.parent / ref['path']
        if digest(path) == ref['sha256']:
            for node in ast.parse(path.read_text()).body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'FILL_LIGHT_DEFAULTS' for t in node.targets):
                    result['directional_fill_defaults'] = ast.literal_eval(node.value)
    sources = config.get('setup_sources', {})
    for source in sources.get('flight_roots', []):
        try:
            root = contained(source, config['data_roots'])
            for manifest in sorted(root.glob('*/metrics/manifest.json')):
                path = contained(manifest, [root])
                data = read_json(path)
                flight = data.get('config') or {}
                telemetry = contained(path.parent / 'telemetry.jsonl', [root])
                if not telemetry.is_file() or flight.get('group1_scene_mode') != 'jwst':
                    continue
                capture = flight.get('capture', {})
                result['flights'].append({'id': path.parent.parent.name, 'label': path.parent.parent.name,
                    'manifest': str(path), 'manifest_sha256': digest(path), 'created_at': data.get('created_at'),
                    'policy': flight.get('controller'), 'seed': flight.get('seed'),
                    'inspection_mode': flight.get('inspection_mode'), 'steps': flight.get('episode_length_steps'),
                    'capture_interval_steps': capture.get('cadence_steps'), 'resolution': capture.get('resolution'),
                    'simulation_dt_s': data.get('mission', {}).get('dt_s'),
                    'planner': data.get('runtime', {}).get('view_planner'),
                    'telemetry': str(telemetry), 'telemetry_bytes': telemetry.stat().st_size,
                    'scope': 'Recorded route available for planning; scene compatibility, prior use and split eligibility require review before replay.'})
        except (OSError, ValueError, KeyError, TypeError) as error:
            result['errors'].append(f'Flight catalogue: {error}')
    result['flights'] = list({flight['id']: flight for flight in result['flights']}.values())
    reference = next((f for f in result['flights'] if f['id'] == sources.get('reference_flight')), None)
    if reference:
        result['defaults'].update(seed=reference['seed'], capture_interval_steps=reference['capture_interval_steps'],
            episode_steps=reference['steps'], simulation_dt_s=reference['simulation_dt_s'], reference_flight=reference['id'])
    seed = result['defaults'].get('seed')
    result['seeds'] = sorted({f['seed'] for f in result['flights'] if isinstance(f.get('seed'), int)} | ({seed} if isinstance(seed, int) else set()))
    for source in sources.get('model_releases', []):
        try:
            path = contained(source['path'], config['data_roots'])
            if digest(path) != source['sha256']:
                raise ValueError('Model release hash mismatch')
            data = read_json(path)
            seed = str(data['recommended_model_seed'])
            pin = data['pins'][f'seed_{seed}_checkpoint']
            result['models'].append({'id': source['id'], 'label': source['label'], 'architecture': data['model'],
                'seed': int(seed), 'checkpoint_path': pin['path'], 'checkpoint_sha256': pin['sha256'], 'release_sha256': source['sha256'],
                'scope': data['scope'], 'preprocessing_source': data['training_data'],
                'recipe': data['seed_summary'][seed].get('recipe', {}),
                'scoring_profile_sha256': data['pins']['scoring_profile']['sha256'],
                'class_mapping_sha256': data['pins']['class_alias_map']['sha256']})
            result['recipes'].append({'id': source['id']+'-recipe', 'label': 'DeepLab · recorded v2 recipe',
                'architecture': data['model'], 'values': data['seed_summary'][seed].get('recipe', {}),
                'source_sha256': source['sha256'], 'scope': 'Recorded development recipe; changes and new-data use require review.'})
        except (OSError, ValueError, KeyError, TypeError) as error:
            result['errors'].append(f"Model {source['id']}: {error}")
    for source in sources.get('recipe_records', []):
        try:
            path = contained(source['path'], config['data_roots'])
            if digest(path) != source['sha256']:
                raise ValueError('Recipe metadata hash mismatch')
            data = read_json(path)
            values = {key: data[key] for key in ('epochs', 'batch', 'amp', 'channels_last', 'lr', 'lr_schedule', 'warmup_epochs', 'class_weights') if key in data}
            result['recipes'].append({'id': source['id'], 'label': source['label'], 'architecture': data['model'],
                'values': values, 'source_sha256': source['sha256'], 'scope': 'Recorded run metadata, not a complete executable recipe.'})
        except (OSError, ValueError, KeyError, TypeError) as error:
            result['errors'].append(f"Recipe {source['id']}: {error}")
    return result
