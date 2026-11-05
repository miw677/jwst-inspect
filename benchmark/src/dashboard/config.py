"""Resolve documented references and allowlisted local data without modifying source artifacts."""
import hashlib
import json
from pathlib import Path
from jsonschema import Draft202012Validator, ValidationError

ROOT = Path(__file__).resolve().parents[2]

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f'Invalid JSON constant: {value}')))

def contained(path, roots):
    resolved = Path(path).resolve()
    if not any(resolved.is_relative_to(Path(root).resolve()) for root in roots):
        raise ValueError(f'Path outside configured roots: {path}')
    return resolved

def load_config(path=None, overlay=None):
    path = Path(path or ROOT / 'configs/g2_dashboard.json').resolve()
    config = read_json(path)
    if overlay:
        local = read_json(overlay)
        if set(local) - {'data_roots', 'registries', 'datasets', 'metric_reports', 'setup_sources'}:
            raise ValueError('Local overlay can configure data only')
        config.update(local)
    schema = read_json(ROOT / 'interface/dashboard_config_v1.schema.json')
    try:
        Draft202012Validator(schema).validate(config)
    except ValidationError as error:
        raise ValueError(f"Invalid dashboard configuration at {list(error.absolute_path)}: {error.message}") from error
    if config["display"]["page_size"] > config["display"]["max_page_size"]:
        raise ValueError("Page size exceeds maximum page size")
    for key in ('datasets', 'registries', 'metric_reports'):
        ids = [item['id'] for item in config[key]]
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate IDs in {key}')
    if config['mode'] != 'read_only':
        raise ValueError('Only read-only mode is implemented')
    config['_config_path'] = str(path)
    config['_overlay_path'] = str(Path(overlay).resolve()) if overlay else None
    config['_sha256'] = hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return config

def reference_status(config):
    rows = []
    for ref in config['references']:
        row = dict(ref)
        path = (ROOT.parent / ref['path']).resolve() if ref.get('path') else None
        row['verified'] = False
        if path and path.is_relative_to(ROOT.parent) and path.is_file() and ref.get('sha256'):
            row['actual_sha256'] = digest(path)
            row['verified'] = row['actual_sha256'] == ref['sha256']
        row['status'] = 'source_verified_runtime_unqualified' if row['verified'] else 'unresolved_or_changed'
        rows.append(row)
    return rows
