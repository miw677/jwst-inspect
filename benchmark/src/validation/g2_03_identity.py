"""Bind pilot audit reuse to its complete evaluation identity."""
import hashlib
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path

from image_quality_limits import POLICY_VERSION, quality_limits


def digest(path):
    """Hash an evidence file without changing it."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(pilot):
    """Resolve inputs, source, dependencies and effective scientific settings."""
    pilot = Path(pilot)
    source = Path(__file__).parent
    defaults = {'EXPECTED_FRAMES': '1000', 'WIDTH': '1920', 'HEIGHT': '1080', 'AUDIT_STRATA': '4', 'AUDIT_PER_STRATUM': '4', 'SEED': '50', 'BACKGROUND_NONBLACK': '0.02', 'NEAR_WHITE_CODE': '254'}
    files = ('g2_03_batch_gate.py', 'g2_03_identity.py', 'image_quality_limits.py', 'check_image_quality.py', 'validate_schema_v2.py')
    inputs = ('manifest.json', 'bundle/b1_pilot.yaml', 'bundle/semantic_labels_v1.json', 'bundle/material_library_v1.json', 'run/run_manifest.json')
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    return {'git_commit': revision, 'schema': 'g2-03-audit-identity-v1', 'policy': POLICY_VERSION, 'limits': quality_limits(), 'settings': {name: os.environ.get('G2_03_' + name, default) for name, default in defaults.items()}, 'source': {name: digest(source / name) for name in files}, 'schema_sha256': digest(source.parents[1] / 'interface/synthetic_schema_v2.json'), 'inputs': {name: digest(pilot / name) for name in inputs}, 'versions': {name: importlib.metadata.version(name) for name in ('cupy-cuda13x', 'numpy', 'Pillow', 'PyYAML', 'jsonschema')}}


def cache_key(value):
    """Use canonical JSON to identify an evaluation."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def require_identity(report, expected):
    """Refuse historical or mismatched caches rather than relabeling them."""
    if report.get('identity') != expected or report.get('cache_key') != cache_key(expected):
        raise ValueError('Pilot audit identity mismatch or missing provenance; rerun the affected full audit in a new output root')
    if report.get('quality_policy_version') != expected['policy'] or report.get('quality_limits') != expected['limits']:
        raise ValueError('Pilot quality policy contradicts the bound evaluation identity')
