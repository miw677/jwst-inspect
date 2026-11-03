"""Read effective account resource limits and validate the same requests for CLI and Dashboard."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

POLICY_PATH = Path('/data/shared/docs/slurm-policy.json')
SHARD_PATH = Path('/data/shared/gpu-shard.env')
PLAN_CONFIG_PATH = Path('/etc/slurm/jwst_gpu_plan.conf')


def awarded_memory_bytes(total_bytes, *, workers=1, environ=None):
    """Bound one training worker by the inherited Slurm memory grant, not whole-card free memory.

    The platform's GB environment field is expressed in GiB. If both budget and fraction are present,
    the smaller grant wins. Actual concurrent numerical workers share the allocation equally.
    """
    if type(workers) is not int or workers < 1 or total_bytes <= 0:
        raise ValueError('GPU memory planning requires positive total memory and worker count')
    environment = os.environ if environ is None else environ
    awarded = float(total_bytes)
    for name, scale, maximum in (("JWST_GPU_MEM_BUDGET_GB", 1024 ** 3, None),
                                 ("JWST_GPU_MEM_FRACTION", total_bytes, 1.0)):
        raw = environment.get(name)
        if raw is None or raw == "":
            continue
        value = float(raw)
        if not math.isfinite(value) or value <= 0 or (maximum is not None and value > maximum):
            raise ValueError(f'Invalid awarded GPU memory setting: {name}')
        awarded = min(awarded, value * scale)
    return int(awarded / workers)


def account_limits(user, *, path=POLICY_PATH):
    """Return the published effective user policy; never substitute a different user's entitlement."""
    path = Path(path)
    if not path.exists():
        return {'available': False, 'partitions': {}, 'source': str(path)}
    document = json.loads(path.read_text(encoding='utf-8'))
    entries = [account.get('users', {}).get(user) for account in document.get('accounts', {}).values()]
    entries = [entry for entry in entries if entry is not None]
    if len(entries) != 1:
        raise ValueError(f'No effective Slurm policy published for {user} in {path}')
    entry = entries[0]
    policy = entry.get('policy', {})
    if not isinstance(policy.get('partitions'), dict):
        raise ValueError('Published Slurm policy has no effective partition limits')
    return {'available': True, 'source': str(path), 'revision': document.get('revision'),
            'partitions': policy['partitions'], 'limits': policy.get('limits', {}),
            'grants': [grant for grant in entry.get('grants', []) if isinstance(grant, dict)]}


def granted_pool(limits, pool, partition):
    """The published grant that lets this account use a reserved GPU pool on a partition, or None."""
    if not pool or pool == 'user':
        return None
    for grant in limits.get('grants', []):
        if grant.get('pool') == pool and partition in (grant.get('partitions') or []):
            return grant
    return None


def cpu_only_partitions():
    """Partitions where a zero-slice (CPU-only) job is valid: `cpu`, plus any the operator names in JWST_CPU_ONLY_PARTITIONS."""
    named = {name.strip() for name in os.environ.get('JWST_CPU_ONLY_PARTITIONS', '').split(',') if name.strip()}
    return {'cpu'} | named


def validate_resources(limits, *, partition, slices, minutes, pool=None):
    """Validate requests before submission; the scheduler remains authoritative for availability.

    `pool` names a reserved GPU pool (the site's `admin` card) that this account reaches through a published
    grant; the grant's slice count and partitions bound the request instead of the shared card's ceilings.
    """
    if type(slices) is not int or slices < (0 if partition in cpu_only_partitions() else 1):
        raise ValueError('GPU slices must be a positive integer (zero for a CPU coordinator)')
    if type(minutes) is not int or minutes < 1:
        raise ValueError('GPU time limit must be a positive integer in minutes')
    if not limits['available']:
        return
    entry = limits['partitions'].get(partition)
    if not entry or not entry.get('enabled'):
        raise ValueError(f'Slurm partition {partition} is unavailable to this account')
    maximum = entry.get('max_wall_minutes')
    if maximum is not None and minutes > maximum:
        raise ValueError(f'{partition} allows at most {maximum} minutes; requested {minutes}')
    if pool and pool != 'user':
        grant = granted_pool(limits, pool, partition)
        if grant is None:
            raise ValueError(f'No published grant lets this account use the {pool} GPU pool on {partition}')
        maximum = grant.get('slices')
        if maximum is not None and slices > maximum:
            raise ValueError(f'The {pool} grant allows at most {maximum} GPU slices on {partition}; requested {slices}')
        return
    maximum = entry.get('max_slices_per_job')
    if maximum is not None and slices > maximum:
        raise ValueError(f'{partition} allows at most {maximum} GPU slices; requested {slices}')
    concurrent = limits.get('limits', {}).get('max_concurrent_slices', {}).get('user')
    if concurrent is not None and slices > concurrent:
        raise ValueError(f'This account allows at most {concurrent} concurrent user GPU slices')


def site_plan_rules(*, shard_path=SHARD_PATH, config_path=PLAN_CONFIG_PATH):
    """Read site-published plan knobs without weakening them through process environment overrides."""
    values = {}
    for path in (Path(shard_path), Path(config_path)):
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                key, separator, value = line.partition('=')
                if separator and not key.strip().startswith('#'):
                    values[key.strip()] = value.split('#', 1)[0].strip().strip('\"\'')
    def number(name, fallback):
        """Reject malformed or nonpositive numeric platform settings."""
        value = float(values.get(name, fallback))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'Invalid site GPU setting: {name}')
        return value
    return {
        'slice_mib': number('GPU_SHARD_BUDGET_MIB', 2930),
        'ceiling': int(number('GPU_SHARD_MAX_PER_JOB', 12)),
        'idle_util_pct': number('GPU_PLAN_IDLE_UTIL_PCT', 70),
        'long_seconds': number('GPU_PLAN_LONG_RUN_S', 1800),
        'small_seconds': number('GPU_PLAN_SMALL_JOB_S', 1800),
        'ladder_points': int(number('GPU_PLAN_LADDER_MIN_POINTS', 3)),
        'best_fraction': number('GPU_PLAN_LADDER_BEST_FRAC', .9),
        'max_age_seconds': number('GPU_PLAN_MAX_AGE_S', 43200),
    }
