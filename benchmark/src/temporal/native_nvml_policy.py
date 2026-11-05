"""Freeze independent NVML coverage, driver-age and retry limits before collection."""
import hashlib
import math
import os
from pathlib import Path


def validate(policy, cadence):
    """Reject invalid independent bounds without requiring them to equal each other."""
    keys = {'schema', 'cadence_s', 'retry_interval_s', 'collector_gap_limit_s', 'driver_age_limit_s', 'retry_budget_s', 'sources'}
    if set(policy) != keys or policy['schema'] != 'g2_nvml_policy_v1' or policy['cadence_s'] != cadence:
        raise ValueError('NVML policy schema or sampling cadence differs')
    values = [policy[key] for key in keys-{'schema', 'sources'}]
    if not all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in values):
        raise ValueError('NVML policy limits must be finite positive numbers')
    if not policy['retry_interval_s'] < min(cadence, policy['retry_budget_s']):
        raise ValueError('NVML retry interval must fit the sampling cadence and retry budget')
    if set(policy['sources']) != keys-{'schema', 'sources', 'cadence_s'} or not all(isinstance(value, str) and value for value in policy['sources'].values()):
        raise ValueError('NVML policy requires a source for every limit')
    return policy


def parameters(cadence, environ=None):
    """Resolve independent controls with the original cadence-derived defaults."""
    env = os.environ if environ is None else environ
    legacy = float(env.get('G2_ACTIVITY_MAX_GAP_CADENCES', '2')) * cadence
    interval = float(env.get('G2_NVML_RETRY_INTERVAL_S', '0.198615'))
    if not math.isfinite(legacy) or legacy <= 0:
        raise ValueError('Legacy NVML cadence-derived default must be finite and positive')
    knobs = {'collector_gap_limit_s': 'G2_NVML_COLLECTOR_MAX_GAP_S',
             'driver_age_limit_s': 'G2_NVML_DRIVER_MAX_AGE_S', 'retry_budget_s': 'G2_NVML_RETRY_BUDGET_S'}
    policy = {'schema': 'g2_nvml_policy_v1', 'cadence_s': cadence, 'retry_interval_s': interval,
              **{key: float(env.get(knob, str(legacy))) for key, knob in knobs.items()},
              'sources': {key: knob if knob in env else 'cadence_s * G2_ACTIVITY_MAX_GAP_CADENCES (default 2)'
                          for key, knob in knobs.items()}}
    policy['sources']['retry_interval_s'] = 'G2_NVML_RETRY_INTERVAL_S' if 'G2_NVML_RETRY_INTERVAL_S' in env else 'measured retry cadence default'
    return validate(policy, cadence)


def recorded(receipt):
    """Use only the policy bound at collection, never the evaluator's environment."""
    if receipt.get('nvml_collection_schema') != 'g2_nvml_bounded_attempts_v2':
        raise ValueError('Legacy NVML collection requires its frozen verifier; policy migration cannot relabel it')
    if receipt['nvml_policy_implementation_sha256'] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('NVML policy implementation changed')
    policy = validate(receipt['nvml_retry'], receipt['cadence_s'])
    knobs = {'collector_gap_limit_s': 'G2_NVML_COLLECTOR_MAX_GAP_S', 'driver_age_limit_s': 'G2_NVML_DRIVER_MAX_AGE_S',
             'retry_budget_s': 'G2_NVML_RETRY_BUDGET_S', 'retry_interval_s': 'G2_NVML_RETRY_INTERVAL_S'}
    for key, knob in knobs.items():
        if knob in os.environ and float(os.environ[knob]) != policy[key]:
            raise ValueError(f'NVML policy override differs from retained collection: {knob}')
    return policy
