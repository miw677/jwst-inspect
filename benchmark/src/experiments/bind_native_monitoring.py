"""Bind prospective monitoring settings without reinterpreting retained collections."""
import json
import os
from pathlib import Path


def binding(environment, *, overrides=None):
    """Make every monitoring limit explicit before a new native capture is prepared."""
    from native_nvml_policy import parameters
    requested = {**environment, **(os.environ if overrides is None else overrides)}
    cadence = int(requested.get('G2_NATIVE_PROCESS_SAMPLE_S', '1'))
    if not 1 <= cadence <= 10:
        raise ValueError('Native process sampling must fit the installed pmon interval range')
    derived = parameters(cadence, requested)
    explicit = {
        'G2_NATIVE_PROCESS_SAMPLE_S': str(cadence),
        'G2_ACTIVITY_MAX_GAP_CADENCES': requested.get('G2_ACTIVITY_MAX_GAP_CADENCES', '2'),
        'G2_NVML_RETRY_INTERVAL_S': str(derived['retry_interval_s']),
        'G2_NVML_COLLECTOR_MAX_GAP_S': str(derived['collector_gap_limit_s']),
        'G2_NVML_DRIVER_MAX_AGE_S': str(derived['driver_age_limit_s']),
        'G2_NVML_RETRY_BUDGET_S': str(derived['retry_budget_s']),
    }
    return {'nvml_policy': parameters(cadence, explicit), 'nvml_policy_derivation': derived,
            'nvml_sampler_environment': explicit}


def measured(attempt, sizing, environment):
    """Preserve a measured v2 policy while leaving frozen legacy collections unchanged."""
    path = Path(attempt)/'run/native/process-activity/receipt.json'
    if not path.exists():
        return None
    receipt = json.loads(path.read_text())
    if receipt.get('nvml_collection_schema') != 'g2_nvml_bounded_attempts_v2':
        return None
    from native_nvml_policy import recorded
    policy = recorded(receipt)
    frozen = binding(environment, overrides={})
    if sizing.get('nvml_policy') != policy or frozen['nvml_policy'] != policy:
        raise ValueError('Measured monitoring policy differs from its sizing or launch environment')
    explicit = frozen['nvml_sampler_environment']
    if sizing.get('nvml_sampler_environment') != explicit or any(environment.get(key) != value for key, value in explicit.items()):
        raise ValueError('Measured monitoring environment is absent or changed')
    prospective = binding(environment)
    if prospective['nvml_policy'] != policy or prospective['nvml_sampler_environment'] != explicit:
        raise ValueError('New monitoring settings require a fresh native measurement')
    return {key: sizing[key] for key in frozen}
