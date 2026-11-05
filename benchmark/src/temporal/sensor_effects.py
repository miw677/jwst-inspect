"""Apply independently sourced sensor imperfections using immutable acquisition identities."""
import hashlib
import math
import os

from handoff import canonical, digest
from sensor_configuration import read_settings


def cadence_mask(acquisition_ns, period, phase, previous_acquisition_ns=None):
    """Select the first acquired sample per interval across rounded native epochs and chunks."""
    import torch
    if previous_acquisition_ns is not None and (type(previous_acquisition_ns) is not int or not 0 <= previous_acquisition_ns < int(acquisition_ns[0])):
        raise ValueError('Sensor chunk predecessor must precede its first acquisition')
    buckets = torch.div(acquisition_ns-phase, period, rounding_mode='floor')
    previous_bucket = -1 if previous_acquisition_ns is None else (previous_acquisition_ns-phase)//period
    prior = torch.cat((torch.tensor([previous_bucket], device=acquisition_ns.device, dtype=torch.int64), buckets[:-1]))
    return (acquisition_ns >= phase) & (buckets > prior)


def delivery_parameters(sources):
    """Check sourced timing parameters against the integer timestamp representation."""
    expected = {'sample_period_ns', 'sample_phase_ns', 'latency_ns', 'latency_jitter_ns', 'dropout_probability'}
    if set(sources) != expected:
        raise ValueError('Delivery requires the complete timing parameter set')
    parameters = {name: row['value'] for name, row in sources.items()}
    ceiling = 2**63-1
    for name, row in sources.items():
        value = row['value']
        if name == 'dropout_probability':
            if row['units'] != 'probability' or type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Delivery dropout must be a finite probability')
        elif row['units'] != 'ns' or type(value) is not int or not 0 <= value <= ceiling:
            raise ValueError('Delivery timing must fit nonnegative integer nanoseconds')
    period, phase = parameters['sample_period_ns'], parameters['sample_phase_ns']
    latency, jitter = parameters['latency_ns'], parameters['latency_jitter_ns']
    if period <= 0 or phase >= period or jitter > latency:
        raise ValueError('Delivery cadence, phase or latency jitter is invalid')
    if latency+jitter > ceiling or 2*jitter+1 > ceiling:
        raise ValueError('Delivery schedule exceeds integer nanosecond range')
    return parameters


def schedule_delivery(acquisition_ns, *, settings_path, channel_id, reset_id, previous_acquisition_ns=None):
    """Batch camera timing effects independently of image values and detector calibration."""
    import torch
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1 or acquisition_ns.device.type != 'cuda':
        raise ValueError('Delivery scheduling requires one Slurm-granted CUDA device')
    if acquisition_ns.ndim != 1 or not len(acquisition_ns) or acquisition_ns.dtype != torch.int64 or bool((acquisition_ns < 0).any()) or bool((torch.diff(acquisition_ns) <= 0).any()):
        raise ValueError('Delivery scheduling needs strictly increasing integer acquisition epochs')
    sources = read_settings(settings_path)
    parameters = delivery_parameters(sources)
    period, phase = parameters['sample_period_ns'], parameters['sample_phase_ns']
    latency, jitter = parameters['latency_ns'], parameters['latency_jitter_ns']
    if period <= 0 or phase >= period or jitter > latency:
        raise ValueError('Delivery cadence, phase or latency jitter is invalid')
    ceiling = torch.iinfo(torch.int64).max
    if latency + jitter > ceiling or 2*jitter + 1 > ceiling or bool((acquisition_ns > ceiling-latency-jitter).any()):
        raise ValueError('Delivery schedule exceeds integer nanosecond range')
    if any(not isinstance(value, str) or not value.strip() for value in (channel_id, reset_id)):
        raise ValueError('Delivery randomness requires channel and reset identities')
    seed = int(os.environ.get('G2_SENSOR_SEED', '50'))
    if seed < 0:
        raise ValueError('Sensor seed must be nonnegative')
    seeds = {name: int.from_bytes(hashlib.sha256(canonical({'seed': seed, 'channel': channel_id, 'reset': reset_id, 'effect': name})).digest()[:8], 'little') for name in ('latency', 'dropout')}
    epochs = acquisition_ns.cpu().tolist()
    def words(effect):
        prefix = seeds[effect].to_bytes(8, 'little')
        return torch.tensor([int.from_bytes(hashlib.sha256(prefix + epoch.to_bytes(8, 'little') + (0).to_bytes(8, 'little')).digest()[:8], 'little') >> 1 for epoch in epochs], device=acquisition_ns.device, dtype=torch.int64)
    delay = torch.remainder(words('latency'), 2*jitter+1)-jitter+latency
    selected = cadence_mask(acquisition_ns, period, phase, previous_acquisition_ns)
    uniform = ((words('dropout') >> 10)+1).to(torch.float64)/float(2**53+2)
    return {'scheduled_arrival_ns': acquisition_ns+delay, 'selected': selected,
            'dropped': selected & (uniform < parameters['dropout_probability']),
            'provenance': {'schema': 'g2_sensor_delivery_model_v1', 'settings': sources, 'seed': seed,
                'effect_seeds': seeds, 'channel_id': channel_id, 'reset_id': reset_id,
                'previous_acquisition_ns': previous_acquisition_ns,
                'cadence': 'First available acquisition per phase-aligned interval; missed intervals remain absent without interpolation',
                'source_kind': 'synthetic_proxy', 'sensor_calibrated': False, 'native_delivery_measured': False,
                'implementation_sha256': digest(__file__), 'torch': torch.__version__, 'cuda': torch.version.cuda}}


def effect_settings(path, *, width, units):
    """Require explicit source-backed parameters without providing operating defaults."""
    settings = read_settings(path)
    expected = {'sample_period_ns': 'ns', 'sample_phase_ns': 'ns', 'latency_ns': 'ns', 'latency_jitter_ns': 'ns',
                'dropout_probability': 'probability', 'bias': units, 'drift_per_s': f'{units}/s',
                'noise_std': units, 'quantization_step': units}
    if set(settings) != set(expected):
        raise ValueError('Sensor effects require the complete, explicit parameter set')
    if type(width) is not int or width <= 0:
        raise ValueError('Sensor effects require a positive declared channel width')
    result = {}
    for name, unit in expected.items():
        row, value = settings[name], settings[name]['value']
        if row['units'] != unit:
            raise ValueError(f'Sensor effect units disagree: {name}')
        if name in ('bias', 'drift_per_s', 'noise_std', 'quantization_step'):
            if not isinstance(value, list) or len(value) != width or any(type(item) not in (int, float) or not math.isfinite(item) for item in value):
                raise ValueError(f'Sensor effect requires a finite vector of the declared width: {name}')
            if name in ('noise_std', 'quantization_step') and any(item < 0 for item in value):
                raise ValueError(f'Sensor effect must be nonnegative: {name}')
        elif unit == 'ns':
            if type(value) is not int or value < 0:
                raise ValueError(f'Sensor timing must be nonnegative integer nanoseconds: {name}')
        elif type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Sensor dropout probability must be within the unit interval')
        result[name] = value
    if result['sample_period_ns'] <= 0 or result['sample_phase_ns'] >= result['sample_period_ns']:
        raise ValueError('Sample phase must fall inside the positive sampling period')
    if result['latency_ns'] < result['latency_jitter_ns']:
        raise ValueError('Latency jitter cannot schedule delivery before acquisition')
    delivery_parameters({name: settings[name] for name in ('sample_period_ns', 'sample_phase_ns', 'latency_ns', 'latency_jitter_ns', 'dropout_probability')})
    return result, settings


def apply_effects(acquisition_ns, values, *, settings_path, units, channel_id, reset_id, previous_acquisition_ns=None):
    """Model samples on CUDA while keeping planned delivery separate from actual callbacks."""
    import torch
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1 or values.device.type != 'cuda' or acquisition_ns.device != values.device:
        raise ValueError('Sensor effects require tensors on the same Slurm-granted CUDA device')
    if values.ndim != 2 or not len(values) or acquisition_ns.shape != values.shape[:1] or acquisition_ns.dtype != torch.int64:
        raise ValueError('Sensor effects need a complete nonempty sample matrix and integer acquisition epochs')
    if values.dtype != torch.float64 or not bool(torch.isfinite(values).all()) or bool((acquisition_ns < 0).any()) or bool((torch.diff(acquisition_ns) <= 0).any()):
        raise ValueError('Sensor inputs need finite float64 values and strictly increasing nonnegative acquisition epochs')
    if any(not isinstance(value, str) or not value.strip() for value in (channel_id, reset_id)):
        raise ValueError('Sensor randomness requires channel and reset identities')
    parameters, sources = effect_settings(settings_path, width=values.shape[1], units=units)
    seed = int(os.environ.get('G2_SENSOR_SEED', '50'))
    if seed < 0:
        raise ValueError('Sensor seed must be nonnegative')
    seeds = {name: int.from_bytes(hashlib.sha256(canonical({'seed': seed, 'channel': channel_id, 'reset': reset_id, 'effect': name})).digest()[:8], 'little')
             for name in ('latency', 'dropout', 'noise')}
    epochs = acquisition_ns.cpu().tolist()

    def words(effect, width):
        prefix = seeds[effect].to_bytes(8, 'little')
        data = [[int.from_bytes(hashlib.sha256(prefix + epoch.to_bytes(8, 'little') + column.to_bytes(8, 'little')).digest()[:8], 'little') >> 1
                 for column in range(width)] for epoch in epochs]
        return torch.tensor(data, device=values.device, dtype=torch.int64)

    def uniform(effect, width):
        return ((words(effect, width) >> 10) + 1).to(torch.float64) / float(2**53 + 2)
    jitter = parameters['latency_jitter_ns']
    ceiling = torch.iinfo(torch.int64).max
    if parameters['latency_ns'] + jitter > ceiling or bool((acquisition_ns > ceiling - parameters['latency_ns'] - jitter).any()):
        raise ValueError('Sensor delivery schedule exceeds integer nanosecond range')
    delays = torch.remainder(words('latency', 1).squeeze(-1), 2 * jitter + 1) - jitter
    selected = cadence_mask(acquisition_ns, parameters['sample_period_ns'], parameters['sample_phase_ns'], previous_acquisition_ns)
    dropped = uniform('dropout', 1).squeeze(-1) < parameters['dropout_probability']
    vectors = {name: torch.tensor(parameters[name], device=values.device, dtype=values.dtype)
               for name in ('bias', 'drift_per_s', 'noise_std', 'quantization_step')}
    elapsed = acquisition_ns.to(values.dtype).unsqueeze(-1) / 1_000_000_000
    noise_uniform = uniform('noise', values.shape[1] * 2)
    noise = torch.sqrt(-2 * torch.log(noise_uniform[:, 0::2])) * torch.cos(2 * math.pi * noise_uniform[:, 1::2]) * vectors['noise_std']
    measurements = values + vectors['bias'] + elapsed * vectors['drift_per_s'] + noise
    step = vectors['quantization_step']
    divisor = torch.where(step > 0, step, torch.ones_like(step))
    measurements = torch.where(step > 0, torch.round(measurements / divisor) * divisor, measurements)
    if not bool(torch.isfinite(measurements).all()):
        raise ValueError('Sensor effects produced nonfinite measurements')
    valid = selected & ~dropped
    return {'values': torch.where(valid.unsqueeze(-1), measurements, torch.zeros_like(measurements)),
            'valid': valid, 'selected': selected, 'dropped': dropped & selected,
            'scheduled_arrival_ns': acquisition_ns + parameters['latency_ns'] + delays,
            'provenance': {'schema': 'g2_sensor_effects_v1', 'source_kind': 'synthetic_proxy', 'settings': sources,
                           'seed': seed, 'effect_seeds': seeds, 'channel_id': channel_id, 'reset_id': reset_id,
                           'previous_acquisition_ns': previous_acquisition_ns,
                           'cadence': 'First available acquisition per phase-aligned interval; no future interpolation',
                           'samples': len(values), 'width': values.shape[1], 'effective_device_batches': 1,
                           'implementation_sha256': digest(__file__), 'torch': torch.__version__, 'cuda': torch.version.cuda,
                           'sensor_calibrated': False, 'native_delivery_measured': False,
                           'qualification': 'SHA-256 keyed acquisition identities; bounded integer jitter and Box-Muller noise; scheduled arrivals are not observed callbacks'}}
