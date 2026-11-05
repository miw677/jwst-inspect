"""Apply and validate an explicitly synthetic range-error model on real render returns."""
import os
from statistics import NormalDist


def knob(name, default):
    return os.environ.get('G2_03_' + name, str(default))


def preset():
    """Declare the configurable engineering proxy without claiming hardware calibration."""
    return {'source_kind': 'synthetic_proxy', 'intended_use': 'sensor software residual and missing-return validation', 'units': 'metre', 'depth_convention': 'radial_range', 'sigma_m': float(knob('NOISE_SIGMA_M', 0.01)), 'bias_m': float(knob('NOISE_BIAS_M', 0)), 'dropout_probability': float(knob('DROPOUT_PROBABILITY', 0.05)), 'minimum_range_m': float(knob('MIN_RANGE_M', 0.1)), 'maximum_range_m': float(knob('MAX_RANGE_M', 100)), 'seed': int(knob('SEED', 50)), 'confidence': float(knob('NOISE_CONFIDENCE', 0.99)), 'rationale': 'Configured Gaussian and Bernoulli engineering proxy; not a calibrated or certified flight instrument'}


def measure(clean_range, foreground, config):
    """Add independent Gaussian errors and missing returns on the allocated GPU."""
    import cupy as cp
    if config['sigma_m'] <= 0 or not 0 < config['dropout_probability'] < 1 or not 0 < config['confidence'] < 1:
        raise ValueError('Noise scale, dropout probability and confidence must define nondegenerate distributions')
    rng = cp.random.RandomState(config['seed'])
    eligible = foreground & cp.isfinite(clean_range) & (clean_range >= config['minimum_range_m']) & (clean_range <= config['maximum_range_m'])
    dropped = rng.random_sample(clean_range.shape) < config['dropout_probability']
    residual = rng.normal(config['bias_m'], config['sigma_m'], clean_range.shape)
    valid = eligible & ~dropped
    observed = cp.where(valid, clean_range.astype(cp.float64) + residual, cp.nan)
    return observed, valid, eligible


def validate(clean_range, observed, valid, eligible, config):
    """Check residual mean, variance, CDF and return coverage with simultaneous bounds."""
    import cupy as cp
    import math
    n, total = int(valid.sum().item()), int(eligible.sum().item())
    if n < 2 or total < 2:
        raise ValueError('Insufficient valid returns for residual validation')
    if bool((cp.isfinite(observed) != valid).any().item()) or bool((valid & ~eligible).any().item()):
        raise ValueError('Invalid or ineligible returns must remain unavailable')
    residual = (observed[valid] - clean_range[valid] - config['bias_m']) / config['sigma_m']
    # A Bonferroni allocation covers mean, variance, CDF and dropout simultaneously.
    alpha = (1 - config['confidence']) / 4
    z = NormalDist().inv_cdf(1 - alpha / 2)
    mean_bound = z / math.sqrt(n)
    x = math.log(2 / alpha)
    variance_bounds = (max(0, 1 - 2 * math.sqrt(x / (n - 1))), 1 + 2 * math.sqrt(x / (n - 1)) + 2 * x / (n - 1))
    ordered = cp.sort(residual)
    from cupyx.scipy.special import ndtr
    cdf = ndtr(ordered)
    indices = cp.arange(1, n + 1, dtype=cp.float64)
    ks = float(cp.maximum(cp.max(indices / n - cdf), cp.max(cdf - (indices - 1) / n)).item())
    cdf_bound = math.sqrt(math.log(2 / alpha) / (2 * n))
    dropout = 1 - n / total
    dropout_bound = math.sqrt(math.log(2 / alpha) / (2 * total))
    mean, variance = float(residual.mean().item()), float(residual.var(ddof=1).item())
    checks = {'standardized_mean': abs(mean) <= mean_bound, 'standardized_variance': variance_bounds[0] <= variance <= variance_bounds[1], 'gaussian_cdf': ks <= cdf_bound, 'dropout_coverage': abs(dropout - config['dropout_probability']) <= dropout_bound}
    return {'status': 'pass' if all(checks.values()) else 'fail', 'checks': checks, 'valid_count': n, 'eligible_count': total, 'standardized_mean': mean, 'standardized_variance': variance, 'gaussian_cdf_distance': ks, 'dropout_fraction': dropout, 'bounds': {'mean_abs': mean_bound, 'variance': variance_bounds, 'cdf': cdf_bound, 'dropout_abs': dropout_bound}, 'confidence': config['confidence'], 'method': 'Normal mean, Laurent-Massart chi-square variance, DKW CDF and Hoeffding dropout; Bonferroni family-wise coverage', 'preset': config}
