"""Resolve the retained V1 image criteria without accepting a failed capture."""
import math
import os
from check_image_quality import MIN_SUBJECT_COVERAGE, MIN_SUBJECT_NONBLACK, MIN_SUBJECT_MEDIAN_LUMA, MAX_SUBJECT_CLIPPED


POLICY_VERSION = 'g2-03-retained-v1'
POLICY_STATUS = 'retained_v1_reject_failures'


def retained_limits():
    """Return approved limits independently of the process environment."""
    return {'min_subject_coverage': MIN_SUBJECT_COVERAGE, 'min_subject_nonblack': MIN_SUBJECT_NONBLACK, 'min_subject_median_luma': MIN_SUBJECT_MEDIAN_LUMA, 'max_subject_clipped': MAX_SUBJECT_CLIPPED}


def quality_limits():
    """Require explicit retained-policy selection and reject threshold relaxation."""
    selected = os.environ.get('G2_03_QUALITY_POLICY')
    if selected != POLICY_VERSION:
        raise ValueError(f'Batch policy detected={selected!r} required={POLICY_VERSION!r}; select G2_03_QUALITY_POLICY explicitly')
    limits = {
        'min_subject_coverage': float(os.environ.get('G2_03_CONTENT_FLOOR', '0.005')),
        'min_subject_nonblack': float(os.environ.get('G2_03_SUBJECT_NONBLACK', '0.80')),
        'min_subject_median_luma': float(os.environ.get('G2_03_SUBJECT_MEDIAN', '16')),
        'max_subject_clipped': float(os.environ.get('G2_03_SUBJECT_WHITE', '0.02')),
    }
    for name, value in limits.items():
        ceiling = 255 if name == 'min_subject_median_luma' else 1
        if not math.isfinite(value) or not 0 <= value <= ceiling:
            raise ValueError(f'{name}: detected={value} expected finite value in [0, {ceiling}]')
    retained = retained_limits()
    if limits != retained:
        raise ValueError(f'Retained V1 policy requires unchanged criteria: detected={limits} required={retained}; use a separately reviewed policy for changed thresholds')
    return limits
