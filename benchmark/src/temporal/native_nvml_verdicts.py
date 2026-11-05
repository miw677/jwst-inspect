"""Separate collector coverage from driver-response validity without changing admission."""
from collections import Counter
import math


def classify(readings, driver_readings, windows, *, collector_gap_limit_s, driver_age_limit_s, minimum, retry=None):
    """Classify already verified selected queries and their original driver responses."""
    if not all(math.isfinite(value) and value > 0 for value in (collector_gap_limit_s, driver_age_limit_s)) or minimum < 2:
        raise ValueError('Invalid independent NVML verdict limits')
    if len(readings) != len(driver_readings):
        raise ValueError('Selected and driver NVML reading censuses differ')
    for selected, driver in zip(readings, driver_readings, strict=True):
        if ({key:value for key,value in selected.items() if key != 'status'} !=
                {key:value for key,value in driver.items() if key != 'status'}):
            raise ValueError('Independent NVML verdicts require the same selected driver responses')
        if selected['status'] not in (driver['status'], 'retry_deadline_exceeded'):
            raise ValueError('Selected NVML status has an unknown collector override')
        if driver['status'] == 'retry_deadline_exceeded':
            raise ValueError('Driver verdict requires the original response before collector override')
        if driver['status'] == 'available' and not 0 <= driver['age_s'] <= driver_age_limit_s:
            raise ValueError('Driver response classification differs from its recorded age limit')
    phases = []
    for window in windows:
        low, high = window['begin_ns'], window['end_ns']
        active = [row for row in readings if low <= row['query_ns'] <= high]
        driver_active = [row for row in driver_readings if low <= row['query_ns'] <= high]
        gap = max([active[0]['query_ns']-low, high-active[-1]['query_ns'],
                   *(b['query_ns']-a['query_ns'] for a,b in zip(active, active[1:]))])/1e9 if active else None
        boundary = [] if retry is None else [cycle for cycle in retry['cycles']
            if low <= cycle['first_query_ns'] <= high < cycle['query_ns']]
        exceeded = sum(row['status'] == 'retry_deadline_exceeded' for row in active)
        statuses = dict(sorted(Counter(row['status'] for row in driver_active).items()))
        available = statuses.get('available', 0)
        collector = {'qualified':not boundary and not exceeded and high > low and len(active) >= minimum and gap <= collector_gap_limit_s,
            'queries':len(active), 'minimum_queries':minimum, 'positive_window':high > low,
            'boundary_unresolved':len(boundary), 'retry_deadline_exceeded':exceeded,
            'max_gap_s':gap, 'gap_limit_s':collector_gap_limit_s}
        driver = {'qualified':bool(driver_active) and available == len(driver_active),
            'queries':len(driver_active), 'available':available, 'unavailable':len(driver_active)-available,
            'statuses':statuses, 'age_limit_s':driver_age_limit_s,
            'max_observed_age_s':max((row['age_s'] for row in driver_active if row['age_s'] is not None), default=None)}
        phases.append({**window, 'collector_coverage':collector, 'driver_freshness':driver})
    return {'schema':'g2_nvml_independent_verdicts_v1', 'phases':phases,
        'collector_coverage':{'qualified':bool(phases) and all(phase['collector_coverage']['qualified'] for phase in phases),
            'gap_limit_s':collector_gap_limit_s, 'minimum_queries':minimum,
            'scope':'Selected query coverage, unresolved boundary retries and retry completion deadlines'},
        'driver_freshness':{'qualified':bool(phases) and all(phase['driver_freshness']['qualified'] for phase in phases),
            'age_limit_s':driver_age_limit_s,
            'scope':'Every selected response must have a valid native-PID counter, successful driver status, consistent clocks and fresh nonfuture timestamp'}}
