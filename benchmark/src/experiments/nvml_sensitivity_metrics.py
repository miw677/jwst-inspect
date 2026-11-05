"""Describe driver-age sensitivity on retained queries without changing collection history."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import statistics

from native_nvml_activity import evaluate, reading


def _fingerprint(value):
    """Bind complete decoded payloads while the loader retains their original file hashes."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _semantic(value):
    """Compare numerical verdicts across historical explanatory wording changes."""
    if isinstance(value, dict):
        return {key: _semantic(item) for key, item in value.items() if key != 'scope'}
    if isinstance(value, list):
        return [_semantic(item) for item in value]
    return value


def _counter_summary(rows, quantile):
    """Keep query-weighted counter summaries separate from timestamp counts."""
    values = [row['sm_percent'] for row in rows]
    if any(value is None for value in values):
        raise ValueError('Counter summary contains an unavailable native-PID value')
    return {'queries': len(rows), 'sm_median': statistics.median(values) if values else None,
            'sm_quantile': sorted(values)[math.ceil(quantile*len(values))-1] if values else None,
            'quantile': quantile,
            'distinct_timestamps': len({row['driver_timestamp_us'] for row in rows if row['driver_timestamp_us'] is not None}),
            'weighting': 'One weight per actual query; repeated timestamps are not independent trials'}


def _counts(rows, key):
    """Retain every observed status and its query-denominated fraction."""
    counts = dict(sorted(Counter(row[key] for row in rows).items()))
    return {'counts': counts, 'fractions': {name: value/len(rows) for name, value in counts.items()}}


def _records(raw, age_limit, effective=None):
    """Attach original query bounds and complete native counters to diagnostic classifications."""
    result = []
    if effective is not None and len(effective) != len(raw):
        raise ValueError('Selected classification count differs from retained query count')
    for index, row in enumerate(raw):
        value = reading(row, age_limit)
        own = [sample for sample in row['samples'] if sample['pid'] == row['parent_pid']]
        status = value['status'] if effective is None else effective[index]['status']
        result.append({**value, 'status': status, 'driver_status': value['status'],
                       'stream_index': index, 'query_start_ns': row['start_ns'],
                       'native_counters': {key: item for key, item in own[0].items()
                                           if key not in ('pid', 'timeStamp')} if own else None})
    return result


def _timestamp_available(row):
    """Require a successful clock-consistent native-PID response before grouping timestamps."""
    return row['driver_status'] in ('available', 'stale_or_future') and row['driver_timestamp_us'] is not None


def _stale(row, age_limit):
    """Separate positive over-age responses from future timestamps and other errors."""
    return row['driver_status'] == 'stale_or_future' and row['age_s'] > age_limit


def _groups(rows, gap_limit, *, age_limit=None):
    """Split at response changes, missing observations and recorded collector gaps."""
    groups, current = [], []
    for index, row in enumerate(rows):
        eligible = _timestamp_available(row) if age_limit is None else _stale(row, age_limit)
        gap = bool(current) and (row['query_ns']-rows[current[-1]]['query_ns'])/1e9 > gap_limit
        changed = bool(current) and age_limit is None and row['driver_timestamp_us'] != rows[current[-1]]['driver_timestamp_us']
        if current and (not eligible or gap or changed):
            groups.append(current)
            current = []
        if eligible:
            current.append(index)
    if current:
        groups.append(current)
    return groups


def _boundaries(rows, indexes, gap_limit, *, plateau):
    """Report observed brackets and censored edges without inferring a physical stall duration."""
    first, last = indexes[0], indexes[-1]
    result = {'first_query_ns': rows[first]['query_ns'], 'last_query_ns': rows[last]['query_ns'],
              'first_query_start_ns': rows[first]['query_start_ns'],
              'observed_query_span_s': (rows[last]['query_ns']-rows[first]['query_ns'])/1e9}
    for side, edge, neighbor in (('left', first, first-1), ('right', last, last+1)):
        adjacent = rows[neighbor] if 0 <= neighbor < len(rows) else None
        if adjacent is None:
            reason = 'window_edge'
        elif abs(rows[edge]['query_ns']-adjacent['query_ns'])/1e9 > gap_limit:
            reason = 'collector_gap'
        elif (_timestamp_available(adjacent) if plateau else adjacent['driver_status'] == 'available'):
            reason = 'observed_timestamp_change' if plateau else 'observed_fresh_response'
        else:
            reason = 'unavailable_response'
        result[side+'_boundary'] = reason
        result[side+'_censored'] = reason in ('window_edge', 'collector_gap', 'unavailable_response')
        result[side+'_bracket_query_ns'] = None if adjacent is None else adjacent['query_ns']
        result[side+'_bracket_driver_status'] = None if adjacent is None else adjacent['driver_status']
    before, after = result['left_bracket_query_ns'], result['right_bracket_query_ns']
    result['observed_bracket_span_s'] = (after-before)/1e9 if before is not None and after is not None else None
    return result


def _interval_rows(rows, window, index, identity, age_limit, gap_limit):
    """Keep stale episodes and timestamp plateaus local to each original steady window."""
    active = [row for row in rows if window['begin_ns'] <= row['query_ns'] <= window['end_ns']]
    base = {**identity, 'window_index': index, 'role': window['role'],
            'window_begin_ns': window['begin_ns'], 'window_end_ns': window['end_ns']}
    episodes, plateaus = [], []
    for group in _groups(active, gap_limit, age_limit=age_limit):
        values = [active[i] for i in group]
        episodes.append({**base, 'episode_index': len(episodes), 'queries': len(group),
                         **_boundaries(active, group, gap_limit, plateau=False),
                         'first_stream_index': values[0]['stream_index'], 'last_stream_index': values[-1]['stream_index'],
                         'distinct_timestamps': len({row['driver_timestamp_us'] for row in values}),
                         'max_observed_age_s': max(row['age_s'] for row in values),
                         'effective_status_counts': _counts(values, 'status')['counts']})
    for group in _groups(active, gap_limit):
        values = [active[i] for i in group]
        counters = [_fingerprint(row['native_counters']) for row in values]
        plateaus.append({**base, 'plateau_index': len(plateaus), 'queries': len(group),
                         **_boundaries(active, group, gap_limit, plateau=True),
                         'first_stream_index': values[0]['stream_index'], 'last_stream_index': values[-1]['stream_index'],
                         'driver_timestamp_us': values[0]['driver_timestamp_us'], 'repeated_timestamp': len(group) > 1,
                         'distinct_sm_values': len({row['sm_percent'] for row in values}),
                         'sm_counter_changes': sum(a['sm_percent'] != b['sm_percent'] for a, b in zip(values, values[1:])),
                         'distinct_counter_payloads': len(set(counters)),
                         'counter_changes': sum(a != b for a, b in zip(counters, counters[1:])),
                         'max_observed_age_s': max(row['age_s'] for row in values),
                         'stale_queries': sum(_stale(row, age_limit) for row in values),
                         'future_queries': sum(row['age_s'] < 0 for row in values),
                         'driver_status_counts': _counts(values, 'driver_status')['counts'],
                         'effective_status_counts': _counts(values, 'status')['counts']})
    return episodes, plateaus


def _stream_summary(rows, baseline, windows, quantile):
    """Expose changing available subsets beside fixed-count counter summaries."""
    selected = [i for i, row in enumerate(rows) if any(window['begin_ns'] <= row['query_ns'] <= window['end_ns'] for window in windows)]
    active = [rows[i] for i in selected]
    available = [row for row in active if row['status'] == 'available']
    fixed = [rows[i] for i in selected if baseline[i]['status'] == 'available']
    returned = [row for row in active if _timestamp_available(row)]
    return {'queries': len(active), 'available': len(available),
            'available_fraction': len(available)/len(active) if active else None,
            'statuses': _counts(active, 'status'), 'driver_statuses': _counts(active, 'driver_status'),
            'lifecycle_queries': len(rows), 'lifecycle_statuses': _counts(rows, 'status'),
            'lifecycle_driver_statuses': _counts(rows, 'driver_status'),
            'lifecycle_future_queries': sum(row['driver_status'] == 'stale_or_future' and row['age_s'] < 0 for row in rows),
            'future_queries': sum(row['driver_status'] == 'stale_or_future' and row['age_s'] < 0 for row in active),
            'distinct_timestamps': len({row['driver_timestamp_us'] for row in active if row['driver_timestamp_us'] is not None}),
            'candidate_available': _counter_summary(available, quantile),
            'fixed_baseline_available': _counter_summary(fixed, quantile),
            'fixed_successful_native_responses': _counter_summary(returned, quantile),
            'scope': 'Original steady-window query endpoints; counters are query-weighted, not timestamp-weighted or independent observations'}


def analyze(case_data, age_limit_s, *, quantile):
    """Vary driver age alone on actual retained queries while preserving recorded retry decisions."""
    if not math.isfinite(age_limit_s) or age_limit_s <= 0 or not math.isfinite(quantile) or not 0 < quantile <= 1:
        raise ValueError('Driver-age sensitivity requires a positive age and a valid quantile')
    fields = ('rows', 'raw_attempts', 'policy', 'windows', 'original')
    before = {key: _fingerprint(case_data[key]) for key in fields}
    rows, original, windows = case_data['rows'], case_data['original'], case_data['windows']
    policy, candidate = deepcopy(case_data['policy']), deepcopy(case_data['policy'])
    candidate['driver_age_limit_s'] = age_limit_s
    candidate['sources']['driver_age_limit_s'] = 'Retained-query driver-age sensitivity; diagnostic only'
    baseline = evaluate(rows, policy, case_data['minimum'], windows=windows, retry=original['retry'])
    evaluated = evaluate(rows, candidate, case_data['minimum'], windows=windows, retry=original['retry'])
    checks = {'collector_policy_unchanged': all(candidate[key] == policy[key] for key in policy if key not in ('sources', 'driver_age_limit_s')),
              'recorded_collector_verdict_unchanged': evaluated['collector_coverage'] == baseline['collector_coverage'],
              'recorded_collector_phases_unchanged': all(a['collector_coverage'] == b['collector_coverage'] for a, b in zip(evaluated['phases'], baseline['phases'], strict=True)),
              'original_readings_reproduced': baseline['readings'] == original['readings'],
              'original_available_values_reproduced': baseline['values'] == original['values'],
              'original_combined_verdict_reproduced': baseline['qualified'] == original['qualified'],
              'original_phase_verdicts_reproduced': all(a['qualified'] == b['qualified'] and ('collector_coverage' not in b or _semantic(a['collector_coverage']) == _semantic(b['collector_coverage'])) for a, b in zip(baseline['phases'], original['phases'], strict=True)),
              'retry_records_unchanged': evaluated['retry'] == original['retry'],
              'selected_payload_values_unchanged': all({k: v for k, v in a.items() if k != 'status'} == {k: v for k, v in b.items() if k != 'status'} for a, b in zip(evaluated['readings'], baseline['readings'], strict=True))}
    if 'collector_coverage' in original:
        checks['original_collector_verdict_reproduced'] = _semantic(baseline['collector_coverage']) == _semantic(original['collector_coverage'])
    raw = [item['query'] for item in case_data['raw_attempts']]
    streams = {'selected': (_records(rows, age_limit_s, evaluated['readings']), _records(rows, policy['driver_age_limit_s'], baseline['readings'])),
               'raw': (_records(raw, age_limit_s), _records(raw, policy['driver_age_limit_s']))}
    episodes, plateaus, summaries = [], [], {}
    for stream, (values, fixed) in streams.items():
        summaries[stream] = _stream_summary(values, fixed, windows, quantile)
        original_summary = _stream_summary(fixed, fixed, windows, quantile)
        unchanged = ('driver_error', 'process_absent', 'clock_discontinuity')
        checks[stream+'_non_age_errors_unchanged'] = all(summaries[stream]['lifecycle_driver_statuses']['counts'].get(status, 0) == original_summary['lifecycle_driver_statuses']['counts'].get(status, 0) for status in unchanged)
        checks[stream+'_future_queries_unchanged'] = summaries[stream]['lifecycle_future_queries'] == original_summary['lifecycle_future_queries']
        checks[stream+'_fixed_counter_summaries_unchanged'] = all(summaries[stream][key] == original_summary[key] for key in ('fixed_baseline_available', 'fixed_successful_native_responses'))
        for index, window in enumerate(windows):
            active = [row for row in values if window['begin_ns'] <= row['query_ns'] <= window['end_ns']]
            original_active = [row for row in fixed if window['begin_ns'] <= row['query_ns'] <= window['end_ns']]
            checks[f'{stream}_window_{index}_timestamp_groups_unchanged'] = _groups(active, policy['collector_gap_limit_s']) == _groups(original_active, policy['collector_gap_limit_s'])
            identity = {'case': case_data['case'], 'job': case_data['job'], 'age_limit_s': age_limit_s, 'stream': stream}
            episode_rows, plateau_rows = _interval_rows(values, window, index, identity, age_limit_s, policy['collector_gap_limit_s'])
            episodes.extend(episode_rows)
            plateaus.extend(plateau_rows)
    checks['input_payloads_unchanged'] = before == {key: _fingerprint(case_data[key]) for key in fields}
    if not all(checks.values()):
        raise ValueError(f'NVML sensitivity changed fixed evidence or failed original parity: {checks}')
    summary = {'schema': 'g2_nvml_driver_age_sensitivity_v1', 'case': case_data['case'], 'job': case_data['job'],
               'counter_quantile': quantile, 'age_limit_s': age_limit_s, 'original_age_limit_s': policy['driver_age_limit_s'],
               'collector_gap_limit_s': policy['collector_gap_limit_s'], 'retry_budget_s': policy['retry_budget_s'],
               'collector_qualified': evaluated['collector_coverage']['qualified'],
               'driver_qualified': evaluated['driver_freshness']['qualified'],
               'combined_diagnostic_qualified': evaluated['qualified'], 'original_qualified': original['qualified'],
               'streams': summaries, 'input_payload_sha256': before,
               'phases': [{**window, 'collector_coverage': phase['collector_coverage'], 'driver_freshness': phase['driver_freshness']}
                          for window, phase in zip(windows, evaluated['phases'], strict=True)],
               'episodes_definition': 'Consecutive positive over-age driver responses within one original steady window; split on any fresh/future/error/absent response or an inter-query gap above the recorded collector limit. Window edges, query gaps and unavailable boundary responses censor the observed episode.',
               'plateaus_definition': 'Consecutive successful clock-consistent native-PID responses carrying the same driver timestamp within one steady window and collector-gap bound; include singleton groups and report repeated groups separately. Counter changes within a timestamp remain explicit.',
               'qualification': 'Diagnostic classifications on actual query and selection schedules only; no alternate retry schedule, physical stall duration, independent-trial claim or retroactive acceptance.'}
    for stream, values in summaries.items():
        for key in ('queries', 'available', 'available_fraction', 'distinct_timestamps'):
            summary[stream+'_'+key] = values[key]
        for key in ('sm_median', 'sm_quantile'):
            summary[stream+'_'+key] = values['candidate_available'][key]
        summary[stream+'_stale_episodes'] = sum(row['stream'] == stream for row in episodes)
        summary[stream+'_repeated_timestamp_plateaus'] = sum(row['stream'] == stream and row['repeated_timestamp'] for row in plateaus)
    return {'summary': summary, 'episodes': episodes, 'plateaus': plateaus, 'checks': checks}
