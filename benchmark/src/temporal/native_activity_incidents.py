"""Explain retained driver freshness failures without altering admission or captures."""
import bisect
import csv
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    """Hash immutable evidence bytes."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def investigate(native, audit_path, output):
    """Bind every stale incident to raw queries, pmon and native capture phases."""
    native, audit_path, output = Path(native), Path(audit_path), Path(output)
    if output.exists():
        raise ValueError('Incident output must be new')
    audit = json.loads(audit_path.read_text())
    nvml = audit['nvml_measurement']
    raw_path = native/'process-activity/nvml.jsonl'
    pmon_path = native/'process-activity/samples.jsonl'
    receipt_path = native/'process-activity/receipt.json'
    receipt = json.loads(receipt_path.read_text())
    if digest(raw_path) != nvml['source']['sha256'] or digest(raw_path) != receipt['nvml_sha256'] or digest(pmon_path) != receipt['samples_sha256']:
        raise ValueError('Incident source checksums differ')
    raw = [json.loads(line) for line in raw_path.read_text().splitlines()]
    pmon = [json.loads(line) for line in pmon_path.read_text().splitlines()]
    if len(raw) != len(pmon) or len(raw) != receipt['samples']:
        raise ValueError('Collector census differs')
    neighbors = int(os.environ.get('G2_ACTIVITY_INCIDENT_NEIGHBORS', '2'))
    if neighbors < 1:
        raise ValueError('Incident review needs adjacent queries')
    indexed = {row['end_ns']:i for i,row in enumerate(raw)}
    if len(indexed) != len(raw):
        raise ValueError('Duplicate query identity')
    incidents = []
    for reading in nvml['active']:
        if reading['status'] == 'available':
            continue
        i = indexed[reading['query_ns']]
        window = next(w for w in nvml['phases'] if w['begin_ns'] <= reading['query_ns'] <= w['end_ns'])
        samples = []
        for index in range(max(0, i-neighbors), min(len(raw), i+neighbors+1)):
            query = raw[index]
            own = [s for s in query['samples'] if s['pid'] == receipt['parent_pid']]
            if len(own) != 1:
                raise ValueError('Incident neighbor lacks unique native process')
            sample = own[0]
            samples.append({'index':index, 'query_ns':query['end_ns'], 'query_duration_s':(query['end_ns']-query['start_ns'])/1e9,
                'clock_delta_error_ns':abs((query['wall_end_ns']-query['wall_ns'])-(query['end_ns']-query['start_ns'])),
                'driver_timestamp_us':sample['timeStamp'], 'driver_age_s':(query['wall_end_ns']//1000-sample['timeStamp'])/1e6,
                'sm_percent':sample['smUtil'], 'returncode':query['returncode'], 'call_statuses':query['call_statuses'],
                'pmon_status':pmon[index]['status'], 'pmon_sm_percent':pmon[index]['sm_percent']})
        current, previous = samples[i-max(0,i-neighbors)], samples[i-max(0,i-neighbors)-1] if i else None
        incidents.append({'index':i, 'role':window['role'], 'status':reading['status'], 'age_s':reading['age_s'],
            'query_ns':reading['query_ns'], 'query_duration_s':current['query_duration_s'], 'returncode':current['returncode'],
            'driver_timestamp_delta_us':current['driver_timestamp_us']-previous['driver_timestamp_us'] if previous else None,
            'changed_value_without_new_timestamp':previous is not None and current['driver_timestamp_us']<=previous['driver_timestamp_us'] and current['sm_percent']!=previous['sm_percent'],
            'pmon_status':current['pmon_status'], 'pmon_sm_percent':current['pmon_sm_percent'], 'neighbors':samples, 'capture_spans':[]})
    traces = {}
    for role, expected in audit['timing_sources'].items():
        path = native/role/'stage-timing/spans.jsonl'
        if digest(path) != expected['trace_sha256']:
            raise ValueError('Timing source changed')
        traces[str(path)] = digest(path)
        selected = sorted((r for r in incidents if r['role']==role), key=lambda r:r['query_ns'])
        times = [r['query_ns'] for r in selected]
        if not times:
            continue
        with path.open() as stream:
            for line in stream:
                span = json.loads(line)
                for index in range(bisect.bisect_left(times,span['start_ns']),bisect.bisect_right(times,span['end_ns'])):
                    selected[index]['capture_spans'].append({k:span[k] for k in ('stage','step','start_ns','end_ns') if k in span})
    output.mkdir(parents=True)
    report = {'schema':'g2_native_activity_incidents_v1', 'implementation_sha256':digest(__file__),
        'sources':{str(p):digest(p) for p in (audit_path,raw_path,pmon_path,receipt_path)}, 'timing_sources':traces,
        'native_job':receipt['job'], 'native_pid':receipt['parent_pid'], 'uuid':receipt['uuid'],
        'age_limit_s':nvml['age_limit_s'], 'incidents':incidents, 'strict_qualification':nvml['qualified'],
        'historical_repair_possible':False, 'qualification':'Raw diagnosis only; timestamp freshness cannot be reconstructed from utilization values or neighboring reads. No samples are dropped, relabeled or replaced.'}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    fields=('index','role','status','age_s','query_duration_s','returncode','driver_timestamp_delta_us','changed_value_without_new_timestamp','pmon_status','pmon_sm_percent')
    with (output/'incidents.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows({k:r[k] for k in fields} for r in incidents)
    print(f'Incident review job={receipt["job"]} incidents={len(incidents)} limit_s={nvml["age_limit_s"]} strict_qualification={nvml["qualified"]} output={output}',flush=True)
    return report
