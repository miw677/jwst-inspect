"""Measure real fresh-read recovery without changing production admission."""
import csv
import json
import math
import os
from pathlib import Path
import time
from native_nvml_activity import Reader, steady_windows
from native_process_activity import digest


def classify(row, pid, limit):
    """Keep errors, missing processes and timestamp failures explicit."""
    own = [s for s in row['samples'] if s['pid']==pid]
    age = (row['wall_end_ns']/1000-own[0]['timeStamp'])/1e6 if len(own)==1 else None
    clock_error = abs((row['wall_end_ns']-row['wall_ns'])-(row['end_ns']-row['start_ns']))
    status = ('api_error' if row['returncode'] else 'process_absent' if not own else 'ambiguous_pid' if len(own)!=1 else
              'clock_discontinuity' if clock_error>row['end_ns']-row['start_ns'] else 'stale_or_future' if not 0<=age<=limit else 'available')
    return {'status':status,'age_s':age}


def collect(native, output):
    """Preserve every actual attempt while bounding bursts by existing coverage limits."""
    native,output = Path(native),Path(output)
    config_path = Path(os.environ['G2_FRESH_CONFIG'])
    config = json.loads(config_path.read_text())
    for p,h in config['sources'].items():
        if digest(p)!=h:raise ValueError('Fresh-read measurement source changed')
    cadence,interval,limit = (config[k]['value'] for k in ('cadence_s','retry_interval_s','age_limit_s'))
    if not all(math.isfinite(v) and v>0 for v in (cadence,interval,limit)) or interval>=cadence or cadence>=limit:
        raise ValueError('Fresh-read cadence must fit the existing gap budget')
    identity_path=native/'process-activity/identity.json'
    done=Path(os.environ['G2_API_NATIVE_DONE'])
    print(f'Fresh-read observer waiting native={native} cadence_s={cadence} retry_interval_s={interval} limit_s={limit}',flush=True)
    while not identity_path.exists():
        if done.exists():raise RuntimeError('Native exited before sampler identity')
        time.sleep(cadence)
    identity=json.loads(identity_path.read_text())
    if identity['job']!=os.environ['SLURM_JOB_ID']:raise ValueError('Fresh-read job identity differs')
    output.mkdir()
    reader=Reader(identity['uuid'],identity['parent_pid'])
    setup={'job':identity['job'],'native_identity':identity,'config':config,'config_sha256':digest(config_path),'implementation_sha256':digest(__file__),
           'reader_sha256':digest(Path(__file__).resolve().parents[1]/'temporal/native_nvml_activity.py'),'versions':reader.versions}
    (output/'identity.json').write_text(json.dumps(setup,indent=2)+'\n')
    count,last,failure=0,None,None
    try:
        with (output/'cycles.jsonl').open('x') as stream:
            while True:
                started=time.monotonic_ns()
                raw=reader.read()
                first={**raw,**classify(raw,identity['parent_pid'],limit)}
                event={'index':count,'previous_fresh_ns':last,'attempts':[first]}
                deadline=(last if last is not None else first['end_ns'])+int(limit*1e9)
                while event['attempts'][-1]['status']=='stale_or_future' and time.monotonic_ns()+int(interval*1e9)<deadline:
                    if (native/'process-activity/receipt.json').exists() or done.exists():break
                    time.sleep(interval)
                    raw=reader.read()
                    event['attempts'].append({**raw,**classify(raw,identity['parent_pid'],limit)})
                final=event['attempts'][-1]
                if final['status']=='available':last=final['end_ns']
                event.update(deadline_ns=deadline,recovered=first['status']=='stale_or_future' and final['status']=='available' and final['end_ns']<=deadline)
                stream.write(json.dumps(event)+'\n');stream.flush();count+=1
                print(f'Fresh-read cycle={count} first={first["status"]} attempts={len(event["attempts"])} recovered={event["recovered"]}',flush=True)
                if (native/'process-activity/receipt.json').exists():break
                if done.exists():raise RuntimeError('Native exited without sampler receipt')
                time.sleep(max(0,cadence-(time.monotonic_ns()-started)/1e9))
    except BaseException as error:
        failure={'type':type(error).__name__,'message':str(error)}
        raise
    finally:
        try:reader.close()
        except BaseException as error:
            failure={'type':type(error).__name__,'message':str(error),'phase':'shutdown','collection_failure':failure}
            raise
        finally:(output/'receipt.json').write_text(json.dumps({**setup,'cycles':count,'failure':failure,'cycles_sha256':digest(output/'cycles.jsonl')},indent=2)+'\n')


def assess(native, output):
    """Report real recovery latency and gaps without granting scientific acceptance."""
    native,output=Path(native),Path(output)
    receipt=json.loads((output/'receipt.json').read_text())
    if receipt['failure'] or receipt['implementation_sha256']!=digest(__file__) or receipt['cycles_sha256']!=digest(output/'cycles.jsonl'):
        raise ValueError('Fresh-read evidence failed or changed')
    cycles=[json.loads(line) for line in (output/'cycles.jsonl').read_text().splitlines()]
    if len(cycles)!=receipt['cycles']:raise ValueError('Fresh-read cycle census differs')
    paths=list(native.glob('*/factorial-activity/spans.jsonl'))
    spans=[{**json.loads(line),'role':p.parent.parent.name} for p in paths for line in p.read_text().splitlines()]
    windows=steady_windows(spans,float(os.environ.get('GPU_PREFLIGHT_WARMUP_S','60')))
    if not windows or any(w['begin_ns']>=w['end_ns'] for w in windows):raise ValueError('Missing steady native windows')
    active=lambda ns:any(w['begin_ns']<=ns<=w['end_ns'] for w in windows)
    events=[]
    for cycle in cycles:
        first,last=cycle['attempts'][0],cycle['attempts'][-1]
        if active(first['end_ns']) and first['status']=='stale_or_future':
            events.append({'index':cycle['index'],'first_age_s':first['age_s'],'attempts':len(cycle['attempts']),'recovered':cycle['recovered'],
                'last_status':last['status'],'last_age_s':last['age_s'],'elapsed_s':(last['end_ns']-first['end_ns'])/1e9,
                'gap_from_previous_s':None if cycle['previous_fresh_ns'] is None else (last['end_ns']-cycle['previous_fresh_ns'])/1e9})
    phases=[]
    for w in windows:
        fresh=[c['attempts'][-1]['end_ns'] for c in cycles if c['attempts'][-1]['status']=='available' and w['begin_ns']<=c['attempts'][-1]['end_ns']<=w['end_ns']]
        gap=max([fresh[0]-w['begin_ns'],w['end_ns']-fresh[-1],*(b-a for a,b in zip(fresh,fresh[1:]))])/1e9 if fresh else None
        phases.append({'role':w['role'],'fresh_queries':len(fresh),'candidate_max_gap_s':gap})
    report={'schema':'g2_native_fresh_read_v1','job':receipt['job'],'cycles':len(cycles),'steady_stale_events':len(events),'recovered_events':sum(e['recovered'] for e in events),'events':events,'phases':phases,
        'receipt_sha256':digest(output/'receipt.json'),'callback_sources':{str(p):digest(p) for p in paths},'production_sampler_changed':False,'admission_changed':False,'full_flight_accepted':False}
    temporary=output/'report.tmp';temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(output/'report.json')
    with (output/'events.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['index','first_age_s','attempts','recovered','last_status','last_age_s','elapsed_s','gap_from_previous_s'])
        writer.writeheader();writer.writerows(events)
    print(f'Fresh-read findings={report}',flush=True)
    return report
