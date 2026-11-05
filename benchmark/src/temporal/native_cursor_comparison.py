"""Compare NVML cursor modes without changing the native production sampler."""
import ctypes as c
import json
import math
import os
from pathlib import Path
import statistics
import time
from native_nvml_activity import Reader, Sample, steady_windows
from native_process_activity import digest


def query(reader, cursor):
    """Retain the driver response and every API status for the requested cursor."""
    start, wall = time.monotonic_ns(), time.time_ns()
    count = c.c_uint()
    status = reader.query(reader.handle, None, c.byref(count), cursor)
    calls, samples = [status], []
    retries = int(os.environ.get('G2_NVML_BUFFER_RETRIES', '3'))
    if retries < 1:
        raise ValueError('Buffer retries must be positive')
    for _ in range(retries):
        if status != 7:
            break
        buffer = (Sample*count.value)()
        status = reader.query(reader.handle, buffer, c.byref(count), cursor)
        calls.append(status)
        if status == 0:
            samples = [{key:int(getattr(row,key)) for key,_ in Sample._fields_} for row in buffer[:count.value]]
    return {'start_ns':start,'end_ns':time.monotonic_ns(),'wall_ns':wall,'wall_end_ns':time.time_ns(),
        'cursor_us':cursor,'returncode':status,'call_statuses':calls,'samples':samples}


def collect(native, output):
    """Observe both modes in alternating order until the native sampler closes."""
    native, output = Path(native), Path(output)
    cadence = float(os.environ.get('G2_CURSOR_SAMPLE_S','1'))
    if not math.isfinite(cadence) or cadence <= 0:
        raise ValueError('Cursor cadence must be positive')
    identity_path = native/'process-activity/identity.json'
    print(f'Cursor comparison waiting native={native} cadence_s={cadence}',flush=True)
    while not identity_path.exists():
        if (native.parent/'native-exit.json').exists():
            raise RuntimeError('Native exited before sampling identity')
        time.sleep(cadence)
    identity = json.loads(identity_path.read_text())
    output.mkdir()
    cursor, count, failure = 0, 0, None
    reader = Reader(identity['uuid'],identity['parent_pid'])
    setup = {'job':os.environ['SLURM_JOB_ID'],'native_identity':identity,'cadence_s':cadence,'versions':reader.versions,
        'implementation_sha256':digest(__file__),'reader_sha256':digest(Path(__file__).with_name('native_nvml_activity.py'))}
    (output/'identity.json').write_text(json.dumps(setup,indent=2)+'\n')
    try:
        with (output/'queries.jsonl').open('x') as stream:
            while True:
                order = ('zero','advancing') if count%2 == 0 else ('advancing','zero')
                pair = {'index':count,'order':order,'cursor_before_us':cursor,'modes':{}}
                for mode in order:
                    row = query(reader,0 if mode=='zero' else cursor)
                    pair['modes'][mode] = row
                    if mode=='advancing' and row['returncode']==0:
                        own = [s['timeStamp'] for s in row['samples'] if s['pid']==identity['parent_pid']]
                        cursor = max([cursor,*own])
                pair['cursor_after_us'] = cursor
                stream.write(json.dumps(pair)+'\n');stream.flush();count+=1
                print(f'Cursor pair={count} zero_status={pair["modes"]["zero"]["returncode"]} advancing_status={pair["modes"]["advancing"]["returncode"]} cursor_us={cursor}',flush=True)
                if (native/'process-activity/receipt.json').exists():
                    break
                if (native.parent/'native-exit.json').exists():
                    raise RuntimeError('Native exited without sampler completion')
                time.sleep(cadence)
    except BaseException as error:
        failure = {'type':type(error).__name__,'message':str(error)}
        raise
    finally:
        reader.close()
        (output/'receipt.json').write_text(json.dumps({**setup,'pairs':count,'failure':failure,'queries_sha256':digest(output/'queries.jsonl')},indent=2)+'\n')
    return output


def assess(native, output):
    """Compare freshness and coverage without substituting absent cursor samples."""
    native, output = Path(native), Path(output)
    receipt = json.loads((output/'receipt.json').read_text())
    if receipt['failure'] or receipt['queries_sha256']!=digest(output/'queries.jsonl') or receipt['implementation_sha256']!=digest(__file__):
        raise ValueError('Cursor collection failed or changed')
    pairs = [json.loads(line) for line in (output/'queries.jsonl').read_text().splitlines()]
    assert len(pairs)==receipt['pairs']
    spans = [{**json.loads(line),'role':p.parent.parent.name} for p in native.glob('*/stage-timing/spans.jsonl') for line in p.read_text().splitlines()]
    warmup = float(os.environ.get('GPU_PREFLIGHT_WARMUP_S','60'))
    windows = steady_windows(spans,warmup)
    limit = receipt['cadence_s']*float(os.environ.get('G2_ACTIVITY_MAX_GAP_CADENCES','2'))
    pid = receipt['native_identity']['parent_pid']
    result = {}
    for mode in ('zero','advancing'):
        selected = [p['modes'][mode] for p in pairs if any(w['begin_ns']<=p['modes'][mode]['end_ns']<=w['end_ns'] for w in windows)]
        readings = []
        for row in selected:
            own = [s for s in row['samples'] if s['pid']==pid]
            age = (row['wall_end_ns']//1000-own[0]['timeStamp'])/1e6 if len(own)==1 else None
            status = 'api_error' if row['returncode'] else 'process_absent' if len(own)!=1 else 'stale_or_future' if not 0<=age<=limit else 'available'
            readings.append({'query_ns':row['end_ns'],'status':status,'returncode':row['returncode'],'age_s':age,
                'query_s':(row['end_ns']-row['start_ns'])/1e9,'sm_percent':own[0]['smUtil'] if len(own)==1 else None,
                'cursor_contract_violation':bool(own and row['cursor_us'] and own[0]['timeStamp']<=row['cursor_us'])})
        gaps=[]
        for window in windows:
            times=[r['query_ns'] for r in readings if window['begin_ns']<=r['query_ns']<=window['end_ns']]
            if not times:raise ValueError('Comparison missed a steady native arm')
            gaps.extend([times[0]-window['begin_ns'],window['end_ns']-times[-1],*(b-a for a,b in zip(times,times[1:]))])
        result[mode]={'steady_queries':len(readings),'available':sum(r['status']=='available' for r in readings),
            'stale':sum(r['status']=='stale_or_future' for r in readings),'api_statuses':{str(code):sum(r['returncode']==code for r in readings) for code in sorted({r['returncode'] for r in readings})},
            'cursor_contract_violations':sum(r['cursor_contract_violation'] for r in readings),'max_gap_s':max(gaps)/1e9,
            'median_query_s':statistics.median(r['query_s'] for r in readings),'max_age_s':max((r['age_s'] for r in readings if r['age_s'] is not None),default=None),'readings':readings}
    report={'schema':'g2_native_cursor_comparison_v1','job':receipt['job'],'pairs':len(pairs),'age_limit_s':limit,'windows':windows,'modes':result,
        'queries_sha256':receipt['queries_sha256'],'implementation_sha256':digest(__file__),'production_sampler_changed':False,
        'qualification':'Bounded same-process comparison with alternating query order. Missing/NOT_FOUND results remain missing; no replayed values or historical timestamp repair. Rare long-run failures may not recur.'}
    (output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Cursor comparison modes={ {k:{a:b for a,b in v.items() if a!="readings"} for k,v in result.items()} } output={output}',flush=True)
    return report
