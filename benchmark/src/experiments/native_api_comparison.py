"""Compare installed NVML process APIs without changing the native production sampler."""
import ctypes as c
import json
import math
import os
from pathlib import Path
import statistics
import time
from native_nvml_activity import Reader, Sample, steady_windows
from native_process_activity import digest


class ProcessInfo(c.Structure):
    """Match nvmlProcessUtilizationInfo_v1_t from the installed header."""
    _fields_ = [('timeStamp',c.c_ulonglong),('pid',c.c_uint),('smUtil',c.c_uint),('memUtil',c.c_uint),('encUtil',c.c_uint),('decUtil',c.c_uint),('jpgUtil',c.c_uint),('ofaUtil',c.c_uint)]


class ProcessesInfo(c.Structure):
    """Match nvmlProcessesUtilizationInfo_v1_t from the installed header."""
    _fields_ = [('version',c.c_uint),('processSamplesCount',c.c_uint),('lastSeenTimeStamp',c.c_ulonglong),('procUtilArray',c.POINTER(ProcessInfo))]


def modes():
    """Select a declared matched diagnostic without changing production sampling."""
    comparison = os.environ.get('G2_API_COMPARISON','apis')
    if comparison not in ('apis','buffers'):
        raise ValueError('Unknown API comparison')
    return ('legacy','persistent') if comparison == 'buffers' else ('legacy','versioned')


def persistent_query(reader):
    """Reuse caller-owned capacity and copy only samples from a successful call."""
    start, wall = time.monotonic_ns(), time.time_ns()
    retries = int(os.environ.get('G2_NVML_BUFFER_RETRIES','3'))
    if retries < 1:
        raise ValueError('Buffer retries must be positive')
    buffer = getattr(reader, 'comparison_buffer', None)
    calls, samples = [], []
    for attempt in range(retries + 1):
        capacity = len(buffer) if buffer is not None else 0
        count = c.c_uint(capacity)
        status = reader.query(reader.handle, buffer, c.byref(count), 0)
        calls.append({'returncode':status, 'capacity':capacity, 'returned_count':count.value})
        if status == 0:
            if count.value > capacity:
                raise ValueError('Persistent buffer count exceeded capacity')
            samples = [{key:int(getattr(row,key)) for key,_ in Sample._fields_} for row in (buffer[:count.value] if buffer is not None else [])]
            break
        if status != 7 or attempt == retries:
            break
        if count.value <= capacity:
            raise ValueError('Insufficient-size response did not increase capacity')
        buffer = (Sample * count.value)()
        reader.comparison_buffer = buffer
    return {'start_ns':start, 'end_ns':time.monotonic_ns(), 'wall_ns':wall, 'wall_end_ns':time.time_ns(),
        'cursor_us':0, 'returncode':status, 'call_statuses':[call['returncode'] for call in calls], 'buffer_calls':calls, 'samples':samples}


def query(reader, mode):
    """Retain both real API contracts without replacing failed or absent samples."""
    if mode == 'persistent':
        return persistent_query(reader)
    if mode not in ('legacy','versioned'):
        raise ValueError('Unknown query mode')
    start,wall = time.monotonic_ns(),time.time_ns()
    retries = int(os.environ.get('G2_NVML_BUFFER_RETRIES','3'))
    if retries < 1:
        raise ValueError('Buffer retries must be positive')
    samples,calls = [],[]
    if mode=='legacy':
        count=c.c_uint()
        status=reader.query(reader.handle,None,c.byref(count),0)
        calls.append(status)
        for _ in range(retries):
            if status!=7:break
            buffer=(Sample*count.value)()
            status=reader.query(reader.handle,buffer,c.byref(count),0)
            calls.append(status)
            if status==0:
                if count.value>len(buffer):raise ValueError('Legacy buffer count exceeded capacity')
                samples=[{key:int(getattr(row,key)) for key,_ in Sample._fields_} for row in buffer[:count.value]]
    else:
        function=reader.lib.nvmlDeviceGetProcessesUtilizationInfo
        function.argtypes=[c.c_void_p,c.POINTER(ProcessesInfo)]
        function.restype=c.c_int
        info=ProcessesInfo(version=c.sizeof(ProcessesInfo)|(1<<24))
        status=function(reader.handle,c.byref(info))
        calls.append(status)
        for _ in range(retries):
            if status!=7:break
            buffer=(ProcessInfo*info.processSamplesCount)()
            info.procUtilArray=buffer
            status=function(reader.handle,c.byref(info))
            calls.append(status)
            if status==0:
                if info.processSamplesCount>len(buffer):raise ValueError('Versioned buffer count exceeded capacity')
                samples=[{key:int(getattr(row,key)) for key,_ in ProcessInfo._fields_} for row in buffer[:info.processSamplesCount]]
    return {'start_ns':start,'end_ns':time.monotonic_ns(),'wall_ns':wall,'wall_end_ns':time.time_ns(),
        'cursor_us':0,'returncode':status,'call_statuses':calls,'samples':samples}


def collect(native, output):
    """Observe both modes in alternating order until the native sampler closes."""
    native, output = Path(native), Path(output)
    cadence = float(os.environ.get('G2_API_SAMPLE_S','1'))
    if not math.isfinite(cadence) or cadence <= 0:
        raise ValueError('API cadence must be positive')
    identity_path = native/'process-activity/identity.json'
    print(f'API comparison waiting native={native} cadence_s={cadence}',flush=True)
    while not identity_path.exists():
        if Path(os.environ['G2_API_NATIVE_DONE']).exists():
            raise RuntimeError('Native exited before sampling identity')
        time.sleep(cadence)
    identity = json.loads(identity_path.read_text())
    if identity['job']!=os.environ['SLURM_JOB_ID']:
        raise ValueError('API comparison attached to another job')
    abi=json.loads(Path(os.environ['G2_API_ABI']).read_text())
    expected={'sample_size':c.sizeof(ProcessInfo),'info_size':c.sizeof(ProcessesInfo),'version':c.sizeof(ProcessesInfo)|(1<<24),'offsets':{key:getattr(ProcessInfo,key).offset for key,_ in ProcessInfo._fields_},'info_offsets':{key:getattr(ProcessesInfo,key).offset for key,_ in ProcessesInfo._fields_}}
    if abi!=expected:raise ValueError('Installed header and Python ABI differ')
    output.mkdir()
    selected_modes = modes()
    count, failure = 0, None
    reader = Reader(identity['uuid'],identity['parent_pid'])
    setup = {'job':os.environ['SLURM_JOB_ID'],'native_identity':identity,'cadence_s':cadence,'versions':reader.versions,
        'modes':selected_modes,'implementation_sha256':digest(__file__),'reader_sha256':digest(Path(__file__).resolve().parents[1]/'temporal/native_nvml_activity.py'), 'header_sha256':digest(os.environ['G2_API_HEADER']), 'abi':json.loads(Path(os.environ['G2_API_ABI']).read_text())}
    (output/'identity.json').write_text(json.dumps(setup,indent=2)+'\n')
    try:
        with (output/'queries.jsonl').open('x') as stream:
            while True:
                order = selected_modes if count%2 == 0 else selected_modes[::-1]
                pair = {'index':count,'order':order,'modes':{}}
                for mode in order:
                    row = query(reader,mode)
                    pair['modes'][mode] = row
                stream.write(json.dumps(pair)+'\n');stream.flush();count+=1
                print(f'API pair={count} statuses={ {mode:row["returncode"] for mode,row in pair["modes"].items()} }',flush=True)
                if (native/'process-activity/receipt.json').exists():
                    break
                if Path(os.environ['G2_API_NATIVE_DONE']).exists():
                    raise RuntimeError('Native exited without sampler completion')
                time.sleep(cadence)
    except BaseException as error:
        failure = {'type':type(error).__name__,'message':str(error)}
        raise
    finally:
        try:
            reader.close()
        except BaseException as error:
            failure = {'type':type(error).__name__,'message':str(error),'phase':'shutdown','collection_failure':failure}
            raise
        finally:
            (output/'receipt.json').write_text(json.dumps({**setup,'pairs':count,'failure':failure,'queries_sha256':digest(output/'queries.jsonl')},indent=2)+'\n')
    return output


def assess(native, output):
    """Compare freshness and coverage without substituting absent API samples."""
    native, output = Path(native), Path(output)
    receipt = json.loads((output/'receipt.json').read_text())
    if receipt['failure'] or receipt['queries_sha256']!=digest(output/'queries.jsonl') or receipt['implementation_sha256']!=digest(__file__):
        raise ValueError('API collection failed or changed')
    pairs = [json.loads(line) for line in (output/'queries.jsonl').read_text().splitlines()]
    assert len(pairs)==receipt['pairs']
    spans = [{**json.loads(line),'role':p.parent.parent.name} for p in native.glob('*/factorial-activity/spans.jsonl') for line in p.read_text().splitlines()]
    warmup = float(os.environ.get('GPU_PREFLIGHT_WARMUP_S','60'))
    windows = steady_windows(spans,warmup)
    if not windows or any(w['end_ns']<=w['begin_ns'] for w in windows):
        raise ValueError('Comparison lacks complete steady native windows')
    limit = receipt['cadence_s']*float(os.environ.get('G2_ACTIVITY_MAX_GAP_CADENCES','2'))
    pid = receipt['native_identity']['parent_pid']
    result = {}
    for mode in receipt['modes']:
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
    report={'schema':'g2_native_api_comparison_v1','job':receipt['job'],'pairs':len(pairs),'age_limit_s':limit,'windows':windows,'modes':result,
        'callback_sources':{str(p):digest(p) for p in native.glob('*/factorial-activity/spans.jsonl')},
        'queries_sha256':receipt['queries_sha256'],'implementation_sha256':digest(__file__),'production_sampler_changed':False,
        'qualification':'Bounded same-process comparison with alternating query order. Missing/NOT_FOUND results remain missing; no replayed values or historical timestamp repair. Rare long-run failures may not recur.'}
    (output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'API comparison modes={ {k:{a:b for a,b in v.items() if a!="readings"} for k,v in result.items()} } output={output}',flush=True)
    return report
