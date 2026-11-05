# %% [markdown]
# # 1. Driver Timestamp Diagnosis
# Trace rejected native-PID timestamps through retained adjacent driver responses. This CPU metadata-only audit reads no image, mesh or tensor data and leaves original telemetry and admission unchanged.
#
# ## Contents
# - [2. Inputs](#2-inputs)
# - [3. Query Timing](#3-query-timing)
# - [4. Findings](#4-findings)

# %% [markdown]
# ## 2. Inputs
# #### 2.1 Retained Admission
# Bind the original assessment and each sampler stream before comparing returned timestamps with query duration, polling intervals and host clock continuity.

# %%
# Verify retained inputs before diagnosing rejected readings.
import csv  # diagnostic rows
import hashlib  # immutable input checks
import json  # retained driver responses
import os  # scheduled parameters
import time  # elapsed accounting
from pathlib import Path  # evidence paths
ADMISSION = Path(os.environ['G2_TIMESTAMP_ADMISSION']).resolve()
OUTPUT = Path(os.environ['G2_TIMESTAMP_OUTPUT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE','full')
STARTED = time.monotonic()
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID') or OUTPUT.exists():
    raise ValueError('Timestamp diagnosis requires scheduled full mode and a new output')
REPORT = json.loads(ADMISSION.read_text())
BINDINGS = {str(ADMISSION):hashlib.sha256(ADMISSION.read_bytes()).hexdigest()}
OUTPUT.mkdir(parents=True)
print(f'Timestamp diagnosis start job={os.environ["SLURM_JOB_ID"]} points={len(REPORT["points"])} admission={ADMISSION}',flush=True)

# %% [markdown]
# ## 3. Query Timing
# #### 3.1 Adjacent Responses
# Compare the actual previous, rejected and following query. Preserve utilization changes without timestamp advancement as evidence of ambiguous driver freshness, never as permission to replace a timestamp. The [NVML contract](https://docs.nvidia.com/deploy/nvml-api/group__nvmlGridQueries.html) identifies the sample timestamp as the CPU time when the measurement was recorded; successful API status alone does not establish freshness.

# %%
# Derive timing diagnostics from the original driver bytes and accepted phase windows.
EVENTS = []
POINTS = []
for POINT in REPORT['points']:
    ACTIVITY = POINT['activity']
    SOURCE = Path(ACTIVITY['nvml']['source']['path'])
    CHECKSUM = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if CHECKSUM != ACTIVITY['nvml']['source']['sha256']:
        raise ValueError(f'Driver bytes changed: {SOURCE}')
    BINDINGS[str(SOURCE)] = CHECKSUM
    RAW = [json.loads(L) for L in SOURCE.read_text().splitlines()]
    ACTIVE = {Q['query_ns']:Q for Q in ACTIVITY['nvml']['active']}
    READINGS = {Q['query_ns']:Q for Q in ACTIVITY['nvml']['readings']}
    DURATIONS = [(Q['end_ns']-Q['start_ns'])/1e6 for Q in RAW if Q['end_ns'] in ACTIVE]
    CLOCK = [abs((Q['wall_end_ns']-Q['wall_ns'])-(Q['end_ns']-Q['start_ns']))/1e6 for Q in RAW if Q['end_ns'] in ACTIVE]
    BEFORE = len(EVENTS)
    for INDEX,Q in enumerate(RAW):
        READING = ACTIVE.get(Q['end_ns'])
        if READING is None or READING['status']=='available':
            continue
        if INDEX==0 or INDEX+1==len(RAW):
            raise ValueError('Rejected query lacks adjacent retained responses')
        PREVIOUS,FOLLOWING = RAW[INDEX-1],RAW[INDEX+1]
        OWN = [S for S in Q['samples'] if S['pid']==Q['parent_pid']]
        PRIOR = [S for S in PREVIOUS['samples'] if S['pid']==Q['parent_pid']]
        if len(OWN)!=1 or len(PRIOR)!=1:
            raise ValueError('Timestamp diagnosis requires unambiguous retained native-PID samples')
        OTHER = {S['pid']:S['timeStamp'] for S in PREVIOUS['samples'] if S['pid']!=Q['parent_pid']}
        NEXT = READINGS[FOLLOWING['end_ns']]
        EVENT = {'job':POINT['job'],'threads':POINT['value'],'query_index':INDEX,'status':READING['status'],'age_s':READING['age_s'],'limit_s':ACTIVITY['nvml']['age_limit_s'],'query_ms':(Q['end_ns']-Q['start_ns'])/1e6,'poll_gap_s':(Q['end_ns']-PREVIOUS['end_ns'])/1e9,'clock_residual_ms':abs((Q['wall_end_ns']-Q['wall_ns'])-(Q['end_ns']-Q['start_ns']))/1e6,'driver_delta_us':OWN[0]['timeStamp']-PRIOR[0]['timeStamp'],'sm_changed':OWN[0]['smUtil']!=PRIOR[0]['smUtil'],'sm_percent':OWN[0]['smUtil'],'api_returncode':Q['returncode'],'next_status':NEXT['status'],'next_age_s':NEXT['age_s'],'next_query_s':(FOLLOWING['end_ns']-Q['end_ns'])/1e9,'other_timestamps_advanced':sum(S['pid'] in OTHER and S['timeStamp']>OTHER[S['pid']] for S in Q['samples'])}
        EVENTS.append(EVENT)
        print(f'Timestamp event={EVENT}',flush=True)
    POINTS.append({'job':POINT['job'],'threads':POINT['value'],'steady_queries':len(ACTIVE),'rejected_queries':len(EVENTS)-BEFORE,'max_query_ms':max(DURATIONS),'max_clock_residual_ms':max(CLOCK),'versions':RAW[0]['versions'],'activity_qualified':ACTIVITY['qualified']})
    print(f'Timestamp point={POINTS[-1]}',flush=True)

# %% [markdown]
# ## 4. Findings
# #### 4.1 Evidence Boundary
# Separate successful polling from driver timestamp freshness. Adjacent responses can locate the observed failure at the driver API boundary; they cannot establish the internal driver cause or prove an alternative API fixes it. Preserve the original admission verdict and all missing readings.

# %%
# Retain exact diagnostics and verify that original evidence remained unchanged.
if not EVENTS:
    raise ValueError('The supplied admission contains no rejected queries to diagnose')
CSV_PATH = OUTPUT/'events.csv'
with CSV_PATH.with_suffix('.tmp').open('w',newline='') as STREAM:
    WRITER = csv.DictWriter(STREAM,fieldnames=list(EVENTS[0]))
    WRITER.writeheader()
    WRITER.writerows(EVENTS)
CSV_PATH.with_suffix('.tmp').replace(CSV_PATH)
if any(hashlib.sha256(Path(P).read_bytes()).hexdigest()!=H for P,H in BINDINGS.items()):
    raise ValueError('Retained input changed during diagnosis')
RESULT = {'schema':'g2_driver_timestamp_diagnosis_v1','job':os.environ['SLURM_JOB_ID'],'inputs':BINDINGS,'points':POINTS,'events':EVENTS,'events_sha256':hashlib.sha256(CSV_PATH.read_bytes()).hexdigest(),'original_admission_eligible':REPORT['eligible'],'production_sampler_changed':False,'full_flight_accepted':False,'elapsed_s':time.monotonic()-STARTED}
TEMP = OUTPUT/'report.tmp'
TEMP.write_text(json.dumps(RESULT,indent=2)+'\n')
TEMP.replace(OUTPUT/'report.json')
print(f'Timestamp diagnosis complete events={len(EVENTS)} original_eligible={REPORT["eligible"]} output={OUTPUT} elapsed_s={RESULT["elapsed_s"]}',flush=True)
