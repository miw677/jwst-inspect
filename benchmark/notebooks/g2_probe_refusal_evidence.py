# %% [markdown]
# # 1. Probe Refusal Evidence
# Diagnose retained native telemetry without rerendering or changing the original verdict. This CPU metadata stage hashes monitor records, parses timestamps and queries scheduler accounting; it performs no image or tensor computation.
#
# ## Contents
# - [2. Inputs](#2-inputs)
# - [3. Telemetry Findings](#3-telemetry-findings)
# - [4. Watcher Accounting](#4-watcher-accounting)

# %% [markdown]
# ## 2. Inputs
# #### 2.1 Retained Evidence
# Bind the original probe and selected reference before inspecting their measurements.

# %%
# Resolve scheduled metadata inputs and preserve the original qualification receipt hash.
import csv  # diagnostic rows
import hashlib  # evidence hashes
import json  # retained receipts
import os  # declared inputs
from pathlib import Path  # artifact locations
import sys  # implementation imports
import time  # elapsed evidence
REPO = Path(os.environ['G2_REFUSAL_REPO'])
ATTEMPT = Path(os.environ['G2_REFUSAL_ATTEMPT'])
REFERENCE = Path(os.environ['G2_REFUSAL_REFERENCE'])
OUTPUT = Path(os.environ['G2_REFUSAL_OUTPUT'])
STARTED = time.monotonic()
if os.environ.get('RUN_MODE', 'full') != 'full' or not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Require a scheduled full-mode metadata audit')
OUTPUT.mkdir()
sys.path[:0] = [str(REPO/'benchmark/src/experiments'), str(REPO/'benchmark/src/temporal')]
from factorial_activity_admission import qualify  # unchanged production qualification
from operating_run_watch import AccountingPendingError, accounting, watch, read, write  # corrected watcher
ORIGINAL = ATTEMPT/'run/factorial-activity.json'
BEFORE = hashlib.sha256(ORIGINAL.read_bytes()).hexdigest()
print(f'Refusal audit job={os.environ["SLURM_JOB_ID"]} attempt={ATTEMPT} output={OUTPUT} stage=CPU_metadata_only', flush=True)

# %% [markdown]
# ## 3. Telemetry Findings
# #### 3.1 Driver Age & Throughput
# Reverify every retained sampler binding. Report unavailable readings and compare the current accepted-decision rate with the selected sizing reference; preserve both original measurements.

# %%
# Audit actual raw responses and export each failed selected reading.
ACTIVITY = qualify(ATTEMPT, OUTPUT/'activity.json')
NVML = ACTIVITY['nvml']
RAW = [json.loads(line)['query'] for line in (ATTEMPT/'run/native/process-activity/nvml-attempts.jsonl').read_text().splitlines()]
QUERIES = {row['end_ns']:row for row in RAW}
BAD = []
for row in NVML['active']:
    if row['status'] == 'available':
        continue
    raw = QUERIES[row['query_ns']]
    phase = next(p['role'] for p in NVML['phases'] if p['begin_ns'] <= row['query_ns'] <= p['end_ns'])
    BAD.append(dict(row, role=phase, call_duration_s=(raw['end_ns']-raw['start_ns'])/1e9))
if not BAD or ACTIVITY['qualified']:
    raise ValueError('Expected retained activity refusal')
with (OUTPUT/'unavailable.csv').open('w') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(BAD[0]))
    writer.writeheader()
    writer.writerows(BAD)
RATES = {}
for label, root in (('probe',ATTEMPT), ('reference',REFERENCE)):
    native = read(root/'run/native/result.json')
    decisions = read(root/'run/temporal/receipt.json')['decisions']
    RATES[label] = {'root':str(root),'decisions':decisions,'elapsed_s':native['elapsed_s'],'decisions_per_s':decisions/native['elapsed_s']}
REPORT = {'schema':'g2_probe_refusal_diagnosis_v1','activity_qualified':ACTIVITY['qualified'],'unavailable':len(BAD),'statuses':sorted({r['status'] for r in BAD}),'age_range_s':[min(r['age_s'] for r in BAD),max(r['age_s'] for r in BAD)],'age_limit_s':NVML['age_limit_s'],'phases':NVML['phases'],'selected_bad_call_duration_range_s':[min(r['call_duration_s'] for r in BAD),max(r['call_duration_s'] for r in BAD)],'distinct_stale_timestamps':len({r['driver_timestamp_us'] for r in BAD}),'raw_attempts':NVML['retry']['attempts'],'extra_queries':NVML['retry']['extra_queries'],'rates':RATES,'previous_rate_still_conservative':RATES['probe']['decisions_per_s'] >= RATES['reference']['decisions_per_s'],'original_sha256':BEFORE,'original_unchanged':hashlib.sha256(ORIGINAL.read_bytes()).hexdigest()==BEFORE}
write(OUTPUT/'diagnosis.json', REPORT)
print(f'Telemetry refusal unavailable={REPORT["unavailable"]} statuses={REPORT["statuses"]} ages_s={REPORT["age_range_s"]} configured_limit_s={REPORT["age_limit_s"]} rates={RATES} previous_rate_still_conservative={REPORT["previous_rate_still_conservative"]}', flush=True)

# %% [markdown]
# ## 4. Watcher Accounting
# #### 4.1 Historical Startup Absence & Current Visibility
# Compare the original stopped-watcher record with current real accounting. Verify normal observation and a real empty response for an absent array task of this non-array audit. This does not recreate the original scheduler visibility race or qualify the failed native telemetry.

# %%
# Preserve the observed startup failure and verify real accounting is now visible.
STOPPED = read(ATTEMPT/'watch/watcher-stopped.json')
PROBE_JOB = (ATTEMPT/'job_id.txt').read_text().strip()
if STOPPED['observation_error'] != f'Scheduler has no accounting record for job {PROBE_JOB}':
    raise ValueError('Unexpected retained watcher stop')
ROWS, CURRENT = accounting(PROBE_JOB)
NORMAL = OUTPUT/'normal'
NORMAL.mkdir()
CODE = watch(NORMAL, os.environ['SLURM_JOB_ID'], SIZING := ATTEMPT/'configuration/watch-sizing.json', True)
if CODE or read(NORMAL/'watch/status.json')['consecutive_errors']:
    raise ValueError('Live normal observation failed')
if os.environ.get('SLURM_ARRAY_TASK_ID'):
    raise ValueError('Empty-accounting verification requires a non-array audit job')
ABSENT_TASK = os.environ['SLURM_JOB_ID'] + '_' + os.environ.get('G2_WATCH_ABSENT_TASK', '0')
try:
    accounting(ABSENT_TASK)
except AccountingPendingError as ERROR:
    PENDING = {'command':ERROR.cmd,'stdout':ERROR.output,'stderr':ERROR.stderr,'returncode':ERROR.returncode,'type':type(ERROR).__name__,'nonretryable_value_error':isinstance(ERROR,ValueError)}
else:
    raise ValueError('Absent array task unexpectedly has an accounting record')
if PENDING['nonretryable_value_error'] or PENDING['returncode']:
    raise ValueError('Empty successful response was classified as permanent failure')
write(OUTPUT/'watcher-accounting.json', {'original':STOPPED,'current_accounting':ROWS,'current_record':CURRENT,'empty_accounting':PENDING,'startup_race_recreated':False,'normal_observation_passed':True})
write(OUTPUT/'receipt.json', {'job':os.environ['SLURM_JOB_ID'],'activity_qualified':False,'original_unchanged':REPORT['original_unchanged'],'startup_race_recreated':False,'empty_accounting_classification_passed':True,'normal_observation_passed':True,'elapsed_s':time.monotonic()-STARTED})
print(f'Diagnosis complete receipt={OUTPUT/"receipt.json"} current_accounting={CURRENT} elapsed_s={time.monotonic()-STARTED} activity_qualified={False}', flush=True)
