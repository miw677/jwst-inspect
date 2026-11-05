# %% [markdown]
# # 1. Bounded Retry Qualification
# Audit complete production query ancestry against the fresh native ladder. Preserve startup refusals and distinguish recovered stale attempts from unavailable logical samples. This CPU stage reads sparse telemetry metadata and hashes; it opens no image, mesh, tensor or dataframe work.
#
# ## Contents
# - [2. Inputs](#2-inputs)
# - [3. Attempt Custody](#3-attempt-custody)
# - [4. Findings](#4-findings)

# %% [markdown]
# ## 2. Inputs
# #### 2.1 Retained Native Runs
# Read the completed ladder assessment and bind this audit to its admission receipt.

# %%
# Resolve the scheduled full-mode metadata audit.
import json  # raw JSON-lines decoding
import os  # scheduled configuration
import sys  # source imports
import time  # elapsed evidence
from pathlib import Path  # retained artifacts
REPO = Path(os.environ['G2_RETRY_REPO']).resolve()
ADMISSION = Path(os.environ['G2_RETRY_ADMISSION']).resolve()
OUTPUT = Path(os.environ['G2_RETRY_OUTPUT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
STARTED = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/src/temporal'))
from handoff import digest, install, load_json  # immutable evidence references
from native_nvml_retry import verify  # complete raw attempt verifier
from native_nvml_policy import recorded  # frozen prospective monitoring limits
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID') or OUTPUT.exists():
    raise ValueError('Retry audit requires scheduled full mode and a new output')
OUTPUT.mkdir(parents=True)
REPORT = load_json(ADMISSION)
RESULTS = []
print(f'Retry audit started job={os.environ["SLURM_JOB_ID"]} admission={ADMISSION} points={len(REPORT["points"])}', flush=True)

# %% [markdown]
# ## 3. Attempt Custody
# #### 3.1 Actual Responses & Deadlines
# Verify every query, selection and deadline against the production receipt. Report all startup and shutdown failures alongside the separately qualified steady windows.

# %%
# Reverify production records and retain a compact census without hiding failures.
for POINT in REPORT['points']:
    ROOT = Path(POINT['root'])/'run/native/process-activity'
    RECEIPT = load_json(ROOT/'receipt.json')
    NVML = POINT['activity']['nvml']
    SELECTED = [json.loads(line) for line in (ROOT/'nvml.jsonl').read_text().splitlines()]
    POLICY = recorded(RECEIPT)
    VERIFIED = verify(ROOT, RECEIPT, SELECTED, POLICY['collector_gap_limit_s'])
    if VERIFIED != NVML['retry']:
        raise ValueError('Retry verification differs from retained admission')
    CYCLES = VERIFIED['cycles']
    RESULT = {'job':POINT['job'], 'threads':POINT['value'], 'logical_samples':len(CYCLES), 'raw_attempts':VERIFIED['attempts'],
              'extra_queries':VERIFIED['extra_queries'], 'recovered_cycles':sum(c['attempt_count'] > 1 and c['status']=='available' for c in CYCLES),
              'all_unavailable_cycles':sum(c['status']!='available' for c in CYCLES), 'phases':NVML['phases'], 'monitoring_policy':POLICY,
              'activity_qualified':POINT['activity']['qualified'], 'files':{name:{'path':str(ROOT/name),'sha256':digest(ROOT/name)}
              for name in ('identity.json','receipt.json','nvml.jsonl','nvml-attempts.jsonl','nvml-cycles.jsonl','samples.jsonl','stream.json','pmon.stdout','pmon.stderr')}}
    RESULTS.append(RESULT)
    print(f'Retry point job={RESULT["job"]} logical_samples={RESULT["logical_samples"]} raw_attempts={RESULT["raw_attempts"]} extra_queries={RESULT["extra_queries"]} recovered_cycles={RESULT["recovered_cycles"]} all_unavailable_cycles={RESULT["all_unavailable_cycles"]} qualified={RESULT["activity_qualified"]} phases={RESULT["phases"]}', flush=True)

# %% [markdown]
# ## 4. Findings
# #### 4.1 Qualification Boundary
# Preserve the ladder verdict without upgrading historical evidence or claiming full-trajectory acceptance. Successful bounded retries establish only the measured prefix behavior.

# %%
# Publish exact custody bindings and the existing admission outcome.
PROOF = {'schema':'g2_nvml_retry_qualification_v1', 'job':os.environ['SLURM_JOB_ID'], 'admission':{'path':str(ADMISSION),'sha256':digest(ADMISSION)},
         'points':RESULTS, 'eligible':REPORT['eligible'], 'implementation_sha256':digest(REPO/'benchmark/src/temporal/native_nvml_retry.py'),
         'policy_implementation_sha256':digest(REPO/'benchmark/src/temporal/native_nvml_policy.py'),
         'full_trajectory_accepted':False, 'elapsed_s':time.monotonic()-STARTED}
install(OUTPUT/'receipt.json', PROOF)
print(f'Retry audit complete eligible={PROOF["eligible"]} full_trajectory_accepted={PROOF["full_trajectory_accepted"]} elapsed_s={PROOF["elapsed_s"]} receipt={OUTPUT/"receipt.json"}', flush=True)
