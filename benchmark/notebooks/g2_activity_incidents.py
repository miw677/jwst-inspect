# %% [markdown]
# # 1. G2-18 Driver Freshness Incidents
# Inspect retained receipt metadata and the sparse stale-query census. Use a CPU allocation because this notebook opens no image, tensor, mesh or dataframe work and performs no rendering or inference.
#
# ## Contents
# - [2. Evidence Identity](#2-evidence-identity)
# - [3. Incident Diagnosis](#3-incident-diagnosis)
# - [4. Findings](#4-findings)

# %% [markdown]
# ## 2. Evidence Identity
# #### 2.1 Retained Sources
# Bind the report to the native sampler and recovered audit without changing either source.

# %%
# Resolve the original metadata and a new incident-report directory.
import json  # retained metadata
import os  # declared inputs
from pathlib import Path  # immutable sources
import sys  # personal modules
import time  # measured elapsed
REPO = Path(os.environ['G2_INCIDENT_REPO'])
NATIVE = Path(os.environ['G2_INCIDENT_NATIVE'])
AUDIT = Path(os.environ['G2_INCIDENT_AUDIT'])
OUTPUT = Path(os.environ['G2_INCIDENT_OUTPUT'])
STARTED = time.monotonic()
sys.path.insert(0,str(REPO/'benchmark/src/temporal'))
from native_activity_incidents import investigate, digest  # strict raw diagnosis
BEFORE = digest(AUDIT)
print(f'Incident review job={os.environ["SLURM_JOB_ID"]} metadata_only={True} audit={AUDIT} sha256={BEFORE}',flush=True)

# %% [markdown]
# ## 3. Incident Diagnosis
# #### 3.1 Timestamps & Capture Phases
# Locate all unavailable steady queries and compare their original neighboring timestamps, counters and capture-stage records. Preserve pmon as separate corroborating evidence.

# %%
# Run the sparse metadata audit on every retained incident.
REPORT = investigate(NATIVE,AUDIT,OUTPUT)
for ROW in REPORT['incidents']:
    print(f'Incident index={ROW["index"]} role={ROW["role"]} age_s={ROW["age_s"]} limit_s={REPORT["age_limit_s"]} query_s={ROW["query_duration_s"]} driver_status={ROW["returncode"]} timestamp_delta_us={ROW["driver_timestamp_delta_us"]} stages={[S["stage"] for S in ROW["capture_spans"]]}',flush=True)
print(f'Incident report={OUTPUT/"report.json"} csv={OUTPUT/"incidents.csv"}',flush=True)

# %% [markdown]
# ## 4. Findings
# #### 4.1 Preserve The Refusal
# Distinguish successful driver calls from trustworthy sample timestamps. A changed utilization value does not establish a new sampling epoch. Historical stale readings cannot be repaired by replay, interpolation or replacing them with pmon values.

# %%
# Verify retained identity and summarize the actual driver responses.
assert digest(AUDIT) == BEFORE
assert all(digest(P)==SHA for P,SHA in REPORT['sources'].items())
FINDINGS = {'job':os.environ['SLURM_JOB_ID'],'incidents':len(REPORT['incidents']), 'successful_driver_calls':sum(R['returncode']==0 for R in REPORT['incidents']), 'nonadvancing_timestamps':sum(R['driver_timestamp_delta_us'] is not None and R['driver_timestamp_delta_us']<=0 for R in REPORT['incidents']), 'changed_values_without_new_timestamp':sum(R['changed_value_without_new_timestamp'] for R in REPORT['incidents']), 'age_min_s':min(R['age_s'] for R in REPORT['incidents']), 'age_max_s':max(R['age_s'] for R in REPORT['incidents']), 'max_query_duration_s':max(R['query_duration_s'] for R in REPORT['incidents']), 'original_audit_unchanged':True,'strict_qualification':REPORT['strict_qualification'],'historical_repair_possible':False,'elapsed_s':time.monotonic()-STARTED}
(OUTPUT/'findings.json').write_text(json.dumps(FINDINGS,indent=2)+'\n')
print(f'Incident findings={FINDINGS}',flush=True)
