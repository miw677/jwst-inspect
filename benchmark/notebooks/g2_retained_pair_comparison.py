# %% [markdown]
# # 1. Retained Pair Comparison
# Reverify the original scoped recovery and the independently validated complete counterpart before comparing retained episode summaries. This CPU stage reads checksums and existing scalar reports; no captures or tensor results are recomputed.
#
# ## Contents
# - [2. Bound Inputs](#2-bound-inputs)
# - [3. Pair Verification](#3-pair-verification)
# - [4. Episode Comparison](#4-episode-comparison)

# %% [markdown]
# ## 2. Bound Inputs
# #### 2.1 Separate Verification Records
# Keep each arm's recorded monitoring policy, scheduler outcome and mission result. Require the queued source manifest before consuming retained proofs.

# %%
# Verify the prepared source and resolve explicitly supplied receipts.
import os  # scheduled environment
import sys  # personal source imports
import csv  # retained scalar reports
import hashlib  # queued source binding
import json  # source manifest
import time  # verification timing
from pathlib import Path  # retained evidence
REPO=Path(os.environ['G2_PAIR_REPO'])
RECOVERED=Path(os.environ['G2_PAIR_RECOVERED'])
COUNTERPART=Path(os.environ['G2_PAIR_COUNTERPART'])
RECOVERY=Path(os.environ['G2_PAIR_RECOVERY_PROOF'])
OUTPUT=Path(os.environ['G2_PAIR_OUTPUT'])
SOURCE_MANIFEST=Path(os.environ['G2_PAIR_SOURCE_MANIFEST'])
STARTED=time.monotonic()
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE','full')!='full':
    raise ValueError('Retained comparison requires a scheduled full-mode metadata job')
for SOURCE_PATH,CHECKSUM in json.loads(SOURCE_MANIFEST.read_text()).items():
    if hashlib.sha256(Path(SOURCE_PATH).read_bytes()).hexdigest()!=CHECKSUM:
        raise ValueError(f'Queued pair source changed: {SOURCE_PATH}')
sys.path[:0]=[str(REPO/'benchmark/src/experiments'),str(REPO/'benchmark/src/temporal')]
from retained_recovered_pair import run  # explicit archived verifier replay
from handoff import digest, install, load_json  # bound atomic records
print(f'Retained pair inputs recovery={RECOVERY} counterpart={COUNTERPART} output={OUTPUT}',flush=True)

# %% [markdown]
# ## 3. Pair Verification
# #### 3.1 Original Policy & Compatible Science
# Require the original verifier to reproduce its accepted scoped result, then verify the current complete arm and exact scientific source compatibility. Preserve the original strict rejection.

# %%
# Recheck native inventories and every independent acceptance condition.
RESULT=run(RECOVERED,COUNTERPART,RECOVERY,OUTPUT)
print(f'Retained pair verification ready={RESULT["pair_ready"]} checks={RESULT["checks"]} elapsed_s={time.monotonic()-STARTED}',flush=True)

# %% [markdown]
# ## 4. Episode Comparison
# #### 4.1 Retained Metrics & Claim Boundaries
# Compare all columns of the producer's existing episode summaries. These summaries describe the recorded trajectories; captured data readiness does not establish controller success or continuous collision safety.

# %%
# Export the original scalar metrics and bind their producer files.
ARMS=[load_json(path) for path in (RECOVERED,COUNTERPART)]
TABLES=[]
REFERENCES={}
for ARM in ARMS:
    EPISODES=Path(ARM['native'])/ARM['role']/'native/episodes.csv'
    REFERENCES[str(EPISODES)]=digest(EPISODES)
    with EPISODES.open() as STREAM:
        TABLES.append(list(csv.DictReader(STREAM)))
if not TABLES[0] or len(TABLES[0])!=len(TABLES[1]):
    raise ValueError('Retained episode summaries have different episode counts')
ROWS=[]
for LEFT,RIGHT in zip(*TABLES,strict=True):
    if LEFT.keys()!=RIGHT.keys() or LEFT['episode_id']!=RIGHT['episode_id'] or LEFT['seed']!=RIGHT['seed']:
        raise ValueError('Retained episode summary identity or columns differ')
    ROWS.extend([f'episode_{LEFT["episode_id"]}/{KEY}',LEFT[KEY],RIGHT[KEY]] for KEY in LEFT)
TEMP=OUTPUT/'comparison.csv.tmp'
with TEMP.open('x',newline='') as STREAM:
    WRITER=csv.writer(STREAM)
    WRITER.writerow(['metric',*[ARM['role'] for ARM in ARMS]])
    WRITER.writerows(ROWS)
TEMP.replace(OUTPUT/'comparison.csv')
REFERENCES[str(OUTPUT/'comparison.csv')]=digest(OUTPUT/'comparison.csv')
REFERENCES[str(OUTPUT/'receipt.json')]=digest(OUTPUT/'receipt.json')
install(OUTPUT/'comparison.sidecar.json',{'schema':'g2_retained_episode_comparison_v1','job':os.environ['SLURM_JOB_ID'],'roles':[ARM['role'] for ARM in ARMS],'episodes':len(TABLES[0]),'compared_fields':len(ROWS),'equal_fields':sum(LEFT==RIGHT for _,LEFT,RIGHT in ROWS),'dependencies':REFERENCES,'pair_ready':RESULT['pair_ready'],'full_mission_accepted':False,'continuous_safety_proven':False})
print(f'Retained episode comparison fields={len(ROWS)} equal_fields={sum(LEFT==RIGHT for _,LEFT,RIGHT in ROWS)} pair_ready={RESULT["pair_ready"]} elapsed_s={time.monotonic()-STARTED} csv={OUTPUT/"comparison.csv"}',flush=True)
