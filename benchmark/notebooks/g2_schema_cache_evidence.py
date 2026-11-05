# %% [markdown]
# # 1. Schema Cache Equivalence
# Compare exact-content schema-check reuse against the original implementation using retained native channel registries. This CPU proof reads schema and receipt metadata only, without image, tensor or mesh processing.
#
# ## Contents
# - [1.1 Inputs](#11-inputs)
# - [1.2 Equivalence & Invalidation](#12-equivalence--invalidation)

# %% [markdown]
# ## 1.1 Inputs
# #### 1.1.1 Real Native Registries
# Preserve every instance-validation check and keep mutable validator state private to each caller.

# %%
# Read recorded contracts and import the compared implementations.
import os  # run parameters
import sys  # local imports
import json  # exact schema serialization
import shutil  # private contract copies
import importlib.util  # original implementation
from pathlib import Path  # evidence locations
REPO = Path(os.environ['G2_CACHE_REPO'])
BASELINE = Path(os.environ['G2_CACHE_BASELINE'])
NATIVE = Path(os.environ['G2_CACHE_NATIVE'])
OUTPUT = Path(os.environ['G2_CACHE_OUTPUT'])
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE','full') != 'full':
    raise ValueError('Scheduled full metadata proof required')
sys.path.insert(0,str(REPO/'benchmark/src/temporal'))
import dataset  # optimized schema checks
if dataset.SCHEMA_CACHE_ENTRIES <= 0:
    raise ValueError('Set G2_SCHEMA_CACHE_ENTRIES to a positive capacity for this opt-in proof')
SPEC = importlib.util.spec_from_file_location('original_dataset',BASELINE/'benchmark/src/temporal/dataset.py')
ORIGINAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ORIGINAL)
OUTPUT.mkdir(parents=True,exist_ok=False)
print(f'Schema proof job={os.environ["SLURM_JOB_ID"]} native={NATIVE} output={OUTPUT}',flush=True)

# %% [markdown]
# ## 1.2 Equivalence & Invalidation
# #### 1.2.1 Content Identity
# Compare all retained registry validation outcomes, then reserialize an actual contract in a private copy to verify that changed bytes cannot reuse the previous schema-check result.

# %%
# Validate actual retained channel registries with both implementations.
dataset.checked_contracts.cache_clear()
FILES = sorted(NATIVE.glob('*/sensor_proxy/telemetry/identity.json'))
if not FILES:
    raise ValueError('No native channel registries')
RESULTS = []
for FILE in FILES:
    CHANNELS = json.loads(FILE.read_text())['channels']
    BEFORE = [str(error) for error in ORIGINAL.validator('channel_registry').iter_errors(CHANNELS)]
    AFTER = [str(error) for error in dataset.validator('channel_registry').iter_errors(CHANNELS)]
    if BEFORE != AFTER or AFTER:
        raise ValueError('Native registry validation differs or retained channels are invalid')
    RESULTS.append({'path':str(FILE),'sha256':dataset.digest(FILE),'errors':AFTER})
INFO = dataset.checked_contracts.cache_info()
if INFO.misses != 1 or INFO.hits != len(FILES)-1:
    raise ValueError('Unchanged schema content did not reuse its check')
print(f'Registry equivalence count={len(RESULTS)} cache={INFO}',flush=True)

# %%
# Verify independent validator objects and content invalidation on real contract files.
FIRST = dataset.validator('channel_registry')
EXPECTED = ORIGINAL.validator('channel_registry').schema
FIRST.schema.clear()
if dataset.validator('channel_registry').schema != EXPECTED:
    raise ValueError('Caller mutation leaked into another validator')
PRIVATE = OUTPUT/'contracts'
shutil.copytree(REPO/'benchmark/interface',PRIVATE/'interface')
SAVED_ROOT = dataset.ROOT
dataset.ROOT = PRIVATE
try:
    dataset.validator('channel_registry')
    BEFORE = dataset.checked_contracts.cache_info()
    CONTRACT = PRIVATE/'interface/g2_18_episode_v1.schema.json'
    OLD_SHA = dataset.digest(CONTRACT)
    CONTRACT.write_text(json.dumps(json.loads(CONTRACT.read_text()),indent=3)+'\n')
    NEW_SHA = dataset.digest(CONTRACT)
    if OLD_SHA == NEW_SHA:
        raise ValueError('Reserialization did not change contract bytes')
    CHECK = dataset.validator('channel_registry')
    AFTER = dataset.checked_contracts.cache_info()
    if AFTER.misses != BEFORE.misses+1 or CHECK.schema != EXPECTED:
        raise ValueError('Changed schema bytes reused the old check or changed validation semantics')
finally:
    dataset.ROOT = SAVED_ROOT
SUMMARY = {'schema':'g2_schema_cache_equivalence_v1','job_id':os.environ['SLURM_JOB_ID'],'source_sha256':dataset.digest(REPO/'benchmark/src/temporal/dataset.py'),'baseline_sha256':dataset.digest(BASELINE/'benchmark/src/temporal/dataset.py'),'registries':RESULTS,'unchanged_content_reused':True,'caller_mutation_isolated':True,'changed_content_rechecked':True,'reserialized_contract_sha256':NEW_SHA,'native_throughput_qualified':False}
TEMPORARY = OUTPUT/'summary.tmp'
TEMPORARY.write_text(json.dumps(SUMMARY,indent=2)+'\n')
TEMPORARY.replace(OUTPUT/'summary.json')
print(f'Schema equivalence passed summary={OUTPUT/"summary.json"} native_throughput_qualified={False}',flush=True)
