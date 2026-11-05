# %% [markdown]
# # 1. Measurement Specification Proof
# Verify the G2-16 inventory against actual source contracts and immutable published metadata. Keep specification completeness distinct from calibration and operational acceptance.
#
# ## Contents
# - [2. Parameters & Sources](#2-parameters--sources)
# - [3. Coverage & Refusals](#3-coverage--refusals)
# - [4. Evidence & Conclusion](#4-evidence--conclusion)

# %% [markdown]
# ## 2. Parameters & Sources
# ### 2.1 Execution Context
# Run on the CPU partition because this stage only parses and hashes metadata. No image, mesh, tensor or dataframe computation occurs.

# %%
# Resolve the source checkout and require an allocated proof execution.
import copy  # isolated contract edits
import csv  # inventory export
import importlib.metadata  # environment versions
import os  # execution parameters
from pathlib import Path  # evidence paths
import platform  # Python version
import subprocess  # source revision
import sys  # source module loading
import time  # measured elapsed time

STARTED = time.monotonic()
REPO = Path(os.environ['G2_MEASUREMENT_REPO']).resolve()
OUTPUT = Path(os.environ['G2_MEASUREMENT_OUTPUT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
JOB = os.environ['SLURM_JOB_ID']
if RUN_MODE not in ('full', 'test'):
    raise ValueError(f'Unknown run mode: {RUN_MODE}')
sys.path.insert(0, str(REPO/'benchmark/src/validation'))
import measurement_register as register  # source-bound inventory
import mission_information as mission  # source-bound priors and target switch
OUTPUT.mkdir(parents=True, exist_ok=True)
print(f'Measurement proof job={JOB} mode={RUN_MODE} repo={REPO} output={OUTPUT} classification=cpu_metadata_only', flush=True)

# %% [markdown]
# ### 2.2 Pinned Input Verification
# Verify the published metadata hashes before using the register. A missing or altered source fails the proof.

# %%
# Check actual immutable source files and capture the implementation identity.
print(f'Verifying published metadata from={REPO / "benchmark/configs/g2_sensor_configuration.json"}', flush=True)
PUBLISHED = register.verify_published(REPO/'benchmark')
DOCUMENT = register.load(REPO/'benchmark/interface/measurement_register_v2.json')
REPORT = register.validate(DOCUMENT, REPO/'benchmark')
REPORT.update(job_id=JOB, run_mode=RUN_MODE, published_sources=PUBLISHED,
              commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
              python=platform.python_version(),
              notebook_dependencies={name: importlib.metadata.version(name) for name in ('nbformat', 'nbclient', 'nbconvert')})
print(f'Verified published_sources={len(PUBLISHED)} fields={REPORT["fields"]} packet_fields={REPORT["packet_fields"]} implementation_sha256={REPORT["implementation_sha256"]}', flush=True)

# %% [markdown]
# ## 3. Coverage & Refusals
# ### 3.1 Contract Integrity
# Exercise refusal checks on copies of the actual register. These edits test metadata validation and do not represent simulated runtime evidence.

# %%
# Reject omission, source drift, privilege promotion and target enablement.
CASES = {}
CHANGED = copy.deepcopy(DOCUMENT)
del CHANGED['fields'][0]['error_budget']
CASES['missing_error_budget'] = CHANGED
CHANGED = copy.deepcopy(DOCUMENT)
CHANGED['sources']['legacy']['sha256'] = ''
CASES['source_drift'] = CHANGED
CHANGED = copy.deepcopy(DOCUMENT)
next(row for row in CHANGED['fields'] if row['field'].startswith('simulator_truth.'))['model_access'] = 'permitted_observation'
CASES['truth_promotion'] = CHANGED
CHANGED = copy.deepcopy(DOCUMENT)
CHANGED['target_telemetry']['enabled_by_default'] = True
CASES['target_enablement'] = CHANGED
REFUSALS = {}
print(f'Checking contract refusals cases={len(CASES)}', flush=True)
for NAME, CHANGED in CASES.items():
    try:
        register.validate(CHANGED, REPO/'benchmark')
    except ValueError as ERROR:
        REFUSALS[NAME] = str(ERROR)
        print(f'Contract edit={NAME} refused={ERROR}', flush=True)
    else:
        raise AssertionError(f'Unsafe contract edit accepted: {NAME}')
REPORT['refusals'] = REFUSALS
print(f'Contract refusals verified={len(REFUSALS)}', flush=True)

# %% [markdown]
# ### 3.2 Mission Priors & Target Switch
# Resolve fixed metadata from the actual source configuration. Keep it separate from model features, and refuse target telemetry while the default profile has no declared target channel.

# %%
# Verify the mission-information boundary and retain each exercised refusal.
MISSION = mission.build(REPO/'benchmark')
CONTEXT = mission.consumer_context(MISSION, root=REPO/'benchmark')
REPORT['mission_information'] = mission.validate(MISSION, REPO/'benchmark')
PRIOR_CHECKS = {'target_enablement': {'target_enabled': True},
                'calibration_promotion': {'model_priors': CONTEXT['metadata']}}
PRIOR_CHECKS.update({f'forbidden_prior:{name}': {'model_priors': {name: None}} for name in MISSION['forbidden_features']})
PRIOR_REFUSALS = {}
print(f'Mission-prior boundary checking priors={len(MISSION["priors"])} cases={len(PRIOR_CHECKS)}', flush=True)
for NAME, KWARGS in PRIOR_CHECKS.items():
    try:
        mission.consumer_context(MISSION, root=REPO/'benchmark', **KWARGS)
    except ValueError as ERROR:
        PRIOR_REFUSALS[NAME] = str(ERROR)
        print(f'Mission-prior edit={NAME} refused={ERROR}', flush=True)
    else:
        raise AssertionError(f'Unsafe mission-prior request accepted: {NAME}')
REPORT['mission_information']['refusals'] = PRIOR_REFUSALS
register.write(OUTPUT/'mission_information.json', MISSION)
register.write(OUTPUT/'mission_context.json', CONTEXT)
print(f'Mission-prior boundary metadata_priors={len(CONTEXT["metadata"])} model_priors={len(CONTEXT["model_priors"])} target_enabled={CONTEXT["target_telemetry_enabled"]} refusals={len(PRIOR_REFUSALS)}', flush=True)

# %% [markdown]
# ## 4. Evidence & Conclusion
# ### 4.1 Inventory & Receipt
# Retain every field and facet status as CSV with a hash manifest. Read unresolved entries from the receipt; completeness does not imply measured sensor performance.

# %%
# Persist the actual findings atomically and report their qualification.
CSV_PATH = OUTPUT/'inventory.csv'
TEMPORARY = CSV_PATH.with_suffix('.csv.tmp')
with TEMPORARY.open('w', newline='') as HANDLE:
    WRITER = csv.DictWriter(HANDLE, fieldnames=['field', 'units', 'coordinate_frame', 'model_access', *register.FACETS])
    WRITER.writeheader()
    for ROW in DOCUMENT['fields']:
        WRITER.writerow({**{key: ROW[key] for key in ('field', 'units', 'coordinate_frame', 'model_access')}, **{key: ROW[key]['status'] for key in register.FACETS}})
TEMPORARY.replace(CSV_PATH)
REPORT['elapsed_s'] = time.monotonic()-STARTED
register.write(OUTPUT/'receipt.json', REPORT)
register.write(OUTPUT/'manifest.json', {'schema': 'g2_measurement_artifacts_v1', 'job_id': JOB, 'artifacts': [{'path': path.name, 'sha256': register.digest(path), 'bytes': path.stat().st_size} for path in (CSV_PATH, OUTPUT/'receipt.json', OUTPUT/'mission_information.json', OUTPUT/'mission_context.json')]})
print(f'Measurement conclusion fields={REPORT["fields"]} packet_fields={REPORT["packet_fields"]} unresolved_facets={len(REPORT["unresolved"])} coverage_complete={REPORT["specification_coverage_complete"]} calibrated={REPORT["sensor_calibrated"]} operational_ready={REPORT["operational_ready"]} elapsed_s={REPORT["elapsed_s"]} receipt={OUTPUT / "receipt.json"}', flush=True)
