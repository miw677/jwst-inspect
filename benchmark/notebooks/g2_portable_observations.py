# %% [markdown]
# # 1. Portable Observation Inputs
# Export the complete reviewed collection as observation-only windows from portable inputs. Verify unchanged measurements and masks, keep resolver paths outside model records, and preserve the refusal to calibrate on the same training family.
#
# ## Contents
# - [2. Inputs & Source](#2-inputs--source)
# - [3. Isolated Export](#3-isolated-export)
# - [4. Complete Correspondence](#4-complete-correspondence)
# - [5. Admission & Refusals](#5-admission--refusals)
# - [6. Findings & Conclusion](#6-findings--conclusion)

# %% [markdown]
# ## 2. Inputs & Source
# #### 2.1 Metadata-Only Allocation
# Run JSON validation, byte hashing and serialized-record comparisons on the CPU partition. Decode no images and perform no scientific array reductions, model inference or detector fitting.

# %%
# Bind retained source and require a full scheduled proof.
import copy  # isolated invalid metadata
import hashlib  # window fingerprints
import json  # serialized records
import os  # execution parameters
from pathlib import Path  # evidence paths
import resource  # process usage
import subprocess  # isolated exporter
import sys  # source imports
import time  # phase duration
from tqdm import tqdm  # visible metadata progress

REPO = Path(os.environ['G2_OBSERVATION_REPO']).resolve()
CONFIG = Path(os.environ['G2_OBSERVATION_CONFIG']).resolve()
OUTPUT = Path(os.environ['G2_OBSERVATION_OUTPUT']).resolve()
STARTED = time.monotonic()
JOB = os.environ['SLURM_JOB_ID']
RUN_MODE = os.environ.get('RUN_MODE', 'full')
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from portable_observations import checked_manifest, deny_original_reads, digest, encoded, export, load_bundle, load_json, member, project, source_identity, write  # actual exporter
from observability_admission import assess, inspect_export  # existing calibration gates
from radiation_scores import checked_admission  # pre-CUDA refusal

if RUN_MODE != 'full' or OUTPUT.exists():
    raise ValueError('Require full mode and a fresh proof output')
SETTINGS = load_json(CONFIG)
BUNDLE = Path(SETTINGS['bundle'])
SHA = SETTINGS['manifest_sha256']
REVIEW = Path(SETTINGS['review'])
SOURCE = source_identity()
OUTPUT.mkdir(parents=True)
PHASES = {}
print(f'Observation proof job={JOB} bundle={BUNDLE} output={OUTPUT} classification=CPU_metadata_and_hashes', flush=True)

# %% [markdown]
# ## 3. Isolated Export
# #### 3.1 Denied Producer Access
# Launch a fresh interpreter with original producer reads denied. Export every window through the existing strict portable loader; keep the acceptance reports as evaluation-only metadata.

# %%
# Deny original run access and retain the exact command and child output.
PHASE_STARTED = time.monotonic()
COMMAND = [sys.executable, '-B', str(REPO/'benchmark/src/experiments/portable_observations.py'), '--bundle', str(BUNDLE), '--manifest-sha256', SHA, '--review', str(REVIEW), '--output', str(OUTPUT/'observations')]
for ROOT in SETTINGS['denied_roots']:
    COMMAND.extend(['--deny-root', ROOT])
write(OUTPUT/'command.json', {'command': COMMAND})
with (OUTPUT/'export.log').open('x') as STREAM:
    subprocess.run(COMMAND, check=True, stdout=STREAM, stderr=subprocess.STDOUT)
deny_original_reads(SETTINGS['denied_roots'])
COLLECTION = load_json(OUTPUT/'observations/receipt.json')
PHASES['export_s'] = time.monotonic()-PHASE_STARTED
print(f'Isolated export streams={COLLECTION["streams"]} decisions={COLLECTION["decisions"]} denied_roots={len(SETTINGS["denied_roots"])} elapsed_s={PHASES["export_s"]}', flush=True)

# %% [markdown]
# ## 4. Complete Correspondence
# #### 4.1 Original Values & Missingness
# Independently compare every serialized window with the portable loader. Check every history slot, telemetry value, validity flag, image content binding and decision epoch; verify all exported files and source reports.

# %%
# Compare the full census without reusing the export projection helper.
PHASE_STARTED = time.monotonic()
DOCUMENT = checked_manifest(BUNDLE, SHA)
DATASETS = load_bundle(BUNDLE, SHA)
CHECKED = 0
STREAMS = {}
for DESCRIPTOR, (ROOT, DATASET) in zip(DOCUMENT['streams'], DATASETS, strict=True):
    DIRECTORY = OUTPUT/'observations'/DESCRIPTOR['case']
    RECEIPT = load_json(DIRECTORY/'receipt.json')
    META = RECEIPT['roles'][DESCRIPTOR['role']]
    RECORDS = [json.loads(line) for line in (DIRECTORY/META['path']).read_text().splitlines()]
    RESOLVER = load_json(DIRECTORY/'asset_resolver.json')
    EPISODE = DATASET.episodes[0]
    if len(RECORDS) != len(DATASET):
        raise ValueError('Observation decision census differs')
    HASH = hashlib.sha256()
    for INDEX in tqdm(range(len(DATASET)), desc='Original observation correspondence'):
        ORIGINAL, ACTUAL = DATASET[INDEX], RECORDS[INDEX]
        if set(ACTUAL) != {'decision_ns', 'history_mask', 'observations'} or ACTUAL['decision_ns'] != ORIGINAL['routing']['decision_ns'] or ACTUAL['history_mask'] != ORIGINAL['history_mask']:
            raise ValueError('Observation identity, allowed fields or history mask changed')
        for BEFORE, AFTER in zip(ORIGINAL['observations'], ACTUAL['observations'], strict=True):
            if BEFORE is None:
                if AFTER is not None:
                    raise ValueError('Missing history was filled')
                continue
            if set(AFTER) != {'rgb_sha256', 'rgb_valid', 'telemetry'} or AFTER['telemetry'] != BEFORE['telemetry'] or AFTER['rgb_valid'] != BEFORE['rgb_valid']:
                raise ValueError('Observation values, fields or modality masks changed')
            REF = BEFORE['rgb_asset_ref']
            EXPECTED = EPISODE['assets'][REF] if REF is not None else None
            if AFTER['rgb_sha256'] != EXPECTED or (REF is not None and str(member(ROOT, REF)) not in RESOLVER[EXPECTED]):
                raise ValueError('Observation image identity or portable routing changed')
        HASH.update(encoded(ACTUAL))
        CHECKED += 1
    STREAMS[DESCRIPTOR['episode_id']] = {'decisions': len(RECORDS), 'sha256': HASH.hexdigest()}
    print(f'Observation correspondence stream={DESCRIPTOR["episode_id"]} decisions={len(RECORDS)} sha256={HASH.hexdigest()}', flush=True)
for NAME, ROW in load_json(OUTPUT/'observations/manifest.json').items():
    PATH = member(OUTPUT/'observations', NAME)
    if digest(PATH) != ROW['sha256'] or PATH.stat().st_size != ROW['bytes']:
        raise ValueError('Observation output differs from its manifest')
if CHECKED != COLLECTION['decisions'] or len(STREAMS) != COLLECTION['streams']:
    raise ValueError('Complete observation collection census differs')
PHASES['correspondence_s'] = time.monotonic()-PHASE_STARTED
print(f'Observation correspondence complete decisions={CHECKED} elapsed_s={PHASES["correspondence_s"]}', flush=True)

# %% [markdown]
# ## 5. Admission & Refusals
# #### 5.1 Unchanged Calibration Requirements
# Check both modalities using actual exported healthy and intervention conditions. Preserve ineligible training-family and incomplete-mission findings. Prove that the scorer refuses these reports before device initialization and that export guards reject invalid real metadata.

# %%
# Exercise calibration refusals using the real collection rather than invented observations.
PHASE_STARTED = time.monotonic()
ADMISSION = {}
REFUSALS = []
for MODALITY in ('radiation', 'damage'):
    ENTRIES = [inspect_export(OUTPUT/'observations'/CASE, MODALITY) for CASE in COLLECTION['cases']]
    CALIBRATION = [ROW['root'] for ROW in ENTRIES if ROW['healthy_for_modality']]
    EVALUATION = [ROW['root'] for ROW in ENTRIES if not ROW['healthy_for_modality']]
    REPORT = assess(CALIBRATION, EVALUATION, MODALITY, OUTPUT/MODALITY)
    if REPORT['integrity_errors'] or REPORT['input_admitted'] or 'Threshold calibration requires the dedicated validation split' not in REPORT['reasons'] or 'Calibration and evaluation share a causal family or cohort' not in REPORT['reasons']:
        raise ValueError('Retained training-family calibration qualification changed')
    ADMISSION[MODALITY] = {'sha256': digest(OUTPUT/MODALITY/'report.json'), 'reasons': REPORT['reasons']}
    print(f'Calibration modality={MODALITY} admitted={REPORT["input_admitted"]} reasons={REPORT["reasons"]}', flush=True)
FIRST_ROOT, FIRST_DATASET = DATASETS[0]
INVALID = copy.deepcopy(FIRST_DATASET[0])
next(SLOT for SLOT in INVALID['observations'] if SLOT is not None)['event_label'] = 'restricted'
CHECKS = {
    'producer_output_overlap': lambda: export(BUNDLE, SHA, REVIEW, BUNDLE/'refused'),
    'bundle_identity': lambda: export(BUNDLE, '0'*len(SHA), REVIEW, OUTPUT/'bad_bundle'),
    'review_identity': lambda: export(BUNDLE, SHA, BUNDLE/'bundle.json', OUTPUT/'bad_review'),
    'unexpected_observation_field': lambda: project(INVALID, FIRST_DATASET.episodes[0], FIRST_ROOT, {}),
    'ineligible_scoring': lambda: checked_admission(OUTPUT/'radiation/report.json'),
}
for NAME, CHECK in CHECKS.items():
    try:
        CHECK()
    except ValueError as ERROR:
        REFUSALS.append({'check': NAME, 'rejected': True, 'error': str(ERROR)})
    else:
        raise ValueError(f'Expected refusal did not occur: {NAME}')
write(OUTPUT/'refusals.json', REFUSALS)
PHASES['admission_and_refusals_s'] = time.monotonic()-PHASE_STARTED
print(f'Observation refusals={len(REFUSALS)} scoring_executed=False', flush=True)

# %% [markdown]
# ## 6. Findings & Conclusion
# #### 6.1 Prepared Inputs & Remaining Calibration
# Retain complete observation-only inputs and measured metadata execution costs. Obtain a separately enrolled healthy validation family before fitting a threshold. Keep rendered visibility, empirical timing/error criteria, independent-recipient execution and final delivery separately qualified.

# %%
# Bind all proof artifacts without upgrading unknown labels or scientific acceptance.
if SOURCE != source_identity():
    raise ValueError('Observation source changed during proof')
USAGE = resource.getrusage(resource.RUSAGE_SELF)
PROOF = {'schema': 'g2_portable_observation_proof_v1', 'job': JOB, 'implementation': SOURCE,
         'configuration_sha256': digest(CONFIG), 'bundle_manifest_sha256': SHA, 'review_sha256': digest(REVIEW),
         'collection_sha256': digest(OUTPUT/'observations/receipt.json'), 'manifest_sha256': digest(OUTPUT/'observations/manifest.json'),
         'streams': STREAMS, 'decisions': CHECKED, 'denied_producer_roots': SETTINGS['denied_roots'],
         'admission': ADMISSION, 'refusals_sha256': digest(OUTPUT/'refusals.json'), 'phases': PHASES,
         'elapsed_s': time.monotonic()-STARTED, 'peak_rss_kib': USAGE.ru_maxrss, 'cpu_user_s': USAGE.ru_utime,
         'cpu_system_s': USAGE.ru_stime, 'forbidden_fields': 0, 'observable_ns': None,
         'observability_measured': False, 'threshold_frozen': False, 'scientific_acceptance': False}
write(OUTPUT/'verification.json', PROOF)
print(f'Observation proof complete decisions={CHECKED} streams={len(STREAMS)} elapsed_s={PROOF["elapsed_s"]} phases={PHASES} peak_rss_kib={PROOF["peak_rss_kib"]} proof={OUTPUT/"verification.json"}', flush=True)
