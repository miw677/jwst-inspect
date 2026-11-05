# %% [markdown]
# # 1. Healthy Exposure Catalogue
# Enroll the complete source-measured exposure catalogue before capture. Preserve the existing split policy and every prior family, group reversed lighting pairs, and retain native launch prerequisites explicitly.
#
# ## Contents
# - [2. Inputs & Preparation](#2-inputs--preparation)
# - [3. Lineage & Refusals](#3-lineage--refusals)
# - [4. Findings & Conclusion](#4-findings--conclusion)

# %% [markdown]
# ## 2. Inputs & Preparation
# #### 2.1 Prospective Metadata Only
# Run source hashing, catalogue construction and registry verification in a CPU allocation. Generate no images, trajectories, detector samples or numerical arrays.

# %%
# Bind the real control plan and original registry before prospective preparation.
import copy  # isolated real-registry corruption
import os  # configuration paths
from pathlib import Path  # evidence locations
import resource  # process usage
import sys  # source imports
import time  # measured duration
from tqdm import tqdm  # catalogue audit progress

REPO = Path(os.environ['G2_EXPOSURE_REPO']).resolve()
CONFIG = Path(os.environ['G2_EXPOSURE_CONFIG']).resolve()
OUTPUT = Path(os.environ['G2_EXPOSURE_OUTPUT']).resolve()
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from exposure_catalogue import build_registry, digest, load_json, prepare, validate_registry, write, scenarios  # actual preparation
if os.environ.get('RUN_MODE', 'full') != 'full' or OUTPUT.exists():
    raise ValueError('Require full mode and a fresh scheduled proof')
SETTINGS = load_json(CONFIG)
BEFORE = digest(SETTINGS['previous_registry'])
SOURCE = digest(REPO/'benchmark/src/experiments/exposure_catalogue.py')
OUTPUT.mkdir(parents=True)
print(f'Calibration proof job={JOB} output={OUTPUT} classification=CPU_metadata_and_hashes', flush=True)
RESULT = prepare(SETTINGS['plan'], SETTINGS['previous_registry'], OUTPUT/'preparation', SETTINGS['assets'])
print(f'Prospective preparation families={len(RESULT["families"])} validation={len(RESULT["validation_families"])}', flush=True)

# %% [markdown]
# ## 3. Lineage & Refusals
# #### 3.1 Preserve Prior Assignments
# Verify the complete declared candidate set, prior-family identity and reversed-pair grouping. Reject edited split assignments and attempted re-preparation over an existing output. Report planned ancestry separately from empirical independence.

# %%
# Audit real registry output and exercise refusals on isolated copies.
REGISTRY = load_json(OUTPUT/'preparation/registry.json')
PREVIOUS = load_json(SETTINGS['previous_registry'])
validate_registry(REGISTRY)
FAMILIES = {row['family_id']: row for row in REGISTRY['families']}
if any(FAMILIES[row['family_id']] != row for row in PREVIOUS['families']) or REGISTRY['policy'] != PREVIOUS['policy']:
    raise ValueError('Calibration preparation changed a prior family or policy')
GROUPS = {}
ACTUAL = set()
CAMPAIGN = load_json(OUTPUT/'preparation/campaign.json')
EXPOSURE = load_json(CAMPAIGN['sources']['exposure']['path'])
ORIGINAL_SETTINGS = load_json(CAMPAIGN['sources']['settings']['path'])
EXPECTED = set()
for ORDER, EXPOSURES, VARIED, POINT in scenarios(EXPOSURE):
    EXPECTED.add((ORDER, tuple(sorted(EXPOSURES.items())), VARIED, POINT['index']))
for ROW in tqdm(RESULT['families'], desc='Exposure audit', unit='family'):
    SPEC = load_json(ROW['configuration'])
    FAMILY = FAMILIES[ROW['family_id']]
    if any(SPEC['factors'].values()) or FAMILY['assignment_timing'] != 'pre_generation':
        raise ValueError('Calibration is not prospectively healthy')
    OVERRIDE = SPEC['exposure_override']
    ORDER = tuple(SPEC['protocol_template']['arms'][role] for role in sorted(SPEC['protocol_template']['arms']))
    ACTUAL.add((ORDER, tuple(sorted(OVERRIDE['by_preset'].items())), OVERRIDE['varied_preset'], OVERRIDE['published_point']['index']))
    if SPEC['settings_template'] != ORIGINAL_SETTINGS:
        raise ValueError('Native mission fidelity changed')
    POINTS = EXPOSURE['presets'][OVERRIDE['varied_preset']]['ladder']['points']
    if OVERRIDE['published_point'] not in POINTS or OVERRIDE['source_sha256'] != CAMPAIGN['sources']['exposure']['sha256']:
        raise ValueError('Exposure candidate lost measured provenance')
    GROUPS.setdefault(ROW['experiment'], set()).add((FAMILY['component_id'], FAMILY['role']))
    if digest(ROW['configuration']) != FAMILY['generation_profile_sha256']:
        raise ValueError('Exposure family configuration changed')
if ACTUAL != EXPECTED or len(ACTUAL) != len(RESULT['families']) or any(len(VALUES) != 1 for VALUES in GROUPS.values()):
    raise ValueError('Complete measured census or reversed-pair co-location differs')
CATALOGUE = load_json(OUTPUT/'preparation/catalogue.json')
if build_registry(CATALOGUE, PREVIOUS['policy'], previous=PREVIOUS) != REGISTRY:
    raise ValueError('Frozen catalogue does not reproduce allocation')
CORRUPT = copy.deepcopy(REGISTRY)
CORRUPT['families'][-1]['role'] = 'validation' if CORRUPT['families'][-1]['role'] != 'validation' else 'train'
REMOVED = copy.deepcopy(CATALOGUE)
REMOVED['families'] = [row for row in REMOVED['families'] if row['family_id'] != PREVIOUS['families'][0]['family_id']]
DUPLICATE = copy.deepcopy(EXPOSURE)
PRESET = next(iter(DUPLICATE['presets'].values()))
PRESET['ladder']['points'].append(copy.deepcopy(PRESET['ladder']['points'][0]))
REFUSALS = []
CHECKS = {'removed_prior_family': lambda: build_registry(REMOVED, PREVIOUS['policy'], previous=PREVIOUS),
          'duplicate_source_point': lambda: list(scenarios(DUPLICATE)),
          'forged_assignment': lambda: validate_registry(CORRUPT),
          'existing_output': lambda: prepare(SETTINGS['plan'], SETTINGS['previous_registry'], OUTPUT/'preparation', SETTINGS['assets'])}
for NAME, CHECK in CHECKS.items():
    try:
        CHECK()
    except ValueError as ERROR:
        REFUSALS.append({'check': NAME, 'rejected': True, 'error': str(ERROR)})
    else:
        raise ValueError(f'Invalid enrollment accepted: {NAME}')
write(OUTPUT/'refusals.json', REFUSALS)
REPEAT = prepare(SETTINGS['plan'], SETTINGS['previous_registry'], OUTPUT/'repeat', SETTINGS['assets'])
KEYS = ('family_id', 'role', 'component_id', 'split_seed', 'experiment')
if [{k: r[k] for k in KEYS} for r in RESULT['families']] != [{k: r[k] for k in KEYS} for r in REPEAT['families']]:
    raise ValueError('Repeated preparation changed identities or assignments')
print(f'Calibration verification families={len(RESULT["families"])} components={len(GROUPS)} prior_preserved=True refusals={len(REFUSALS)}', flush=True)

# %% [markdown]
# ## 4. Findings & Conclusion
# #### 4.1 Registered Candidates & Execution Limits
# Retain the actual policy assignments without renaming or reseeding candidates. A validation assignment reserves prospective membership; it does not prove native admission, independent generated observations, detector calibration or statistical sufficiency.

# %%
# Preserve measured preparation costs and all remaining launch prerequisites.
if digest(SETTINGS['previous_registry']) != BEFORE or digest(REPO/'benchmark/src/experiments/exposure_catalogue.py') != SOURCE:
    raise ValueError('Preparation source or original registry changed')
USAGE = resource.getrusage(resource.RUSAGE_SELF)
PROOF = {'schema': 'g2_exposure_catalogue_proof_v1', 'job': JOB, 'implementation_sha256': SOURCE,
         'configuration_sha256': digest(CONFIG), 'prior_registry_sha256': BEFORE,
         'preparation_sha256': digest(OUTPUT/'preparation/receipt.json'), 'registry_sha256': digest(OUTPUT/'preparation/registry.json'),
         'refusals_sha256': digest(OUTPUT/'refusals.json'), 'families': len(RESULT['families']), 'components': len(GROUPS),
         'validation_families': RESULT['validation_families'], 'prior_families': len(PREVIOUS['families']),
         'repeat_assignments_unchanged': True, 'prior_preserved': True, 'elapsed_s': time.monotonic()-STARTED,
         'cpu_user_s': USAGE.ru_utime, 'cpu_system_s': USAGE.ru_stime, 'peak_rss_kib': USAGE.ru_maxrss,
         'native_launch_ready': False, 'observations_generated': False, 'calibration_admitted': False}
write(OUTPUT/'verification.json', PROOF)
print(f'Calibration proof complete validation={len(PROOF["validation_families"])} elapsed_s={PROOF["elapsed_s"]} peak_rss_kib={PROOF["peak_rss_kib"]} remaining={RESULT["remaining"]}', flush=True)
