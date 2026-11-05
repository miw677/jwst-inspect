# %% [markdown]
# # 1. Healthy Calibration Enrollment
# Enroll the complete source-backed nuisance catalogue before capture. Preserve the existing split policy and every prior family, group reversed lighting pairs, and retain native launch prerequisites explicitly.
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

REPO = Path(os.environ['G2_CALIBRATION_REPO']).resolve()
CONFIG = Path(os.environ['G2_CALIBRATION_CONFIG']).resolve()
OUTPUT = Path(os.environ['G2_CALIBRATION_OUTPUT']).resolve()
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from calibration_families import build_registry, digest, load_json, prepare, validate_registry, write  # actual preparation
if os.environ.get('RUN_MODE', 'full') != 'full' or OUTPUT.exists():
    raise ValueError('Require full mode and a fresh scheduled proof')
SETTINGS = load_json(CONFIG)
BEFORE = digest(SETTINGS['previous_registry'])
SOURCE = digest(REPO/'benchmark/src/experiments/calibration_families.py')
OUTPUT.mkdir(parents=True)
print(f'Calibration proof job={JOB} output={OUTPUT} classification=CPU_metadata_and_hashes', flush=True)
RESULT = prepare(SETTINGS['plan'], SETTINGS['previous_registry'], OUTPUT/'preparation', SETTINGS['assets'])
print(f'Prospective preparation families={len(RESULT["families"])} validation={RESULT["validation_families"]}', flush=True)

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
PAIRS = set()
for ROW in RESULT['families']:
    SPEC = load_json(ROW['configuration'])
    FAMILY = FAMILIES[ROW['family_id']]
    if any(SPEC['factors'].values()) or FAMILY['assignment_timing'] != 'pre_generation':
        raise ValueError('Calibration is not prospectively healthy')
    PAIR = tuple(sorted(SPEC['protocol']['arms'].values()))
    PAIRS.add(tuple(SPEC['protocol']['arms'].items()))
    GROUPS.setdefault(PAIR, set()).add((FAMILY['component_id'], FAMILY['role']))
    if digest(ROW['configuration']) != FAMILY['generation_profile_sha256']:
        raise ValueError('Calibration family configuration changed')
CAMPAIGN = load_json(OUTPUT/'preparation/campaign.json')
EXPECTED = len(CAMPAIGN['presets'])*(len(CAMPAIGN['presets'])-1)-len(CAMPAIGN['excluded_training_pair'])
if len(PAIRS) != EXPECTED or any(len(VALUES) != 1 for VALUES in GROUPS.values()):
    raise ValueError('Candidate census or reversed-pair co-location differs')
CORRUPT = copy.deepcopy(REGISTRY)
CORRUPT['families'][-1]['role'] = 'validation' if CORRUPT['families'][-1]['role'] != 'validation' else 'train'
REFUSALS = []
CHECKS = {'forged_assignment': lambda: validate_registry(CORRUPT),
          'existing_output': lambda: prepare(SETTINGS['plan'], SETTINGS['previous_registry'], OUTPUT/'preparation', SETTINGS['assets'])}
for NAME, CHECK in CHECKS.items():
    try:
        CHECK()
    except ValueError as ERROR:
        REFUSALS.append({'check': NAME, 'rejected': True, 'error': str(ERROR)})
    else:
        raise ValueError(f'Invalid enrollment accepted: {NAME}')
write(OUTPUT/'refusals.json', REFUSALS)
print(f'Calibration verification families={len(RESULT["families"])} components={len(GROUPS)} prior_preserved=True refusals={len(REFUSALS)}', flush=True)

# %% [markdown]
# ## 4. Findings & Conclusion
# #### 4.1 Registered Candidates & Execution Limits
# Retain the actual policy assignments without renaming or reseeding candidates. A validation assignment reserves prospective membership; it does not prove native admission, independent generated observations, detector calibration or statistical sufficiency.

# %%
# Preserve measured preparation costs and all remaining launch prerequisites.
if digest(SETTINGS['previous_registry']) != BEFORE or digest(REPO/'benchmark/src/experiments/calibration_families.py') != SOURCE:
    raise ValueError('Preparation source or original registry changed')
USAGE = resource.getrusage(resource.RUSAGE_SELF)
PROOF = {'schema': 'g2_calibration_family_proof_v1', 'job': JOB, 'implementation_sha256': SOURCE,
         'configuration_sha256': digest(CONFIG), 'prior_registry_sha256': BEFORE,
         'preparation_sha256': digest(OUTPUT/'preparation/receipt.json'), 'registry_sha256': digest(OUTPUT/'preparation/registry.json'),
         'refusals_sha256': digest(OUTPUT/'refusals.json'), 'families': len(RESULT['families']), 'components': len(GROUPS),
         'validation_families': RESULT['validation_families'], 'prior_preserved': True, 'elapsed_s': time.monotonic()-STARTED,
         'cpu_user_s': USAGE.ru_utime, 'cpu_system_s': USAGE.ru_stime, 'peak_rss_kib': USAGE.ru_maxrss,
         'native_launch_ready': False, 'observations_generated': False, 'calibration_admitted': False}
write(OUTPUT/'verification.json', PROOF)
print(f'Calibration proof complete validation={PROOF["validation_families"]} elapsed_s={PROOF["elapsed_s"]} peak_rss_kib={PROOF["peak_rss_kib"]} remaining={RESULT["remaining"]}', flush=True)
