# %% [markdown]
# # 1. Native Exposure Admission
# Bind a previously enrolled healthy validation configuration to the native protocol parser and exported renderer adapter. Preserve the measured profile and distinguish configuration verification from GPU execution.
#
# ## Contents
# - [2. Sources & Enrollment](#2-sources--enrollment)
# - [3. Native Parser & Refusals](#3-native-parser--refusals)
# - [4. Findings & Conclusion](#4-findings--conclusion)

# %% [markdown]
# ## 2. Sources & Enrollment
# #### 2.1 Registered Configuration
# Select the first sorted validation family solely as a bounded integration example after the entire catalogue was assigned. Retain the full catalogue and all existing roles. Process configuration metadata and source hashes on the CPU partition without reading image buffers or generating observations.

# %%
# Resolve retained enrollment evidence and export the real pinned native parser.
import copy  # isolated real-record corruptions
import os  # scheduled configuration
from pathlib import Path  # source locations
import resource  # measured process costs
import sys  # private native imports
import tempfile  # unique private harness
import time  # measured duration

REPO = Path(os.environ['G2_EXPOSURE_ADMISSION_REPO']).resolve()
CONFIG = Path(os.environ['G2_EXPOSURE_ADMISSION_CONFIG']).resolve()
OUTPUT = Path(os.environ['G2_EXPOSURE_ADMISSION_OUTPUT']).resolve()
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/src/temporal'))
from native_exposure import configuration, digest, install, load_json, prepare, read_settings, verify  # actual admission
from native_temporal import admit  # existing native family gate
from prepare_live_delivery import prepare as export_harness  # pinned native exporter
from independent_controls import checked  # source integrity

if os.environ.get('RUN_MODE', 'full') != 'full' or OUTPUT.exists():
    raise ValueError('Require a fresh full scheduled configuration proof')
SETTINGS = load_json(CONFIG)
CAMPAIGN = Path(SETTINGS['campaign']).resolve()
RECEIPT = load_json(CAMPAIGN/'receipt.json')
REGISTRY = CAMPAIGN/'registry.json'
if digest(REGISTRY) != RECEIPT['registry_sha256']:
    raise ValueError('Prospective registry changed')
FAMILY_ID = sorted(RECEIPT['validation_families'])[0]
CANDIDATE = next(row for row in RECEIPT['families'] if row['family_id'] == FAMILY_ID)
DESCRIPTOR = Path(CANDIDATE['configuration'])
SOURCE_PROTOCOL = load_json(CAMPAIGN/'campaign.json')['sources']['plan']
PLAN = load_json(checked(SOURCE_PROTOCOL))
BEFORE = {str(path): digest(path) for path in (REGISTRY, DESCRIPTOR, Path(PLAN['sources']['profile']['path']))}
OUTPUT.mkdir(parents=True)
print(f'Exposure admission proof job={JOB} family={FAMILY_ID} classification=CPU_configuration_and_hashes output={OUTPUT}', flush=True)
ENROLLMENT = prepare(REGISTRY, FAMILY_ID, DESCRIPTOR, checked(PLAN['sources']['protocol']), OUTPUT/'run/native', OUTPUT/'binding', SETTINGS['assets'])
HARNESS_PARENT = REPO/'benchmark/.native-runtime'
HARNESS_PARENT.mkdir(parents=True, exist_ok=True)
HARNESS = Path(tempfile.mkdtemp(prefix='exposure_', dir=HARNESS_PARENT))
EXPORTED = export_harness(HARNESS, exposure=True, target_readback=True)
install(OUTPUT/'harness-reference.json', {'path': str(HARNESS), 'receipt_sha256': digest(HARNESS/'harness.json')})
sys.path.insert(0, str(HARNESS/'src/perception'))
from group3_pilot_inputs import read_protocol  # actual pinned native parser
print(f'Exposure native harness={HARNESS} files={len(EXPORTED["files"])} generated_images={False}', flush=True)

# %% [markdown]
# ## 3. Native Parser & Refusals
# #### 3.1 Exact Seed & Fidelity
# Read the prepared protocol through the actual exported native parser. Verify the exact registry seed and all unchanged mission settings, then exercise source and split refusals using isolated copies of retained records. Do not manufacture a successful native runtime admission.

# %%
# Verify real parser output and rejected mutations without starting the renderer.
FAMILY, SPEC = verify(ENROLLMENT)
SCENE = Path(ENROLLMENT['identity']['scene']['path']).parent
PROTOCOL, VALUES, POLICY = read_protocol(OUTPUT/'binding/protocol.json', SCENE)
EXPECTED = {k: v['value'] for k, v in SPEC['settings_template']['settings'].items()}
EXPECTED['seed'] = FAMILY['split_seed']
if VALUES != EXPECTED or PROTOCOL != SPEC['protocol_template']:
    raise ValueError('Native parser changed registered settings or protocol')
CHANGED_SEED = copy.deepcopy(ENROLLMENT)
CHANGED_SEED['identity']['seed'] = SPEC['settings_template']['settings']['seed']['value']
if CHANGED_SEED['identity']['seed'] == FAMILY['split_seed']:
    raise ValueError('Retained source seed cannot exercise a changed-seed refusal')
BAD_SPEC = copy.deepcopy(SPEC)
BAD_SPEC['exposure_override']['by_preset'][BAD_SPEC['exposure_override']['varied_preset']] = 0
install(OUTPUT/'changed-configuration.json', BAD_SPEC)
REGISTRY_DOCUMENT = load_json(REGISTRY)
HIDDEN = next(row for row in REGISTRY_DOCUMENT['families'] if row['role'] == 'final_hidden')
OLD_ADMISSION = load_json(checked(load_json(checked(SPEC['profile']))['source_admission']))
REFUSALS = []
CHECKS = {
    'source_seed_reuse': lambda: verify(CHANGED_SEED),
    'changed_exposure': lambda: configuration(REGISTRY, FAMILY_ID, OUTPUT/'changed-configuration.json'),
    'hidden_development': lambda: configuration(REGISTRY, HIDDEN['family_id'], DESCRIPTOR),
    'old_training_admission': lambda: admit(OUTPUT/'binding/enrollment.json', OUTPUT/'run/native', checked(SPEC['profile']), OLD_ADMISSION),
    'existing_binding': lambda: prepare(REGISTRY, FAMILY_ID, DESCRIPTOR, checked(PLAN['sources']['protocol']), OUTPUT/'run/native', OUTPUT/'binding', SETTINGS['assets']),
    'factorial_adapter_mix': lambda: export_harness(HARNESS, exposure=True, controls=True),
}
for NAME, CHECK in CHECKS.items():
    try:
        CHECK()
    except ValueError as ERROR:
        REFUSALS.append({'check': NAME, 'rejected': True, 'error': str(ERROR)})
    else:
        raise ValueError(f'Invalid native exposure input accepted: {NAME}')
install(OUTPUT/'refusals.json', REFUSALS)
install(OUTPUT/'parsed-settings.json', {'protocol': PROTOCOL, 'settings': VALUES, 'policy': POLICY.__dict__})
print(f'Native configuration verified seed={VALUES["seed"]} role={FAMILY["role"]} settings={len(VALUES)} refusals={len(REFUSALS)}', flush=True)

# %% [markdown]
# ## 4. Findings & Conclusion
# #### 4.1 Configuration Proof & Runtime Limits
# Retain source hashes, actual parser results and all refusal messages. This proof establishes prepared configuration integrity; GPU readback, healthy telemetry realization, new workload measurements and complete trajectories remain outstanding.

# %%
# Record unchanged inputs and distinguish configuration completion from native execution.
if any(digest(path) != sha for path, sha in BEFORE.items()):
    raise ValueError('Preparation changed prior registry, descriptor or measured profile')
USAGE = resource.getrusage(resource.RUSAGE_SELF)
PROOF = {'schema': 'g2_exposure_admission_proof_v1', 'job': JOB, 'family_id': FAMILY_ID,
    'role': FAMILY['role'], 'seed': FAMILY['split_seed'], 'source_hashes': BEFORE,
    'enrollment_sha256': digest(OUTPUT/'binding/enrollment.json'), 'harness_sha256': digest(HARNESS/'harness.json'),
    'parsed_settings_sha256': digest(OUTPUT/'parsed-settings.json'), 'refusals_sha256': digest(OUTPUT/'refusals.json'),
    'native_parser_verified': True, 'original_inputs_unchanged': True, 'refusals': len(REFUSALS),
    'elapsed_s': time.monotonic()-STARTED, 'cpu_user_s': USAGE.ru_utime, 'cpu_system_s': USAGE.ru_stime,
    'peak_rss_kib': USAGE.ru_maxrss, 'renderer_executed': False, 'renderer_readback_verified': False,
    'full_flight_ready': False, 'calibration_admitted': False}
install(OUTPUT/'verification.json', PROOF)
print(f'Exposure admission complete parser_verified={True} elapsed_s={PROOF["elapsed_s"]} peak_rss_kib={PROOF["peak_rss_kib"]} renderer_executed={False} proof={OUTPUT/"verification.json"}', flush=True)
