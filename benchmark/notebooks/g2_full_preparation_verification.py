# %% [markdown]
# # 1. Full Preparation Verification
# Verify G2-18 full-capture generation and source compatibility against unchanged retained native attempts. Use scheduled CPU metadata execution: read source, JSON and hashes only, with no image decoding, renderer, model inference or numerical arrays. Keep full capture and scientific acceptance outstanding until a qualifying trajectory completes.
#
# ## Contents
# - [2. Sources & Template](#2-sources--template)
# - [3. Source Compatibility](#3-source-compatibility)
# - [4. Retained Refusals](#4-retained-refusals)
# - [5. Admission & Receipt](#5-admission--receipt)

# %% [markdown]
# ## 2. Sources & Template
# #### 2.1 Dedicated Full Capture
# Build the same template used by production preparation. Verify that the complete notebook compiles without inheriting probe measurement or phase-audit cells.

# %%
# Build the production full-capture notebook from its tracked source.
import ast  # source structure checks
import os  # declared proof paths
import sys  # personal source imports
import time  # elapsed time
from pathlib import Path  # immutable evidence paths
REPO = Path(os.environ['G2_PREPARATION_REPO']).resolve()
INPUT = Path(os.environ['G2_PREPARATION_INPUT']).resolve()
OUTPUT = Path(os.environ['G2_PREPARATION_OUTPUT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
STARTED = time.monotonic()
sys.path[:0] = [str(REPO/'benchmark/src/experiments'), str(REPO/'benchmark/src/temporal')]
from full_flight_launch import digest, load, write  # metadata evidence
from separate_arm_capture import build, finalize, runtime_bindings  # production full-capture path
from separate_arm_compatibility import run as compatibility  # exact source compatibility
from separate_arm_full import prepare  # production full-run admission
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Preparation verification requires scheduled full-mode metadata execution')
INPUTS = load(INPUT)
IDENTITY_PATH = Path(os.environ['G2_PREPARATION_NOTEBOOK']).parent/'source-identity.json'
FROZEN = load(IDENTITY_PATH)
EXECUTED_NOTEBOOK = Path(os.environ['G2_PREPARATION_NOTEBOOK']).resolve()
for NAME, CHECKSUM in FROZEN['files'].items():
    if Path(NAME).resolve() != EXECUTED_NOTEBOOK and digest(NAME) != CHECKSUM:
        raise ValueError(f'Preparation verification input changed before execution: {NAME}')
BOUND_RUNTIME = runtime_bindings(REPO, load(Path(INPUTS['normal'])/'submission.json')['environment']['G2_OPERATING_REPO'])
OUTPUT.mkdir(parents=True, exist_ok=False)
write(OUTPUT/'runtime-bindings.json', BOUND_RUNTIME)
GENERATED = OUTPUT/'generated'
GENERATED.mkdir()
TEMPLATE = build(GENERATED)
SOURCE = (GENERATED/'evidence.py').read_text()
TREE = ast.parse(SOURCE)
compile(TREE, str(GENERATED/'evidence.py'), 'exec')
NAMES = {node.id for node in ast.walk(TREE) if isinstance(node, ast.Name)}
if {'MEASUREMENT', 'PHASES', 'COUNTERS', 'measure_arm', 'audit_phases'} & NAMES:
    raise ValueError('Probe-only diagnostic cells leaked into the full-capture template')
if digest(TEMPLATE) != digest(GENERATED/'evidence.py'):
    raise ValueError('Generated full notebook differs from the tracked template')
CODE_CELLS = [cell for cell in load(GENERATED/'evidence.ipynb')['cells'] if cell['cell_type'] == 'code']
for CELL in CODE_CELLS:
    compile(''.join(CELL['source']), str(GENERATED/'evidence.ipynb'), 'exec')
print(f'Production template built source={TEMPLATE} code_cells={len(CODE_CELLS)} probe_only_symbols={sorted(NAMES & {"MEASUREMENT", "PHASES", "COUNTERS"})} full_capture_executed={False}', flush=True)

# %% [markdown]
# ## 3. Source Compatibility
# #### 3.1 Retained Native Proof
# Verify the current measured harness against the original trajectory. Keep the fault proof scoped to the unchanged monitoring path it actually exercised.

# %%
# Check supported source transformations and refuse an actual unsupported paired harness.
os.environ['G2_SEPARATE_SAMPLER_NORMAL'] = INPUTS['normal']
os.environ['G2_SEPARATE_SAMPLER_FAULT'] = INPUTS['fault']
COMPATIBILITY = compatibility(INPUTS['original'], INPUTS['normal'], OUTPUT/'compatibility')
if not COMPATIBILITY['compatible_source'] or COMPATIBILITY['pair_ready']:
    raise ValueError('Source compatibility made an incorrect acceptance claim')
try:
    compatibility(INPUTS['original'], INPUTS['original'], OUTPUT/'paired-harness')
except ValueError as ERROR:
    UNSUPPORTED = str(ERROR)
else:
    raise ValueError('A paired harness incorrectly passed separate-arm compatibility')
print(f'Source compatibility supported={COMPATIBILITY["compatible_source"]} paired_harness_refused={UNSUPPORTED} pair_ready={COMPATIBILITY["pair_ready"]}', flush=True)

# %% [markdown]
# ## 4. Retained Refusals
# #### 4.1 Horizon & Cleanup
# Exercise the production finalizer against an actual complete horizon with failed monitoring and an actual successful short probe. Preserve both failures and their input hashes without changing retained captures.

# %%
# Retain the independent reasons these native attempts cannot pass full-capture completion.
REFUSALS = {}
for LABEL, KEY in (('full', 'full'), ('probe', 'normal')):
    NATIVE = Path(INPUTS[KEY])/'run/native'
    ROLE = load(NATIVE/'arm-result.json')['role']
    RECEIPT_PATH = OUTPUT/(LABEL+'-capture.json')
    try:
        finalize(NATIVE, ROLE, RECEIPT_PATH)
    except ValueError as ERROR:
        RESULT = load(RECEIPT_PATH)
        REFUSALS[LABEL] = {'error': str(ERROR), 'checks': RESULT['checks'], 'path': str(RECEIPT_PATH), 'sha256': digest(RECEIPT_PATH)}
    else:
        raise ValueError(f'Retained {LABEL} incorrectly passed full-capture completion')
if not REFUSALS['full']['checks']['full_horizon'] or REFUSALS['full']['checks']['sampler_cleanup']:
    raise ValueError('Complete retained capture did not exercise failed sampler cleanup')
if REFUSALS['probe']['checks']['full_horizon'] or not REFUSALS['probe']['checks']['sampler_cleanup']:
    raise ValueError('Clean retained probe did not exercise incomplete horizon')
print(f'Retained capture refusals={REFUSALS} captures_modified={False}', flush=True)

# %% [markdown]
# ## 5. Admission & Receipt
# #### 5.1 Preserve The Failed Ladder
# Run production preparation against the retained current ladder and require its refusal before any full submission. Bind every verification output and leave successful full-capture execution unclaimed.

# %%
# Exercise unchanged production admission and retain the complete verification receipt.
try:
    prepare([Path(path) for path in INPUTS['points']], INPUTS['original'], OUTPUT/'full-preparation')
except ValueError as ERROR:
    ADMISSION = str(ERROR)
else:
    raise ValueError('The failed retained ladder incorrectly prepared a full capture')
if not ADMISSION.startswith('Separate arm measurement failed or changed:'):
    raise ValueError(f'Preparation failed for an unexpected reason: {ADMISSION}')
for NAME, CHECKSUM in FROZEN['files'].items():
    if Path(NAME).resolve() != EXECUTED_NOTEBOOK and digest(NAME) != CHECKSUM:
        raise ValueError(f'Preparation verification input changed during execution: {NAME}')
SOURCES = [INPUT, TEMPLATE, IDENTITY_PATH, Path(__file__) if '__file__' in globals() else Path(os.environ['G2_PREPARATION_NOTEBOOK']).with_suffix('.py')]
SOURCES += [REPO/'benchmark/src/experiments'/name for name in ('separate_arm_capture.py', 'separate_arm_full.py', 'separate_arm_compatibility.py', 'measured_arm_compatibility.py', 'sampler_source_compatibility.py', 'separate_arm_ladder.py')]
FILES = [path for path in OUTPUT.rglob('*') if path.is_file()]
RECEIPT = {'schema': 'g2_full_preparation_verification_v1', 'job_id': os.environ['SLURM_JOB_ID'],
           'checks': {'source_unchanged_during_proof': True, 'dedicated_template_built': True, 'current_source_compatible': COMPATIBILITY['compatible_source'],
                      'paired_harness_refused': bool(UNSUPPORTED), 'full_sampler_failure_refused': not REFUSALS['full']['checks']['sampler_cleanup'],
                      'probe_horizon_refused': not REFUSALS['probe']['checks']['full_horizon'], 'failed_ladder_refused': bool(ADMISSION)},
           'capture_refusals': REFUSALS, 'ladder_refusal': ADMISSION,
           'sources': {str(path): digest(path) for path in SOURCES}, 'files': {str(path): digest(path) for path in FILES},
           'elapsed_s': time.monotonic()-STARTED, 'full_capture_executed': False, 'submitted': False,
           'full_mission_accepted': False, 'pair_ready': False}
write(OUTPUT/'receipt.json', RECEIPT)
print(f'Preparation verification complete checks={RECEIPT["checks"]} elapsed_s={RECEIPT["elapsed_s"]} receipt={OUTPUT/"receipt.json"} submitted={RECEIPT["submitted"]}', flush=True)
