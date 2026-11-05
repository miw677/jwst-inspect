# %% [markdown]
# # 1. Retained Pair Diagnostic
# Record the actual pairing refusal and compare existing producer summaries for G2-18. This scheduled CPU stage reads retained metadata and hashes only; it opens no image buffers or tensors and grants no acceptance.
#
# ## Contents
# - [2. Bound Evidence](#2-bound-evidence)
# - [3. Acceptance Refusal](#3-acceptance-refusal)
# - [4. Monitoring Failure](#4-monitoring-failure)
# - [5. Episode Comparison](#5-episode-comparison)
# - [6. Diagnostic Receipt](#6-diagnostic-receipt)

# %% [markdown]
# ## 2. Bound Evidence
# #### 2.1 Original Verification Jobs
# Preserve each validation's source, executed notebook, scheduler outcome and failed checks. Use a new diagnostic output without modifying either captured trajectory or the accepted comparison path.

# %%
# Verify queued source and bind the original receipts and executed proofs.
import os  # explicit scheduled inputs
import sys  # personal source imports
import csv  # retained scalar summaries
import hashlib  # source verification before imports
import json  # source and receipt metadata
import time  # diagnostic elapsed time
from pathlib import Path  # bound evidence paths
REPO = Path(os.environ['G2_PAIR_REPO']).resolve()
RECOVERED = Path(os.environ['G2_PAIR_RECOVERED']).resolve()
COUNTERPART = Path(os.environ['G2_PAIR_COUNTERPART']).resolve()
RECOVERY = Path(os.environ['G2_PAIR_RECOVERY_PROOF']).resolve()
OUTPUT = Path(os.environ['G2_PAIR_OUTPUT']).resolve()
SOURCE_MANIFEST = Path(os.environ['G2_PAIR_SOURCE_MANIFEST']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
STARTED = time.monotonic()
if not os.environ.get('SLURM_JOB_ID') or RUN_MODE != 'full':
    raise ValueError('Retained diagnostic requires a scheduled full-mode metadata job')
SOURCE_FILES = json.loads(SOURCE_MANIFEST.read_text())
for SOURCE_PATH, CHECKSUM in SOURCE_FILES.items():
    if hashlib.sha256(Path(SOURCE_PATH).read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError(f'Queued diagnostic source changed: {SOURCE_PATH}')
sys.path[:0] = [str(REPO/'benchmark/src/experiments'), str(REPO/'benchmark/src/temporal')]
from retained_recovered_pair import run, proof_root, executed, checked  # unchanged admission and proof checks
from full_flight_launch import digest, load, write, refusal  # atomic metadata and allowed roots
REFERENCES = {str(Path(path).resolve()): checksum for path, checksum in SOURCE_FILES.items()}
checked(SOURCE_MANIFEST, digest(SOURCE_MANIFEST), REFERENCES)
ARMS = [load(path) for path in (RECOVERED, COUNTERPART)]
RECOVERY_RECORD = load(RECOVERY)
ROOTS = [proof_root(path, 'G2_ARM_VALIDATION_OUTPUT', arm['role']) for path, arm in zip((RECOVERED, COUNTERPART), ARMS, strict=True)]
ROOTS.append(proof_root(RECOVERY, 'G2_RECOVERY_OUTPUT', ARMS[0]['role']))
PROTECTED = ROOTS + [Path(arm['native']).parents[1] for arm in ARMS]
if OUTPUT.exists() or refusal(OUTPUT) or any(OUTPUT == root or root in OUTPUT.parents or OUTPUT in root.parents for root in PROTECTED):
    raise ValueError('Diagnostic output must be a fresh authorized directory outside retained evidence')
print(f'Diagnostic proof verification receipts={[str(path) for path in (RECOVERED, COUNTERPART, RECOVERY)]} output={OUTPUT}', flush=True)
for RECEIPT_PATH, DOCUMENT in zip((RECOVERED, COUNTERPART, RECOVERY), [*ARMS, RECOVERY_RECORD], strict=True):
    checked(RECEIPT_PATH, digest(RECEIPT_PATH), REFERENCES)
    for DEPENDENCY, CHECKSUM in DOCUMENT['dependencies'].items():
        checked(DEPENDENCY, CHECKSUM, REFERENCES)
PROOFS = [executed(root, REFERENCES) for root in ROOTS]
if RECOVERY_RECORD['original_validation'] != {'path': str(RECOVERED), 'sha256': digest(RECOVERED)}:
    raise ValueError('Scoped recovery belongs to another original validation')
for ROOT, ARM in zip(ROOTS[:len(ARMS)], ARMS, strict=True):
    ENVIRONMENT = load(ROOT/'submission.json')['environment']
    MANIFEST = Path(ENVIRONMENT['G2_ARM_VALIDATION_SOURCE_MANIFEST'])
    checked(MANIFEST, digest(MANIFEST), REFERENCES)
    VALIDATOR = Path(ENVIRONMENT['G2_ARM_VALIDATION_REPO'])/'benchmark/src/experiments/independent_arm_validation.py'
    if load(MANIFEST).get(str(VALIDATOR)) != ARM['implementation_sha256']:
        raise ValueError('Retained validator differs from its executed source manifest')
    checked(VALIDATOR, ARM['implementation_sha256'], REFERENCES)
print(f'Diagnostic proofs complete jobs={[proof["job"] for proof in PROOFS]} arm_checks={[arm["checks"] for arm in ARMS]}', flush=True)

# %% [markdown]
# ## 3. Acceptance Refusal
# #### 3.1 Exercise The Unchanged Gate
# Require the production comparison to reject the actual incomplete validation. An unexpected acceptance or a different refusal stops this diagnostic.

# %%
# Retain the exact refusal without changing the original checks or policies.
OUTPUT.mkdir(parents=True, exist_ok=False)
try:
    run(RECOVERED, COUNTERPART, RECOVERY, OUTPUT/'strict-pair')
except ValueError as ERROR:
    if str(ERROR) != 'Complete counterpart has unresolved independent validation failures':
        raise
    REJECTION = {'type': type(ERROR).__name__, 'message': str(ERROR), 'pair_ready': False,
                 'implementation': {'path': str(REPO/'benchmark/src/experiments/retained_recovered_pair.py'),
                                    'sha256': digest(REPO/'benchmark/src/experiments/retained_recovered_pair.py')}}
else:
    raise RuntimeError('Incomplete counterpart unexpectedly passed the production pairing gate')
if (OUTPUT/'strict-pair').exists():
    raise ValueError('Production refusal unexpectedly wrote comparison artifacts')
write(OUTPUT/'rejection.json', REJECTION)
print(f'Production pairing refused type={REJECTION["type"]} reason={REJECTION["message"]} pair_ready={REJECTION["pair_ready"]}', flush=True)

# %% [markdown]
# ## 4. Monitoring Failure
# #### 4.1 Recorded Limits & Missing Coverage
# Report the retained monitoring verdict and its failed selected readings. Keep collector coverage, driver freshness and successful sampler cleanup separate; do not reinterpret missing counters or change the policy.

# %%
# Extract a compact summary from the checksum-bound failed activity report.
ACTIVITY_PATH = COUNTERPART.parent/'activity.json'
checked(ACTIVITY_PATH, ARMS[1]['dependencies'][str(ACTIVITY_PATH)], REFERENCES)
ACTIVITY = load(ACTIVITY_PATH)
NVML = ACTIVITY['nvml']
checked(NVML['source']['path'], NVML['source']['sha256'], REFERENCES)
if ARMS[1]['checks']['original_activity'] is not False or NVML['qualified'] is not False:
    raise ValueError('Diagnostic requires the actual retained activity rejection')
BAD = [{'source_line': index+1, **row} for index, row in enumerate(NVML['readings'])
       if row['status'] != 'available' and any(phase['begin_ns'] <= row['query_ns'] <= phase['end_ns'] for phase in NVML['phases'])]
GAPS = []
for PHASE in NVML['phases']:
    ACTIVE = [row for row in NVML['readings'] if PHASE['begin_ns'] <= row['query_ns'] <= PHASE['end_ns']]
    BOUNDARIES = [PHASE['begin_ns'], *[row['query_ns'] for row in ACTIVE], PHASE['end_ns']]
    GAPS.extend({'role': PHASE['role'], 'begin_ns': left, 'end_ns': right, 'gap_s': (right-left)/1e9}
                for left, right in zip(BOUNDARIES, BOUNDARIES[1:]) if (right-left)/1e9 > NVML['collector_gap_limit_s'])
MONITORING = {'source': {'path': str(ACTIVITY_PATH), 'sha256': digest(ACTIVITY_PATH)},
              'native_queries': NVML['source'], 'policy': NVML['policy'], 'qualified': NVML['qualified'],
              'sampler_completed': ACTIVITY['sampler_completed'], 'sampler_failure': ACTIVITY['sampler_failure'],
              'collector_coverage': NVML['collector_coverage'], 'driver_freshness': NVML['driver_freshness'],
              'phases': NVML['phases'], 'bad_selected_rows': BAD, 'coverage_gaps': GAPS,
              'pair_ready': False, 'policy_changed': False}
write(OUTPUT/'monitoring.json', MONITORING)
print(f'Retained monitoring policy={MONITORING["policy"]} sampler_completed={MONITORING["sampler_completed"]} bad_selected_rows={len(BAD)} coverage_gaps={len(GAPS)}', flush=True)
for RECORD in [*BAD, *GAPS]:
    print(f'Monitoring failure evidence={json.dumps(RECORD, sort_keys=True)}', flush=True)

# %% [markdown]
# ## 5. Episode Comparison
# #### 5.1 Original Producer Summaries
# Bind the selected summary files to their original native inventories, align episode identity and seed, and compare every producer column. The role named healthy_control remains a lighting arm of the enrolled factorial case, not a new background-only family.

# %%
# Compare existing scalar episode records without opening capture buffers.
TABLES, INVENTORY_BINDINGS = [], []
for ARM in ARMS:
    NATIVE = Path(ARM['native']).resolve()
    EPISODES = NATIVE/ARM['role']/'native/episodes.csv'
    INVENTORY = Path(ARM['inventory'])
    checked(INVENTORY, ARM['dependencies'][str(INVENTORY)], REFERENCES)
    with INVENTORY.open() as STREAM:
        MATCHES = [row for row in csv.DictReader(STREAM) if row['path'] == str(EPISODES.relative_to(NATIVE))]
    if len(MATCHES) != 1 or EPISODES.is_symlink() or not EPISODES.resolve().is_relative_to(NATIVE) or EPISODES.stat().st_size != int(MATCHES[0]['bytes']):
        raise ValueError('Episode summary differs from its unique native inventory entry')
    checked(EPISODES, MATCHES[0]['sha256'], REFERENCES)
    INVENTORY_BINDINGS.append({'inventory': str(INVENTORY), 'entry': MATCHES[0], 'episode_summary': str(EPISODES)})
    with EPISODES.open() as STREAM:
        TABLES.append(list(csv.DictReader(STREAM)))
if not TABLES[0] or len(TABLES[0]) != len(TABLES[1]):
    raise ValueError('Episode summary counts differ or are empty')
ROWS = []
for LEFT, RIGHT in zip(*TABLES, strict=True):
    if LEFT.keys() != RIGHT.keys() or any(LEFT[key] != RIGHT[key] for key in ('episode_id', 'seed')):
        raise ValueError('Episode identity, seed or summary columns differ')
    ROWS.extend([f'episode_{LEFT["episode_id"]}/{key}', LEFT[key], RIGHT[key]] for key in LEFT)
TEMP = OUTPUT/'comparison.csv.tmp'
with TEMP.open('x', newline='') as STREAM:
    WRITER = csv.writer(STREAM)
    WRITER.writerow(['metric', *[arm['role'] for arm in ARMS]])
    WRITER.writerows(ROWS)
TEMP.replace(OUTPUT/'comparison.csv')
for ARM, TABLE in zip(ARMS, TABLES, strict=True):
    for EPISODE in TABLE:
        print(f'Retained producer outcome role={ARM["role"]} native_job={ARM["job"]} values={json.dumps(EPISODE, sort_keys=True)}', flush=True)
print(f'Diagnostic comparison episodes={len(TABLES[0])} fields={len(ROWS)} equal_fields={sum(left == right for _, left, right in ROWS)} csv={OUTPUT/"comparison.csv"} pair_ready={False}', flush=True)

# %% [markdown]
# ## 6. Diagnostic Receipt
# #### 6.1 Preserve Acceptance Boundaries
# Retain the actual refusal, original checks, proof jobs, monitoring exception and inventory-bound scalar comparison. This diagnostic establishes neither accepted pairing nor full-mission or continuous-safety acceptance.

# %%
# Bind only the new diagnostic metadata and report its explicit limitations.
for NAME in ('rejection.json', 'monitoring.json', 'comparison.csv'):
    checked(OUTPUT/NAME, digest(OUTPUT/NAME), REFERENCES)
REPORT = {'schema': 'g2_retained_pair_diagnostic_v1', 'job': os.environ['SLURM_JOB_ID'],
          'rejection': REJECTION, 'proofs': PROOFS, 'inventory_bindings': INVENTORY_BINDINGS,
          'arms': [{'receipt': str(path), 'job': arm['job'], 'role': arm['role'], 'checks': arm['checks'],
                    'failures': arm['failures'], 'scheduler': arm['scheduler'], 'identity': arm['identity'],
                    'mission_success': arm['mission_success']} for path, arm in zip((RECOVERED, COUNTERPART), ARMS, strict=True)],
          'original_scoped_recovery_checks': RECOVERY_RECORD['checks'],
          'original_scoped_recovery_accepted': RECOVERY_RECORD['scoped_capture_reuse_accepted'],
          'episodes': len(TABLES[0]), 'compared_fields': len(ROWS), 'equal_fields': sum(left == right for _, left, right in ROWS),
          'dependencies': REFERENCES, 'elapsed_s': time.monotonic()-STARTED,
          'pair_ready': False, 'scientific_acceptance': False, 'full_mission_accepted': False,
          'continuous_safety_proven': False, 'policy_changed': False,
          'qualification': 'Executed production refusal and retained scalar comparison only; original validation and monitoring verdicts remain unchanged.'}
write(OUTPUT/'receipt.json', REPORT)
print(f'Diagnostic complete elapsed_s={REPORT["elapsed_s"]} pair_ready={REPORT["pair_ready"]} receipt={OUTPUT/"receipt.json"} monitoring={OUTPUT/"monitoring.json"} restart=retained_inputs', flush=True)
