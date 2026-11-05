# %% [markdown]
# # 1. Flight Acceptance Evidence
# Aggregate real retained scheduler and receipt evidence while the simulator runs independently. This CPU-only stage opens metadata and hashes files; it does not decode images, operate on tensors, rerender scenes or recompute scientific metrics. Use the existing pinned frame-quality notebook requirements.
#
# ## Contents
# - [1.1 Inputs & Execution](#11-inputs--execution)
# - [1.2 Retained Reports](#12-retained-reports)
# - [1.3 Verification & Limits](#13-verification--limits)

# %% [markdown]
# ## 1.1 Inputs & Execution
# #### 1.1.1 Separate Attempts
# Supply actual attempt roots and a separate new output directory. Run this receipt-only verification on the CPU partition so the active native flight keeps its GPU grant. Preserve each report as a timestamped snapshot, never as a mutable live verdict.

# %%
# Resolve the real inputs and record the scheduled metadata environment.
import os  # supplied paths and run mode
import sys  # isolated source imports
import json  # receipt metadata
import time  # measured elapsed time
import subprocess  # scheduler-backed report verification
import importlib.metadata as metadata  # installed notebook versions
from pathlib import Path  # retained proof paths
from IPython.display import display  # compact metadata evidence
REPO = Path(os.environ['G2_ACCEPTANCE_REPO']).resolve()
OUTPUT = Path(os.environ['G2_ACCEPTANCE_OUTPUT']).resolve()
ATTEMPTS = json.loads(os.environ['G2_ACCEPTANCE_ATTEMPTS'])
COHORT = Path(os.environ['G2_ACCEPTANCE_COHORT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
STARTED = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from flight_acceptance import run, sha, write  # receipt aggregation and atomic proof
from cohort_acceptance import run_cohort  # explicit factorial selection
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID') or not ATTEMPTS:
    raise ValueError('Full acceptance evidence requires actual attempts and a scheduled metadata job')
VERSIONS = {name: metadata.version(name) for name in ('nbclient', 'nbformat', 'nbconvert', 'jupytext', 'ipykernel')}
print(f'Acceptance evidence start job={os.environ["SLURM_JOB_ID"]} python={sys.version} attempts={len(ATTEMPTS)} mode={RUN_MODE} stage=CPU_receipt_metadata_only output={OUTPUT}', flush=True)
display(VERSIONS)

# %% [markdown]
# ## 1.2 Retained Reports
# #### 1.2.1 Independent Gate Outcomes
# Read live scheduler accounting and the existing attempt receipts. Report incomplete horizons, absent event-end samples, unexercised aborts and unverified observability separately from successful counts or timing checks. No report upgrades an unsupported scientific claim.

# %%
# Aggregate each real attempt without modifying its source files.
REPORTS = {}
for LABEL, ATTEMPT in ATTEMPTS.items():
    if not LABEL.isidentifier():
        raise ValueError('Report labels must be simple identifiers')
    REPORTS[LABEL] = run(ATTEMPT, OUTPUT/LABEL)
    display({'attempt': LABEL, 'state': REPORTS[LABEL]['scheduler_state'], 'gates': REPORTS[LABEL]['gates']})
COHORT_REPORT = run_cohort(COHORT, [ATTEMPTS['prefix']], OUTPUT/'cohort')
display(COHORT_REPORT['conditions'])
print(f'Acceptance reports retained count={len(REPORTS)} output={OUTPUT}', flush=True)

# %% [markdown]
# ## 1.3 Verification & Limits
# #### 1.3.1 Real Evidence Regression
# Check the reports against retained prefix, cancellation and active-run evidence. Keep unknown scientific gates open. These checks validate receipt aggregation, not a simulator, renderer, complete mission or scientific acceptance.

# %%
# Run evidence-bound regression checks and retain the exact command and output.
COMMAND = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(REPO/'benchmark/tests'), '-p', 'test_flight_acceptance.py', '-v']
ENVIRONMENT = dict(os.environ, G2_ACCEPTANCE_TEST_REPORTS=str(OUTPUT), PYTHONPATH=str(REPO/'benchmark/src/experiments'))
RESULT = subprocess.run(COMMAND, cwd=REPO, env=ENVIRONMENT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
write(OUTPUT/'tests.log', RESULT.stdout.encode())
print(f'{RESULT.stdout}', flush=True)
if RESULT.returncode:
    raise ValueError(f'Acceptance report regression failed: {OUTPUT/"tests.log"}')
PROOF = {'job_id': os.environ['SLURM_JOB_ID'], 'elapsed_s': time.monotonic()-STARTED, 'versions': VERSIONS,
         'implementation_sha256': sha((REPO/'benchmark/src/experiments/flight_acceptance.py').read_bytes()),
         'cohort_sha256': sha((OUTPUT/'cohort/report.json').read_bytes()),
         'contract_sha256': sha((REPO/'benchmark/src/experiments/control_acceptance_contract.py').read_bytes()),
         'cohort_implementation_sha256': sha((REPO/'benchmark/src/experiments/cohort_acceptance.py').read_bytes()),
         'reports': {label: sha((OUTPUT/label/'report.json').read_bytes()) for label in REPORTS},
         'tests_sha256': sha((OUTPUT/'tests.log').read_bytes()), 'command': COMMAND, 'scientific_acceptance': False,
         'qualification': 'CPU-only receipt and scheduler aggregation; original science stays in the cited native runs'}
write(OUTPUT/'proof.json', (json.dumps(PROOF, sort_keys=True)+'\n').encode())
display({label: {'full_flight_verified': row['full_flight_verified'], 'scientific_acceptance': row['scientific_acceptance']} for label, row in REPORTS.items()})
print(f'Acceptance evidence completed elapsed_s={PROOF["elapsed_s"]} proof={OUTPUT/"proof.json"}', flush=True)
