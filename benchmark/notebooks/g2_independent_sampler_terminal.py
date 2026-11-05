# %% [markdown]
# # 1. Independent Sampler & Delivery Proof
# Verify completed normal-recovery and fault evidence before preparing an additive review package. Preserve the original failed job and leave operational monitoring eligibility separate from sizing, trajectory acceptance, PDF export and sealed custody.
#
# ## Contents
# - [2. Inputs & Source](#2-inputs--source)
# - [3. Terminal Monitoring](#3-terminal-monitoring)
# - [4. Delivery Preparation](#4-delivery-preparation)
# - [5. Findings & Manifest](#5-findings--manifest)

# %% [markdown]
# ## 2. Inputs & Source
# #### 2.1 Prospective Bindings & Scheduled Metadata
# Require completed acceptance evidence and exact source bindings before verification. Use a CPU allocation for scheduler queries, file hashes and scalar metadata only; decode no images and repeat no scientific reductions.

# %%
# Resolve every input and verify the source prepared for this scheduled proof.
import os  # declared run parameters
import sys  # explicit module roots
import time  # phase wall time
import resource  # measured CPU and memory use
import subprocess  # source revision
from pathlib import Path  # retained proof locations
from IPython.display import display  # verification results
REPO = Path(os.environ['G2_POLICY_TERMINAL_REPO']).resolve()
NORMAL = Path(os.environ['G2_POLICY_TERMINAL_NORMAL']).resolve()
FAULT = Path(os.environ['G2_POLICY_TERMINAL_FAULT']).resolve()
CONFIG = Path(os.environ['G2_POLICY_TERMINAL_CONFIG']).resolve()
RECOVERY = Path(os.environ['G2_POLICY_TERMINAL_NORMAL_RECOVERY']).resolve()
REVIEW = Path(os.environ['G2_POLICY_TERMINAL_REVIEW']).resolve()
PORTABLE = Path(os.environ['G2_POLICY_TERMINAL_PORTABLE']).resolve()
ACCEPTANCE = Path(os.environ['G2_POLICY_TERMINAL_ACCEPTANCE']).resolve()
OUTPUT = Path(os.environ['G2_POLICY_TERMINAL_OUTPUT']).resolve()
BINDINGS = Path(os.environ['G2_POLICY_TERMINAL_BINDINGS']).resolve()
BINDINGS_SHA256 = os.environ['G2_POLICY_TERMINAL_BINDINGS_SHA256']
DESTINATION_TEXT = os.environ.get('G2_POLICY_TERMINAL_DESTINATION', '')
DESTINATION = Path(DESTINATION_TEXT).resolve() if DESTINATION_TEXT else None
RUN_MODE = os.environ.get('RUN_MODE', 'full')
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
USAGE_START = resource.getrusage(resource.RUSAGE_SELF)
PHASES = {}
sys.path[:0] = [str(REPO/'benchmark/src/experiments'), str(REPO/'benchmark/src/validation'), str(REPO/'benchmark/src/temporal')]
from verify_independent_sampler_pair import run as verify_pair  # retained native terminal checks
from g2_18_delivery_prepare import prepare as prepare_delivery  # additive administrative request
from g2_18_acceptance_review import reference, successful_job, digest, load_json, write  # immutable evidence metadata
from full_monitoring_binding import notebook  # executed source parity
from run_roots import refusal  # permitted output locations
REQUIRED_SOURCES = [REPO/'benchmark/notebooks'/name for name in ('g2_independent_sampler_terminal.py', 'g2_independent_sampler_terminal_requirements.txt')]
REQUIRED_SOURCES += [REPO/'benchmark/src/experiments'/name for name in ('verify_independent_sampler_pair.py', 'recover_independent_sampler.py', 'full_monitoring_binding.py')]
REQUIRED_SOURCES += [REPO/'benchmark/src/validation'/name for name in ('g2_18_delivery_prepare.py', 'g2_18_acceptance_review.py')]
if RUN_MODE != 'full' or not JOB.isdecimal() or digest(BINDINGS) != BINDINGS_SHA256:
    raise ValueError('Terminal proof requires full scheduled execution and its unchanged source manifest')
SOURCE = load_json(BINDINGS)
COMMIT = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
if SOURCE['repository'] != str(REPO) or SOURCE['commit'] != COMMIT or not SOURCE['files']:
    raise ValueError('Terminal proof repository or prepared revision differs')
if not all(str(path) in SOURCE['files'] for path in REQUIRED_SOURCES) or any(digest(path) != checksum for path, checksum in SOURCE['files'].items()):
    raise ValueError('Terminal proof source inventory is incomplete or changed')
INPUT_ROOTS = (NORMAL, FAULT, CONFIG.parent, RECOVERY.parent, REVIEW, PORTABLE, ACCEPTANCE, REPO)
if OUTPUT.exists() or refusal(OUTPUT) or any(OUTPUT == root or root in OUTPUT.parents or OUTPUT in root.parents for root in INPUT_ROOTS):
    raise ValueError('Terminal proof output must be fresh and separate from retained sources')
ACCEPTED = load_json(ACCEPTANCE/'result/receipt.json')
ACCEPTANCE_ACCOUNTING = successful_job(ACCEPTED['job'])
ACCEPTANCE_CELLS = notebook(ACCEPTANCE)
OUTPUT.mkdir(parents=True, exist_ok=False)
print(f'Terminal proof start job={JOB} commit={COMMIT} acceptance_job={ACCEPTED["job"]} acceptance_cells={ACCEPTANCE_CELLS} output={OUTPUT} allocation={os.environ.get("SLURM_JOB_PARTITION")} classification=metadata_and_file_hashes', flush=True)

# %% [markdown]
# ## 3. Terminal Monitoring
# #### 3.1 Retained Normal Recovery & Actual Fault
# Verify native accounting, executed notebooks, source identity, the real suspended process and retained queries. Preserve the normal job failure while checking its separately completed metadata recovery.

# %%
# Close the prospectively collected operational monitoring evidence.
PHASE_STARTED = time.monotonic()
MONITORING = verify_pair(NORMAL, FAULT, CONFIG, OUTPUT/'monitoring-pair.json', normal_recovery=RECOVERY)
PHASES['monitoring_verification_s'] = time.monotonic()-PHASE_STARTED
if not MONITORING['operational_policy_eligible'] or MONITORING['normal']['original_job_success'] or MONITORING['full_flight_admitted']:
    raise ValueError('Terminal monitoring proof changed its narrow acceptance scope')
display({'policy': MONITORING['policy'], 'checks': MONITORING['checks'], 'original_normal_job': MONITORING['normal']['job'], 'original_job_success': MONITORING['normal']['original_job_success'], 'recovery': MONITORING['normal']['recovery']['job'], 'boundary_status': MONITORING['boundary_status']})
print(f'Terminal monitoring eligible={MONITORING["operational_policy_eligible"]} original_state=FAILED boundary_status={MONITORING["boundary_status"]} full_flight_admitted={MONITORING["full_flight_admitted"]} elapsed_s={PHASES["monitoring_verification_s"]}', flush=True)

# %% [markdown]
# ## 4. Delivery Preparation
# #### 4.1 Complete Inventory & Original Paths
# Prepare the complete unchanged temporal-review, portable-consumer and acceptance evidence inventories. Propose an optional new records destination without copying bytes, exporting PDFs or modifying retained records.

# %%
# Prepare an administrative request using the completed acceptance audit.
PHASE_STARTED = time.monotonic()
DELIVERY = prepare_delivery(REVIEW, PORTABLE, ACCEPTANCE, OUTPUT/'delivery', DESTINATION)
PHASES['delivery_preparation_s'] = time.monotonic()-PHASE_STARTED
if DELIVERY['copied_files'] or DELIVERY['task_accepted'] or DELIVERY['sealed_custody'] or DELIVERY['pdf_exported']:
    raise ValueError('Delivery preparation performed or claimed an unauthorized publication action')
display({'files': DELIVERY['files'], 'bytes': DELIVERY['bytes'], 'proposed_records_root': DELIVERY['proposed_records_root'], 'pending': DELIVERY['pending_science_and_delivery']})
print(f'Delivery request prepared files={DELIVERY["files"]} bytes={DELIVERY["bytes"]} copied_files={DELIVERY["copied_files"]} request={OUTPUT/"delivery/delivery_request.json"} elapsed_s={PHASES["delivery_preparation_s"]}', flush=True)

# %% [markdown]
# ## 5. Findings & Manifest
# #### 5.1 Verified Policy & Remaining Acceptance
# Bind all generated metadata and measured CPU usage to this scheduled notebook. Keep the original failed trajectory evidence unchanged; monitoring qualification does not certify driver refresh, a new sizing ladder or a complete mission. Delivery remains an unexecuted administrative request.

# %%
# Seal only this local metadata manifest and display the measured outcome.
if any(digest(path) != checksum for path, checksum in SOURCE['files'].items()):
    raise ValueError('Terminal proof source changed during execution')
USAGE_END = resource.getrusage(resource.RUSAGE_SELF)
COMPUTE = {'schema': 'g2_terminal_metadata_compute_v1', 'job': JOB, 'elapsed_s': time.monotonic()-STARTED, 'phases': PHASES,
           'user_cpu_s': USAGE_END.ru_utime-USAGE_START.ru_utime, 'system_cpu_s': USAGE_END.ru_stime-USAGE_START.ru_stime,
           'peak_rss_kib': USAGE_END.ru_maxrss, 'input_blocks': USAGE_END.ru_inblock-USAGE_START.ru_inblock,
           'output_blocks': USAGE_END.ru_oublock-USAGE_START.ru_oublock, 'gpu_work': False}
write(OUTPUT/'compute.json', COMPUTE)
SUMMARY = {'schema': 'g2_independent_sampler_terminal_v1', 'job': JOB, 'commit': COMMIT, 'source': reference(BINDINGS),
           'monitoring': reference(OUTPUT/'monitoring-pair.json'), 'delivery': reference(OUTPUT/'delivery/delivery_request.json'),
           'compute': reference(OUTPUT/'compute.json'), 'acceptance': reference(ACCEPTANCE/'result/receipt.json'),
           'acceptance_accounting': ACCEPTANCE_ACCOUNTING, 'operational_policy_eligible': MONITORING['operational_policy_eligible'],
           'original_normal_job_success': False, 'original_failure_preserved': True, 'full_flight_admitted': False,
           'task_accepted': False, 'sealed_custody': False, 'pdf_exported': False, 'pending': DELIVERY['pending_science_and_delivery']}
write(OUTPUT/'receipt.json', SUMMARY)
MANIFEST = {str(path.relative_to(OUTPUT)): reference(path) for path in sorted(OUTPUT.rglob('*')) if path.is_file()}
write(OUTPUT/'manifest.json', MANIFEST)
display({'summary': SUMMARY, 'compute': COMPUTE, 'manifest_files': len(MANIFEST)})
print(f'Terminal proof complete job={JOB} operational_policy_eligible={SUMMARY["operational_policy_eligible"]} original_state=FAILED full_flight_admitted={False} task_accepted={False} output={OUTPUT} manifest={OUTPUT/"manifest.json"} elapsed_s={COMPUTE["elapsed_s"]}', flush=True)
