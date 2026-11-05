# %% [markdown]
# # 1. G2-18 Temporal Review
# Verify the complete retained factorial episode census, correct condition stream identities and preserve original native outcomes. Keep remaining event-window and observability acceptance explicit.
#
# ## Contents
# - [2. Inputs & Allocation](#2-inputs--allocation)
# - [3. Retained Episode Verification](#3-retained-episode-verification)
# - [4. Findings & Conclusion](#4-findings--conclusion)

# %% [markdown]
# ## 2. Inputs & Allocation
# ### 2.1 Metadata & Hash Verification
# Use a CPU allocation for JSON schema checks, journal comparisons, scheduler accounting and streamed file hashes. Decode no image buffers and recompute no sensor, dynamics or GPU residuals.

# %%
# Bind explicit source attempts and current implementation before reading evidence.
import importlib.metadata  # pinned environment
import os  # run settings
from pathlib import Path  # retained evidence
import resource  # process counters
import sys  # current source
import time  # phase measurement

REPO = Path(os.environ['G2_18_REVIEW_REPO']).resolve()
CONFIG = Path(os.environ['G2_18_REVIEW_CONFIG']).resolve()
OUTPUT = Path(os.environ['G2_18_REVIEW_OUTPUT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/src/temporal'))
from handoff import digest, install, load_json  # source-bound receipts
from review_temporal import review  # actual retained episode audit

if RUN_MODE != 'full':
    raise ValueError('Review proof requires the complete retained input census')
CONFIGURATION = load_json(CONFIG)
SOURCES = CONFIGURATION['sources']
if any(digest(REPO/name) != checksum for name, checksum in SOURCES.items()):
    raise ValueError('Review implementation differs from its prepared configuration')
print(f'Temporal review job={JOB} mode={RUN_MODE} attempts={CONFIGURATION["attempts"]} output={OUTPUT} classification=metadata_and_hashes_only', flush=True)

# %% [markdown]
# ## 3. Retained Episode Verification
# ### 3.1 Original Runs & Corrected Exports
# Require successful original scheduler and notebook evidence, complete receipt links and causal export. Re-export every selected decision into a new directory, keeping original captures and proofs unchanged. Verify the combined conditions and exercise malformed real-metadata refusals.

# %%
# Verify all conditions and preserve partial output if a source refuses admission.
RESULT = review(CONFIGURATION['attempts'], OUTPUT, CONFIGURATION['export_name'])
print(f'Review episodes={RESULT["episodes"]} decisions={RESULT["decisions"]} original_collision={RESULT["original_stream_collision"]} collection_passed={RESULT["collection_leakage_check_passed"]} event_windows_verified={RESULT["factorial_event_windows_verified"]}', flush=True)

# %% [markdown]
# ## 4. Findings & Conclusion
# ### 4.1 Review Scope & Remaining Acceptance
# Open the acceptance CSV and each condition report beside the corrected episode snapshots. Read original mission outcomes and unavailable observable times as limitations. A reviewable implementation is distinct from accepted production data, an independent recipient execution and sealed delivery.

# %%
# Retain measured process use, source hashes and the exact review manifest.
USAGE = resource.getrusage(resource.RUSAGE_SELF)
if any(digest(REPO/name) != checksum for name, checksum in SOURCES.items()):
    raise ValueError('Review source changed during execution')
PROOF = {'schema': 'g2_18_review_proof_v1', 'job': JOB, 'sources': SOURCES,
         'config_sha256': digest(CONFIG), 'review_manifest_sha256': digest(OUTPUT/'manifest.json'),
         'elapsed_s': time.monotonic()-STARTED, 'cpu_user_s': USAGE.ru_utime,
         'cpu_system_s': USAGE.ru_stime, 'peak_rss_kib': USAGE.ru_maxrss,
         'environment': {name: importlib.metadata.version(name) for name in ('jsonschema', 'referencing', 'nbformat', 'nbclient', 'nbconvert')},
         'gpu_work': False, 'review_ready': RESULT['review_ready'], 'task_accepted': False}
install(OUTPUT.parent/'verification.json', PROOF)
(OUTPUT.parent/'verification.json').chmod(0o640)
print((OUTPUT/'acceptance.csv').read_text(), flush=True)
print(f'Temporal review completed job={JOB} elapsed_s={PROOF["elapsed_s"]} cpu_user_s={PROOF["cpu_user_s"]} cpu_system_s={PROOF["cpu_system_s"]} peak_rss_kib={PROOF["peak_rss_kib"]} receipt={OUTPUT/"receipt.json"} accepted={PROOF["task_accepted"]}', flush=True)
