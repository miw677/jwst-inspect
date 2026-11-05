# %% [markdown]
# # 1. G2-18 Portable Recipient Handoff
# Package unchanged retained loader inputs and prove that a relocated bundle returns identical temporal windows without reading original producer directories. Preserve unresolved scientific acceptance and archival provenance.
#
# ## Contents
# - [2. Inputs & Allocation](#2-inputs--allocation)
# - [3. Dependency Inventory & Baseline](#3-dependency-inventory--baseline)
# - [4. Bundle & Relocation](#4-bundle--relocation)
# - [5. Integrity Refusals](#5-integrity-refusals)
# - [6. Findings & Conclusion](#6-findings--conclusion)

# %% [markdown]
# ## 2. Inputs & Allocation
# ### 2.1 Metadata & Byte Copies
# Use a CPU allocation for JSON validation, streaming hashes, file copies and exact serialized-window comparisons. Decode no images and run no model, renderer or numerical array reductions.

# %%
# Bind the actual retained review and current consumer source before preparation.
import copy  # isolated malformed metadata
import importlib.metadata  # environment pins
import os  # execution parameters
from pathlib import Path  # retained artifacts
import resource  # process counters
import shutil  # unchanged evidence relocation
import subprocess  # fresh receiver process
import sys  # source imports
import time  # measured durations

REPO = Path(os.environ['G2_18_PORTABLE_REPO']).resolve()
REVIEW = Path(os.environ['G2_18_PORTABLE_REVIEW']).resolve()
OUTPUT = Path(os.environ['G2_18_PORTABLE_OUTPUT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
PHASES = {}
sys.path.insert(0, str(REPO/'benchmark/src/temporal'))
from portable_temporal import baseline, build, checked_manifest, digest, implementation, inventory, load_json, member, write  # actual bundle operations
from camera_timing import CameraTimingPolicy  # source-bound evidence checks

if RUN_MODE != 'full' or OUTPUT.exists():
    raise ValueError('Portable proof requires full mode and a fresh output directory')
OUTPUT.mkdir(parents=True)
SOURCE = implementation()
print(f'Portable proof job={JOB} review={REVIEW} output={OUTPUT} classification=metadata_hashes_and_byte_copies', flush=True)

# %% [markdown]
# ## 3. Dependency Inventory & Baseline
# ### 3.1 Complete Reviewed Collection
# Inventory every loader dependency and retain the original manifest hashes. Load every source episode with its original strict timing policy, then fingerprint complete windows including routing, values, image references and masks.

# %%
# Preserve a full source-backed inventory and comparison baseline before copying.
PHASE_START = time.monotonic()
PLAN = inventory(REVIEW)
write(OUTPUT/'plan.json', PLAN)
EXPECTED = baseline(PLAN)
write(OUTPUT/'expected.json', EXPECTED)
PHASES['inventory_and_baseline_s'] = time.monotonic()-PHASE_START
print(f'Portable inventory files={len(PLAN["files"])} bytes={PLAN["bytes"]} streams={len(EXPECTED)} windows={sum(row["windows"] for row in EXPECTED.values())}', flush=True)

# %% [markdown]
# ## 4. Bundle & Relocation
# ### 4.1 Unchanged Bytes & Explicit Evidence Root
# Copy the exact dependencies into a fresh working bundle. Reopen the completed copy through its integrity gate, relocate it and launch a new interpreter with producer reads denied. Require the recipient fingerprint of every window to equal the original baseline.

# %%
# Verify completed-cache reuse before relocating the bundle and starting its receiver.
PHASE_START = time.monotonic()
BUNDLE = OUTPUT/'producer_bundle'
DOCUMENT = build(PLAN, BUNDLE)
if build(PLAN, BUNDLE) != DOCUMENT:
    raise ValueError('Completed portable bundle changed during verified reuse')
RELOCATED = OUTPUT/'recipient_bundle'
BUNDLE.rename(RELOCATED)
MANIFEST_SHA = digest(RELOCATED/'bundle.json')
DENIED = [*PLAN['producer_roots'], str(REVIEW.parent), str(BUNDLE)]
COMMAND = [sys.executable, '-B', str(REPO/'benchmark/src/temporal/portable_temporal.py'), '--bundle', str(RELOCATED),
           '--manifest-sha256', MANIFEST_SHA, '--expected', str(OUTPUT/'expected.json'), '--output', str(OUTPUT/'recipient.json')]
for ROOT in DENIED:
    COMMAND.extend(['--deny-root', ROOT])
write(OUTPUT/'receiver_command.json', {'command': COMMAND})
with (OUTPUT/'receiver.log').open('x') as STREAM:
    subprocess.run(COMMAND, check=True, stdout=STREAM, stderr=subprocess.STDOUT, cwd=OUTPUT)
RECIPIENT = load_json(OUTPUT/'recipient.json')
if RECIPIENT['process_id'] == os.getpid() or not RECIPIENT['matched_original'] or RECIPIENT['streams'] != EXPECTED:
    raise ValueError('Fresh recipient did not verify the complete original window census')
PHASES['bundle_and_receiver_s'] = time.monotonic()-PHASE_START
print(f'Relocated recipient streams={len(RECIPIENT["streams"])} producer_roots_denied={RECIPIENT["denied_producer_roots"]} manifest_sha256={MANIFEST_SHA} matched_original={RECIPIENT["matched_original"]}', flush=True)

# %% [markdown]
# ## 5. Integrity Refusals
# ### 5.1 Real Evidence Copies
# Exercise missing and corrupted policy evidence without fallback to the still-existing original files. Refuse changed manifest identity and path traversal using isolated copies of the real bundle metadata.

# %%
# Keep rejection artifacts separate from the complete unmodified bundle.
PHASE_START = time.monotonic()
REFUSALS = []
STREAM = DOCUMENT['streams'][0]
POLICY = load_json(member(member(RELOCATED, STREAM['root']), STREAM['policy']))
CORRUPT = OUTPUT/'corrupted_policy_evidence'
shutil.copytree(RELOCATED/'evidence', CORRUPT)
PATH = CORRUPT/POLICY['max_age_ns']['evidence']['sha256']
PATH.write_bytes(PATH.read_bytes()+b'\n')
TRAVERSAL = OUTPUT/'traversal_manifest'
TRAVERSAL.mkdir()
ALTERED = copy.deepcopy(DOCUMENT)
NAME = next(iter(ALTERED['files']))
ALTERED['files']['../escape'] = ALTERED['files'].pop(NAME)
write(TRAVERSAL/'bundle.json', ALTERED)
CHECKS = {
    'producer_output_overlap': lambda: build(PLAN, Path(PLAN['producer_roots'][0])/'refused_bundle'),
    'manifest_identity': lambda: checked_manifest(RELOCATED, '0'*len(MANIFEST_SHA)),
    'missing_policy_no_fallback': lambda: CameraTimingPolicy(POLICY, evidence_root=OUTPUT/'absent_policy_evidence'),
    'corrupted_policy_evidence': lambda: CameraTimingPolicy(POLICY, evidence_root=CORRUPT),
    'path_traversal': lambda: checked_manifest(TRAVERSAL, digest(TRAVERSAL/'bundle.json')),
}
for NAME, CHECK in CHECKS.items():
    try:
        CHECK()
    except (ValueError, FileNotFoundError) as ERROR:
        REFUSALS.append({'check': NAME, 'rejected': True, 'error': str(ERROR)})
        print(f'Portable refusal check={NAME} error={ERROR}', flush=True)
    else:
        raise AssertionError(f'Invalid portable evidence was accepted: {NAME}')
write(OUTPUT/'refusals.json', REFUSALS)
PHASES['refusals_s'] = time.monotonic()-PHASE_START
print(f'Portable refusal checks={len(REFUSALS)} original_bundle_intact={digest(RELOCATED/"bundle.json") == MANIFEST_SHA}', flush=True)

# %% [markdown]
# ## 6. Findings & Conclusion
# ### 6.1 Qualified Recipient Receipt
# Report fresh-process loading and exact window equivalence. Retain physical calibration, event-window coverage, observability and final delivery as separate acceptance. Original private paths inside copied metadata are archival provenance; they are not opened by the recipient. Publication and sealed custody remain unapproved.

# %%
# Bind final source, integrity, timing and resource evidence without claiming another human's execution.
USAGE = resource.getrusage(resource.RUSAGE_SELF)
CHILD_USAGE = resource.getrusage(resource.RUSAGE_CHILDREN)
if SOURCE != implementation():
    raise ValueError('Consumer source changed during portable verification')
checked_manifest(RELOCATED, MANIFEST_SHA)
RESULT = {'schema': 'g2_18_portable_proof_v1', 'job': JOB, 'implementation': SOURCE, 'phases': PHASES,
          'elapsed_s': time.monotonic()-STARTED, 'cpu_user_s': USAGE.ru_utime, 'cpu_system_s': USAGE.ru_stime,
          'peak_rss_kib': USAGE.ru_maxrss, 'child_cpu_user_s': CHILD_USAGE.ru_utime, 'child_peak_rss_kib': CHILD_USAGE.ru_maxrss,
          'bundle_manifest_sha256': MANIFEST_SHA, 'recipient_sha256': digest(OUTPUT/'recipient.json'),
          'plan_sha256': digest(OUTPUT/'plan.json'), 'expected_sha256': digest(OUTPUT/'expected.json'),
          'refusals_sha256': digest(OUTPUT/'refusals.json'), 'files': len(DOCUMENT['files']), 'bytes': PLAN['bytes'],
          'streams': len(EXPECTED), 'windows': sum(row['windows'] for row in EXPECTED.values()),
          'fresh_process_verified': True, 'independent_account_verified': False, 'task_accepted': False,
          'asset_publication_approved': False, 'sealed_custody': False,
          'environment': {name: importlib.metadata.version(name) for name in ('jsonschema', 'referencing', 'nbformat', 'nbclient', 'nbconvert', 'tqdm')}}
write(OUTPUT/'verification.json', RESULT)
print(f'Portable proof complete streams={RESULT["streams"]} windows={RESULT["windows"]} files={RESULT["files"]} bytes={RESULT["bytes"]} elapsed_s={RESULT["elapsed_s"]} phases={PHASES} peak_rss_kib={RESULT["peak_rss_kib"]} receipt={OUTPUT/"verification.json"}', flush=True)
