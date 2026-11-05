# %% [markdown]
# # 1. NVML Policy Replay
# Verify unchanged defaults and independent monitoring controls against retained native queries. Preserve original collection, timestamp values and admission outcomes throughout the diagnostic comparison.
#
# ## Contents
# - [2. Inputs & Runtime](#2-inputs--runtime)
# - [3. Original & Diagnostic Policies](#3-original--diagnostic-policies)
# - [4. Evidence & Limits](#4-evidence--limits)

# %% [markdown]
# ## 2. Inputs & Runtime
# #### 2.1 Metadata Scope
# Use the CPU partition exception for streaming hashes and scalar monitoring records. Open no images, tensors, meshes or dataframes. Require scheduled execution for full proof; test mode checks only the input manifest.

# %%
# Bind the source checkout, complete input manifest and fresh output directory.
import os  # declared inputs and scheduler identity
import sys  # pinned interpreter and source imports
import time  # measured elapsed time
from pathlib import Path  # retained evidence locations
REPO = Path(os.environ['G2_POLICY_REPO'])
INPUT = Path(os.environ['G2_POLICY_INPUT'])
OUTPUT = Path(os.environ['G2_POLICY_OUTPUT'])
MANIFEST_SHA256 = os.environ['G2_POLICY_MANIFEST_SHA256']
RUN_MODE = os.environ.get('G2_POLICY_RUN_MODE','full')
STARTED = time.monotonic()
sys.path[:0] = [str(REPO/'benchmark/src/experiments'), str(REPO/'benchmark/src/temporal')]
from nvml_policy_replay import load_inputs, run  # original-source and policy verification
from handoff import digest  # proof source hashes
if RUN_MODE not in ('full','test') or RUN_MODE == 'full' and not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Full policy replay requires Slurm and a supported run mode')
MANIFEST, CASES = load_inputs(INPUT,MANIFEST_SHA256)
print(f'NVML policy setup mode={RUN_MODE} job={os.environ.get("SLURM_JOB_ID")} interpreter={sys.executable} cases={len(CASES)} manifest_sha256={digest(MANIFEST)} output={OUTPUT}',flush=True)

# %% [markdown]
# ## 3. Original & Diagnostic Policies
# #### 3.1 Frozen Baseline & Independent Controls
# Recompute each original verifier in an isolated interpreter before comparing production defaults and exact retry-cycle arithmetic. Change each monitoring control separately using bounds derived from its retained measurements. Evaluate deadline diagnostics only at recorded cycle anchors; do not reconstruct an alternate query schedule or change any original verdict.

# %%
# Preserve every case and retain complete baseline, default and diagnostic results.
REPORT = run(MANIFEST,OUTPUT,manifest_sha256=MANIFEST_SHA256) if RUN_MODE == 'full' else None
if REPORT is None:
    print(f'NVML policy test manifest_cases={len(CASES)} native_or_replay_executed={False}',flush=True)
else:
    for CASE in REPORT['cases']:
        print(f'NVML policy case={CASE["case"]} queries={CASE["queries"]} raw_attempts={CASE["raw_attempts"]} original_qualified={CASE["original_qualified"]} default_parity={CASE["default_parity"]} independent_checks={CASE["diagnostic_checks_passed"]} statuses={CASE["statuses"]}',flush=True)

# %% [markdown]
# ## 4. Evidence & Limits
# #### 4.1 Source Binding & Acceptance
# Inspect the per-case receipts, original subprocess results and diagnostic CSV together. Recorded query times and collector ancestry remain unchanged. Metadata replay verifies classification and deadline calculations; a fresh native probe must still verify prospective collection under the new implementation.

# %%
# Report measured CPU resources, primary proof hashes and the unresolved native gate.
if REPORT is None:
    print(f'NVML policy finished mode={RUN_MODE} elapsed_s={time.monotonic()-STARTED} proof_created={False}',flush=True)
else:
    print(f'NVML policy proof={OUTPUT/"receipt.json"} sha256={digest(OUTPUT/"receipt.json")} diagnostics={OUTPUT/"diagnostics.csv"} cases={REPORT["case_count"]} defaults={REPORT["all_defaults_preserved"]} independent_checks={REPORT["all_diagnostic_checks_passed"]} process_cpu_s={REPORT["process_cpu_s"]} child_cpu_s={REPORT["child_cpu_s"]} peak_rss_kib={REPORT["peak_rss_kib"]} read_blocks={REPORT["read_blocks"]} write_blocks={REPORT["write_blocks"]} elapsed_s={time.monotonic()-STARTED} admission_changed={REPORT["admission_changed"]} native_confirmation_pending={REPORT["native_confirmation_pending"]}',flush=True)
