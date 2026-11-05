# %% [markdown]
# # 1. NVML Verdict Replay
# Separate collector coverage from driver freshness using retained native runs and their frozen original verifiers. Preserve the original admission result and record every unexercised error class.
#
# ## Contents
# - [2. Inputs & Runtime](#2-inputs--runtime)
# - [3. Retained Replay](#3-retained-replay)
# - [4. Evidence & Limits](#4-evidence--limits)

# %% [markdown]
# ## 2. Inputs & Runtime
# #### 2.1 Metadata Scope
# Use the CPU partition exception for file hashes and scalar JSON telemetry. Open no images, textures, tensors or dataframes. Full proof requires scheduled execution; test mode validates the manifest without claiming replay success.

# %%
# Bind every requested case before invoking its original verifier.
import os  # scheduler and declared inputs
import sys  # pinned interpreter and source imports
import time  # measured elapsed time
from pathlib import Path  # evidence locations
REPO = Path(os.environ['G2_NVML_REPLAY_REPO'])
INPUTS = Path(os.environ['G2_NVML_REPLAY_INPUTS'])
INPUTS_SHA256 = os.environ['G2_NVML_REPLAY_INPUTS_SHA256']
OUTPUT = Path(os.environ['G2_NVML_REPLAY_OUTPUT'])
RUN_MODE = os.environ.get('G2_NVML_REPLAY_RUN_MODE','full')
STARTED = time.monotonic()
sys.path[:0] = [str(REPO/'benchmark/src/experiments'),str(REPO/'benchmark/src/temporal')]
from nvml_verdict_replay import load_inputs, run  # source-bound scalar replay
from handoff import digest  # proof hashes
if RUN_MODE not in ('full','test') or RUN_MODE == 'full' and not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Full NVML replay requires Slurm and an explicit supported run mode')
MANIFEST, CASES = load_inputs(INPUTS,INPUTS_SHA256)
print(f'NVML replay setup mode={RUN_MODE} job={os.environ.get("SLURM_JOB_ID")} interpreter={sys.executable} cases={len(CASES)} inputs_sha256={digest(MANIFEST)} output={OUTPUT}',flush=True)

# %% [markdown]
# ## 3. Retained Replay
# #### 3.1 Frozen Original & Separate Verdicts
# Recompute each original verdict with its unchanged source in an isolated interpreter. Apply separate coverage and freshness classifications to those verified responses, keeping both limits and every retry record unchanged.

# %%
# Run every declared real case and retain exact original-verifier output.
REPORT = run(MANIFEST,OUTPUT,manifest_sha256=INPUTS_SHA256) if RUN_MODE == 'full' else None
if REPORT is None:
    print(f'NVML replay test manifest_cases={len(CASES)} full_replay_executed={False}',flush=True)
else:
    for CASE in REPORT['cases']:
        print(f'NVML replay case={CASE["case"]} queries={CASE["queries"]} retries={CASE["extra_retry_queries"]} legacy={CASE["legacy_qualified"]} collector={CASE["collector_coverage"]["qualified"]} driver={CASE["driver_freshness"]["qualified"]} parity={CASE["conjunction_parity"]} unexercised={CASE["unexercised"]}',flush=True)

# %% [markdown]
# ## 4. Evidence & Limits
# #### 4.1 Acceptance & Resource Record
# Inspect each source-bound case receipt and original subprocess result. Metadata replay does not replace native confirmation or admit a missing trajectory. Retain unresolved driver and clock cases as unexercised when no real sample exists.

# %%
# Expose the proof location, measured resource use and unchanged acceptance.
if REPORT is None:
    print(f'NVML replay finished mode={RUN_MODE} elapsed_s={time.monotonic()-STARTED} proof_created={False}',flush=True)
else:
    print(f'NVML replay proof={OUTPUT/"receipt.json"} sha256={digest(OUTPUT/"receipt.json")} cases={REPORT["case_count"]} parity={REPORT["all_conjunctions_preserved"]} process_cpu_s={REPORT["process_user_s"]+REPORT["process_system_s"]} child_cpu_s={REPORT["child_user_s"]+REPORT["child_system_s"]} peak_rss_kib={REPORT["peak_process_rss_kib"]} read_blocks={REPORT["read_blocks"]} write_blocks={REPORT["write_blocks"]} elapsed_s={time.monotonic()-STARTED} admission_changed={REPORT["admission_changed"]} native_confirmation_pending={REPORT["native_confirmation_pending"]}',flush=True)
