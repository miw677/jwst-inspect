# %% [markdown]
# # 1. Monitoring Policy Sensitivity
# Compare prospective driver-age limits on complete retained query histories. Preserve each original verifier, collector coverage, retry history and acceptance outcome. Treat the comparisons as exploratory monitoring evidence for G2-18.
#
# ## Contents
# - [2. Inputs & Scope](#2-inputs--scope)
# - [3. Retained History Comparison](#3-retained-history-comparison)
# - [4. Matching Operating Points](#4-matching-operating-points)
# - [5. Findings & Evidence](#5-findings--evidence)

# %% [markdown]
# ## 2. Inputs & Scope
# #### 2.1 Frozen Sources & Parameters
# Use the scheduled CPU exception for scalar metadata, original-verifier subprocesses and file hashes. Open no image buffers, meshes, tensors or dataframes. Run every manifest case in full mode; test mode checks only manifest structure.

# %%
# Load the declared manifest and diagnostic settings without changing native runtime limits.
import importlib.metadata as metadata  # installed package identity
import os  # declared inputs and scheduler identity
import sys  # source imports and environment evidence
import time  # measured execution duration
from pathlib import Path  # immutable inputs and fresh outputs
REPO = Path(os.environ['G2_SENSITIVITY_REPO'])
INPUT = Path(os.environ['G2_SENSITIVITY_INPUT'])
OUTPUT = Path(os.environ['G2_SENSITIVITY_OUTPUT'])
MANIFEST_SHA256 = os.environ['G2_SENSITIVITY_MANIFEST_SHA256']
RUN_MODE = os.environ.get('G2_SENSITIVITY_RUN_MODE', 'full')
STARTED = time.monotonic()
PACKAGES = {name: metadata.version(name) for name in ('jsonschema', 'referencing', 'PyYAML', 'jupytext', 'nbformat', 'nbclient', 'nbconvert', 'ipykernel')}
sys.path[:0] = [str(REPO/'benchmark/src/experiments'), str(REPO/'benchmark/src/temporal')]
from nvml_policy_sensitivity import load_inputs, run, settings  # source-bound comparison
from handoff import digest  # output references
if RUN_MODE not in ('full', 'test') or RUN_MODE == 'full' and not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Full monitoring sensitivity proof requires scheduled execution')
MANIFEST, CASES = load_inputs(INPUT, MANIFEST_SHA256)
CONFIGURATION = settings()
print(f'Monitoring sensitivity setup mode={RUN_MODE} job={os.environ.get("SLURM_JOB_ID")} interpreter={sys.executable} python={sys.version.split()[0]} packages={PACKAGES} cases={len(CASES)} configuration={CONFIGURATION} manifest_sha256={digest(MANIFEST)} output={OUTPUT}', flush=True)

# %% [markdown]
# ## 3. Retained History Comparison
# #### 3.1 Original Verdicts & Diagnostic Ages
# Recompute every original verdict with its frozen implementation. Compare the original limits, declared diagnostic ages and observed run-level freshness transition points. Keep all failed and instrumented cases, separated by source identity. Preserve raw attempts as well as selected readings.

# %%
# Retain case results, stale episodes and timestamp plateaus without changing old admission.
REPORT = run(MANIFEST, OUTPUT, manifest_sha256=MANIFEST_SHA256) if RUN_MODE == 'full' else None
if REPORT is None:
    print(f'Monitoring sensitivity test cases={len(CASES)} replay_executed={False}', flush=True)
else:
    for CASE in REPORT['cases']:
        print(f'Monitoring baseline case={CASE["case"]} original_qualified={CASE["original_qualified"]} source_cohort={CASE["cohort"]["source_id"]} policy={CASE["policy"]}', flush=True)
        for VARIANT in CASE['variants']:
            ROW = VARIANT['summary']
            print(f'Age sensitivity case={CASE["case"]} age_limit_s={ROW["age_limit_s"]} collector={ROW["collector_qualified"]} driver={ROW["driver_qualified"]} selected_available={ROW["selected_available"]}/{ROW["selected_queries"]} sm_median={ROW["selected_sm_median"]} sm_quantile={ROW["selected_sm_quantile"]} quantile={ROW["counter_quantile"]} stale_episodes={ROW["selected_stale_episodes"]} timestamp_plateaus={ROW["selected_repeated_timestamp_plateaus"]}', flush=True)

# %% [markdown]
# ## 4. Matching Operating Points
# #### 4.1 Ranking & Independent Gates
# Rank fixed observed throughput only among compatible retained points. Show conditional monitoring screens separately from original qualification. Preserve collector boundary failures, source compatibility, profiling restrictions, memory checks and the original flatness requirement. A singleton source cohort cannot select an operating point.

# %%
# Report matched cohorts and measured flatness without producing a launch verdict.
if REPORT is None:
    print(f'Operating-point comparison executed={False}', flush=True)
else:
    for COHORT in REPORT['comparisons']:
        print(f'Matching cohort id={COHORT["ranking_id"]} cases={COHORT["case_count"]} original_qualified={COHORT["original_qualified_cases"]} relative_change={COHORT["observed_last_two_relative_change"]} flat_limit={COHORT["flat_fraction"]} observed_flat={COHORT["observed_flat"]} selected_operating_point={COHORT["selected_operating_point"]}', flush=True)
        for ROW in COHORT['rows']:
            print(f'Operating sensitivity case={ROW["case"]} age_limit_s={ROW["age_limit_s"]} threads={ROW["threads"]} throughput={ROW["observed_throughput"]} observed_rank={ROW["observed_rank"]} conditional_rank={ROW["conditional_rank"]} conditional_monitoring_screen={ROW["conditional_monitoring_screen"]}', flush=True)

# %% [markdown]
# ## 5. Findings & Evidence
# #### 5.1 Limits Of Interpretation
# Read the complete CSVs and original-verifier receipts beside this notebook. Repeated timestamp queries are correlated; observed query spans are censored measurements rather than physical GPU-stall durations. These records cannot calibrate counter accuracy or predict the retry schedule under another live policy. Select no new threshold and issue no full-run admission from this report.

# %%
# Publish output hashes and measured resource use for the completed scalar audit.
if REPORT is None:
    print(f'Monitoring sensitivity finished mode={RUN_MODE} elapsed_s={time.monotonic()-STARTED} proof_created={False}', flush=True)
else:
    for NAME, REF in REPORT['tables'].items():
        print(f'Monitoring table name={NAME} path={REF["path"]} sha256={REF["sha256"]} bytes={REF["bytes"]}', flush=True)
    print(f'Monitoring sensitivity proof={OUTPUT/"receipt.json"} sha256={digest(OUTPUT/"receipt.json")} cases={REPORT["case_count"]} candidates={REPORT["candidate_count"]} original_verdicts_preserved={REPORT["all_originals_reproduced"]} fixed_constraints_preserved={REPORT["all_fixed_constraints_preserved"]} process_cpu_s={REPORT["process_cpu_s"]} child_cpu_s={REPORT["child_cpu_s"]} peak_rss_kib={REPORT["peak_rss_kib"]} read_blocks={REPORT["read_blocks"]} write_blocks={REPORT["write_blocks"]} elapsed_s={time.monotonic()-STARTED} policy_frozen={REPORT["policy_frozen"]} admission_changed={REPORT["admission_changed"]} full_submission_allowed={REPORT["full_submission_allowed"]}', flush=True)
