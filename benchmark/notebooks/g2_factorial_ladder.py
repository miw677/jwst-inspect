# %% [markdown]
# # 1. Factorial Sizing Comparison
# Verify retained native measurements before selecting a task-thread operating point. This CPU metadata and hash audit consumes completed GPU proof artifacts; it does not render images or recompute tensor results.
#
# ## Contents
# - [2. Inputs](#2-inputs)
# - [3. Admission](#3-admission)
# - [4. Findings](#4-findings)

# %% [markdown]
# ## 2. Inputs
# #### 2.1 Completed Measurements
# Resolve each measured native prefix and derive its throughput without treating an unfinished or unqualified measurement as accepted.

# %%
# Load the declared ladder and derive the candidate from stored native timings.
import os  # scheduled parameters
import sys  # personal source imports
import time  # elapsed measurement
from pathlib import Path  # artifact locations
REPO = Path(os.environ['G2_LADDER_REPO']).resolve()
POINTS = Path(os.environ['G2_LADDER_POINTS']).resolve()
OUTPUT = Path(os.environ['G2_LADDER_OUTPUT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE','full')
STARTED = time.monotonic()
sys.path[:0] = [str(REPO/'benchmark/src/experiments'),str(REPO/'benchmark/src/temporal')]
from handoff import digest, install, load_json  # artifact bindings
from factorial_activity_admission import assess  # complete retained evidence checks
if RUN_MODE!='full' or not os.environ.get('SLURM_JOB_ID') or OUTPUT.exists():
    raise ValueError('Ladder assessment requires a new output and scheduled full mode')
ROWS = load_json(POINTS)
CANDIDATES = []
for ROW in ROWS:
    ROOT = Path(ROW['attempt'])
    NATIVE = load_json(ROOT/'run/native/result.json')
    SIZING = load_json(ROOT/'configuration/sizing.json')
    if ROW['job']!=(ROOT/'job_id.txt').read_text().strip() or ROW['threads']!=SIZING['task_threads']['value']:
        raise ValueError('Ladder job or thread binding changed')
    CANDIDATES.append({'root':str(ROOT),'threads':int(ROW['threads']),'throughput':len(NATIVE['arms'])*NATIVE['probe_steps']/NATIVE['elapsed_s']})
SELECTED = max(CANDIDATES,key=lambda R:(R['throughput'],-R['threads']))['root']
print(f'Ladder assessment start job={os.environ["SLURM_JOB_ID"]} points={len(ROWS)} candidate={SELECTED} source={POINTS}',flush=True)

# %% [markdown]
# ## 3. Admission
# #### 3.1 Source, Science & Activity
# Require matching inputs, executed notebooks, successful scheduler outcomes, exact artifact hashes, effective task counts and complete native-PID activity. Evaluate memory headroom and throughput flatness using the configured gates.

# %%
# Run the retained-artifact admission without waiving a failed check.
REPORT = assess([Path(R['attempt']) for R in ROWS],OUTPUT/'admission',SELECTED)
for P in REPORT['points']:
    print(f'Ladder point job={P["job"]} threads={P["value"]} accepted_decisions={P["decisions"]} native_elapsed_s={P["elapsed_s"]} decisions_per_s={P["throughput"]} activity_qualified={P["activity"]["qualified"]} sm_median={P["activity"]["sm_median"]} peak_process_mib={P["activity"]["peak_process_vram_mib"]}',flush=True)
print(f'Ladder admission eligible={REPORT["eligible"]} checks={REPORT["checks"]} relative_throughput_change={REPORT["last_relative_throughput_change"]} configured_flat_tolerance={REPORT["flat_tolerance"]}',flush=True)

# %% [markdown]
# ## 4. Findings
# #### 4.1 Qualification Boundary
# Keep an ineligible ladder explicit. A qualifying prefix establishes an operating point only; event-window, full-mission and long-run telemetry acceptance remain separate.

# %%
# Bind the assessment to every measured source and preserve the full-flight boundary.
PROOF = {'schema':'g2_factorial_ladder_proof_v1','job':os.environ['SLURM_JOB_ID'],'points':{'path':str(POINTS),'sha256':digest(POINTS)},'admission':{'path':str(OUTPUT/'admission/receipt.json'),'sha256':digest(OUTPUT/'admission/receipt.json')},'eligible':REPORT['eligible'],'selected':REPORT['selected'],'implementation_sha256':digest(REPO/'benchmark/src/experiments/factorial_activity_admission.py'),'elapsed_s':time.monotonic()-STARTED,'full_flight_accepted':False}
install(OUTPUT/'receipt.json',PROOF)
print(f'Ladder assessment complete eligible={PROOF["eligible"]} selected={PROOF["selected"]} receipt={OUTPUT/"receipt.json"} elapsed_s={PROOF["elapsed_s"]}',flush=True)
