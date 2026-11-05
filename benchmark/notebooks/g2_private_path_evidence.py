# %% [markdown]
# # 1. Private Path Gate Evidence
# Reproduce the installed publication gate on real Git revisions before and after a provenance-reference correction. This CPU metadata stage reads source blobs and hashes; it performs no image, mesh, tensor or dataframe computation.
#
# ## Contents
# - [2. Inputs](#2-inputs)
# - [3. Gate Results](#3-gate-results)
# - [4. Findings](#4-findings)

# %% [markdown]
# ## 2. Inputs
# #### 2.1 Installed Gate & Revisions
# Bind the gate implementation and the source revisions before reading the changed files.

# %%
# Resolve the scheduled source-only audit and require explicit immutable inputs.
import hashlib  # implementation and evidence hashes
import json  # audit receipt
import os  # declared inputs
from pathlib import Path  # evidence paths
import subprocess  # real gate execution
import sys  # pinned interpreter
import time  # elapsed evidence
REPO = Path(os.environ['G2_GATE_REPO']).resolve()
GATE = Path(os.environ['G2_PRIVATE_GATE']).resolve()
OUTPUT = Path(os.environ['G2_GATE_OUTPUT']).resolve()
BASE = os.environ['G2_GATE_BASE']
BEFORE = os.environ['G2_GATE_BEFORE']
AFTER = os.environ['G2_GATE_AFTER']
EXPECTED_SHA = os.environ['G2_GATE_SHA256']
RUN_MODE = os.environ.get('RUN_MODE', 'full')
STARTED = time.monotonic()
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID') or OUTPUT.exists():
    raise ValueError('Gate evidence requires scheduled full mode and a new output')
if hashlib.sha256(GATE.read_bytes()).hexdigest() != EXPECTED_SHA:
    raise ValueError('Installed private-path gate changed')
OUTPUT.mkdir(parents=True)
RESULTS = []
print(f'Gate evidence start job={os.environ["SLURM_JOB_ID"]} gate={GATE} base={BASE} before={BEFORE} after={AFTER}', flush=True)

# %% [markdown]
# ## 3. Gate Results
# #### 3.1 Original Refusal & Corrected Source
# Run the unmodified installed gate on both actual revisions. Retain its complete output and require the original refusal and corrected clean result.

# %%
# Execute the same private-path gate used by the CI template.
for NAME, REVISION, EXPECTED in (('before', BEFORE, 1), ('after', AFTER, 0)):
    COMMAND = [sys.executable, '-B', str(GATE), 'check', '--base', BASE, '--new', REVISION]
    RESULT = subprocess.run(COMMAND, cwd=REPO, env={**os.environ, 'GITTEMU_PRIVATE_LFS_REQUIRED':'0'}, text=True, capture_output=True)
    ROW = {'name':NAME, 'revision':REVISION, 'command':COMMAND, 'returncode':RESULT.returncode, 'stdout':RESULT.stdout, 'stderr':RESULT.stderr}
    (OUTPUT/f'{NAME}.json').write_text(json.dumps(ROW, indent=2)+'\n')
    RESULTS.append(ROW)
    print(f'Gate revision={REVISION} detected_status={RESULT.returncode} expected_status={EXPECTED} stdout={RESULT.stdout!r} stderr={RESULT.stderr!r}', flush=True)
    if RESULT.returncode != EXPECTED:
        raise ValueError(f'Unexpected private-path gate outcome for {NAME}')

# %% [markdown]
# ## 4. Findings
# #### 4.1 Publication Boundary
# Record the reproduced refusal and its correction without replacing the forge CI verdict or changing native qualification evidence.

# %%
# Preserve source bindings and the real gate outcomes.
RECEIPT = {'schema':'g2_private_path_gate_evidence_v1', 'job':os.environ['SLURM_JOB_ID'], 'base':BASE, 'before':BEFORE, 'after':AFTER,
           'gate':{'path':str(GATE),'sha256':EXPECTED_SHA}, 'results':RESULTS, 'elapsed_s':time.monotonic()-STARTED,
           'native_evidence_changed':False, 'forge_ci_passed':False}
TEMP = OUTPUT/'receipt.tmp'
TEMP.write_text(json.dumps(RECEIPT, indent=2)+'\n')
TEMP.replace(OUTPUT/'receipt.json')
print(f'Gate evidence complete elapsed_s={RECEIPT["elapsed_s"]} receipt={OUTPUT/"receipt.json"} forge_ci_passed={RECEIPT["forge_ci_passed"]}', flush=True)
