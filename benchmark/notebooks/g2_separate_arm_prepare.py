# %% [markdown]
# # 1. Separate Arm Preparation
# Prepare a complete enrolled arm from successful native measurements and retained slow-phase timing. This CPU stage reads metadata and hashes; it starts no renderer and submits no GPU job.
#
# ## Contents
# - [2. Measured Preparation](#2-measured-preparation)

# %% [markdown]
# ## 2. Measured Preparation
# #### 2.1 Source Compatibility & Admission
# Require the exact separate-arm transformation, complete measurement evidence and the installed preflight before writing a submission plan.

# %%
# Bind matching measurements and preserve a refusal before any full capture submission.
import os  # declared paths
import sys  # source imports
from pathlib import Path  # retained attempts
import json  # measurement selection
import subprocess  # standalone launch verification
REPO=Path(os.environ['G2_SEPARATE_REPO'])
ATTEMPTS=Path(os.environ['G2_SEPARATE_ATTEMPTS'])
RETAINED=Path(os.environ['G2_SEPARATE_RETAINED'])
ORIGINAL=Path(os.environ.get('G2_SEPARATE_COMPATIBILITY_ORIGINAL',str(RETAINED)))
CLOSURE=Path(os.environ['G2_SEPARATE_MONITORING_CLOSURE'])
OUTPUT=Path(os.environ['G2_SEPARATE_OUTPUT'])
REJECTED=json.loads(os.environ.get('G2_SEPARATE_REJECTED','[]'))
sys.path[:0]=[str(REPO/'benchmark/src/experiments'),str(REPO/'benchmark/src/temporal')]
from separate_arm_full import prepare  # measured full-arm launcher
from separate_arm_compatibility import run as compatibility  # explicit source transformation
from operating_run_watch import proof  # real incomplete-capture refusal
from full_flight_launch import write  # retained preparation checks
if not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Full preparation requires scheduled metadata execution')
POINTS=[Path(row['attempt']) for row in json.loads(ATTEMPTS.read_text())]
SELECTED=Path(json.loads(CLOSURE.read_text())['gate']['selected'])
if SELECTED not in POINTS:
    raise ValueError('Full preparation omitted the selected operating point')
SAMPLER_PROOF={key:os.environ[key] for key in ('G2_SEPARATE_SAMPLER_NORMAL','G2_SEPARATE_SAMPLER_FAULT') if key in os.environ}
if SAMPLER_PROOF:
    try:
        for KEY in SAMPLER_PROOF:
            del os.environ[KEY]
        try:
            compatibility(ORIGINAL,SELECTED,OUTPUT/'without-sampler-proof')
        except ValueError as ERROR:
            if not str(ERROR).startswith('Separate arm changes runtime dependencies without sampler proof:'):
                raise
            print(f'Unproven sampler change refused reason={ERROR}',flush=True)
        else:
            raise ValueError('Changed sampler unexpectedly passed without its native proof')
    finally:
        os.environ.update(SAMPLER_PROOF)
COMPATIBLE=OUTPUT/'compatibility'/SELECTED.name
compatibility(ORIGINAL,SELECTED,COMPATIBLE)
ATTEMPT=prepare(POINTS,RETAINED,OUTPUT/'preparation',rejected=REJECTED,
                monitoring_closure=CLOSURE,compatibility=[COMPATIBLE/'receipt.json'])
subprocess.run([sys.executable,'-B',str(REPO/'benchmark/src/experiments/full_flight_launch.py'),
                'check','--attempt',str(ATTEMPT)],check=True)
REFUSALS={str(PATH):proof(PATH) for PATH in (ATTEMPT,RETAINED)}
write(OUTPUT/'incomplete-capture-refusals.json',REFUSALS)
if any(REPORT['proof_outputs_valid'] for REPORT in REFUSALS.values()):
    raise ValueError('Unexecuted or telemetry-rejected capture unexpectedly passed watcher proof')
print(f'Actual incomplete-capture watcher refusals verified paths={list(REFUSALS)}',flush=True)
print(f'Separate arm prepared attempt={ATTEMPT} submitted={False} output={OUTPUT}',flush=True)
