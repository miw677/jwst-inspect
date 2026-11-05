# %% [markdown]
# # 1. Observation Boundary Evidence
# Audit the complete retained native model-call census for G2-16. Bind each recorded RGB request to its causal capture, reject undeclared nested fields and preserve the distinction between model inputs and the scripted controller's separate native state.
#
# ## Contents
# - [2. Source & Execution](#2-source--execution)
# - [3. Complete Native Audit](#3-complete-native-audit)
# - [4. Refusal Evidence](#4-refusal-evidence)
# - [5. Findings & Artifacts](#5-findings--artifacts)

# %% [markdown]
# ## 2. Source & Execution
# ### 2.1 Metadata Audit Parameters
# Run on the CPU partition. Parse retained JSON journals and stream file hashes without decoding images, loading tensors or rerunning inference. Full mode audits the entire supplied native attempt.

# %%
# Require a scheduled execution and explicit retained source and output roots.
import importlib.metadata  # pinned environment versions
import csv  # run-channel inventory
import io  # captured test output
import json  # source metadata
import os  # run configuration
from pathlib import Path  # evidence locations
import resource  # host resource counters
import subprocess  # scheduler accounting
import sys  # personal source modules
import time  # elapsed phase times
import unittest  # real-record refusal checks

REPO = Path(os.environ['G2_BOUNDARY_REPO']).resolve()
INPUT = Path(os.environ['G2_BOUNDARY_INPUT']).resolve()
OUTPUT = Path(os.environ['G2_BOUNDARY_OUTPUT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
if RUN_MODE not in ('full', 'test'):
    raise ValueError(f'Unknown run mode: {RUN_MODE}')
if OUTPUT == INPUT or OUTPUT.is_relative_to(INPUT) or INPUT.is_relative_to(OUTPUT):
    raise ValueError('Audit output must be separate from retained native evidence')
sys.path.insert(0, str(REPO/'benchmark/src/temporal'))
from handoff import digest, install, load_json  # immutable evidence
from validate_live_delivery import run  # complete causal replay
import run_measurement_register as run_register  # native channel reconciliation
OUTPUT.mkdir(parents=True, exist_ok=True)
NATIVE = load_json(INPUT/'started.json')
PHASES = {}
print(f'Observation audit job={JOB} source_job={NATIVE["job_id"]} mode={RUN_MODE} input={INPUT} output={OUTPUT} classification=metadata_and_hashes_only', flush=True)

# %% [markdown]
# ## 3. Complete Native Audit
# ### 3.1 Callback, Request & Ledger Census
# Verify the native clock, capture receipts, delivery selection, model requests, controller receipts and complete unfiltered ledger. Bind nested image metadata and observation identity; timestamps must precede the actual selection epoch. Separate monotonic host callback durations from simulation advancement, including when the simulation pauses for inference.

# %%
# Replay all retained metadata through the hardened audit without rerunning the model.
PHASE_STARTED = time.monotonic()
print(f'Native audit starting root={INPUT}', flush=True)
AUDIT = run(INPUT, OUTPUT/'audit')
PHASES['native_audit_s'] = time.monotonic()-PHASE_STARTED
ACCOUNTING = subprocess.check_output(['sacct', '-j', str(NATIVE['job_id']), '--parsable2', '--format=JobID,State,Elapsed,ExitCode'], text=True)
ACCOUNTING_ROWS = [line.split('|') for line in ACCOUNTING.splitlines()[1:] if line]
if not any(row[0] == str(NATIVE['job_id']) and row[1] == 'COMPLETED' and row[3] == '0:0' for row in ACCOUNTING_ROWS):
    raise ValueError('Retained native job lacks successful terminal accounting')
(OUTPUT/'native-accounting.txt.tmp').write_text(ACCOUNTING)
(OUTPUT/'native-accounting.txt.tmp').replace(OUTPUT/'native-accounting.txt')
print(f'Native audit calls={AUDIT["model_calls"]} decisions={sum(row["decisions"] for row in AUDIT["roles"].values())} forbidden_fields={AUDIT["forbidden_input_fields"]} elapsed_s={PHASES["native_audit_s"]}', flush=True)
print(f'Callback timing measured={AUDIT["callback_timing"]} evidence={OUTPUT/"audit/callback_timing.csv"}', flush=True)

# %% [markdown]
# ## 4. Refusal Evidence
# ### 4.1 Edits To Actual Recorded Requests
# Exercise altered copies of the real metadata at both envelope levels. Keep the original native files unchanged. This proves validator refusals, not new rejected model executions.

# %%
# Require all source-backed boundary and delivery checks to execute without skips.
PHASE_STARTED = time.monotonic()
os.environ['G2_LIVE_DELIVERY_TEST_INPUT'] = str(INPUT)
os.environ['G2_RUN_REGISTER_ROOT'] = str(INPUT.parent)
os.environ['G2_RUN_REGISTER_AUDIT'] = str(OUTPUT/'audit/summary.json')
sys.path.insert(0, str(REPO/'benchmark/tests'))
SUITE = unittest.TestLoader().loadTestsFromNames(['test_g2_inference_boundary', 'test_g2_live_delivery', 'test_g2_run_measurement_register'])
STREAM = io.StringIO()
print(f'Real-record refusal checks starting input={INPUT}', flush=True)
TESTS = unittest.TextTestRunner(stream=STREAM, verbosity=2).run(SUITE)
print(STREAM.getvalue(), flush=True)
(OUTPUT/'tests.log.tmp').write_text(STREAM.getvalue())
(OUTPUT/'tests.log.tmp').replace(OUTPUT/'tests.log')
if not TESTS.wasSuccessful() or TESTS.skipped:
    raise AssertionError('Every retained-record boundary check must pass without skips')
PHASES['refusal_checks_s'] = time.monotonic()-PHASE_STARTED
print(f'Real-record checks passed={TESTS.testsRun} skipped={len(TESTS.skipped)} elapsed_s={PHASES["refusal_checks_s"]}', flush=True)

# %% [markdown]
# ### 4.2 Run-Specific Measurement Register
# Reconcile every exported channel with the original native producer declaration. Measure acquisition cadence and observed delivery in simulation time from the complete retained census. Keep synthetic provenance, unresolved physical budgets and actual model consumption separate.

# %%
# Export the source-bound register and a reviewer-readable channel inventory.
PHASE_STARTED = time.monotonic()
print(f'Run-register reconciliation starting source={INPUT.parent}', flush=True)
REGISTER = run_register.build(INPUT.parent, OUTPUT/'audit/summary.json')
REGISTER_CHECK = run_register.validate(REGISTER, INPUT.parent, OUTPUT/'audit/summary.json')
install(OUTPUT/'run_measurement_register.json', REGISTER)
CSV_PATH = OUTPUT/'channels.csv'
TEMPORARY = CSV_PATH.with_suffix('.csv.tmp')
with TEMPORARY.open('w', newline='') as HANDLE:
    WRITER = csv.DictWriter(HANDLE, fieldnames=['role', 'channel', 'scope', 'source_kind', 'units', 'declared_period_ns', 'recorded_samples', 'model_input_permitted', 'model_consumption'])
    WRITER.writeheader()
    for ROLE, ROLE_REGISTER in REGISTER['roles'].items():
        for NAME, CHANNEL in ROLE_REGISTER['telemetry'].items():
            DECLARATION = CHANNEL['declaration']
            WRITER.writerow({'role': ROLE, 'channel': NAME, **{key: DECLARATION[key] for key in ('scope', 'source_kind', 'units')},
                             'declared_period_ns': DECLARATION['sample_period_ns'],
                             **{key: CHANNEL[key] for key in ('recorded_samples', 'model_input_permitted', 'model_consumption')}})
TEMPORARY.replace(CSV_PATH)
TIMING_PATH = OUTPUT/'timing.csv'
TEMPORARY = TIMING_PATH.with_suffix('.csv.tmp')
with TEMPORARY.open('w', newline='') as HANDLE:
    WRITER = csv.DictWriter(HANDLE, fieldnames=['role', 'channel', 'clock_domain', 'sample_id', 'acquisition_ns', 'arrival_ns', 'delivery_latency_ns'])
    WRITER.writeheader()
    for ROLE, ROLE_REGISTER in REGISTER['roles'].items():
        for NAME, CHANNEL in {'camera_rgb': ROLE_REGISTER['camera'], **ROLE_REGISTER['telemetry']}.items():
            TIMING = CHANNEL['observed_timing']
            for EVENT in TIMING['events']:
                WRITER.writerow({'role': ROLE, 'channel': NAME, 'clock_domain': TIMING['clock_domain'], **EVENT})
            print(f'Observed timing role={ROLE} channel={NAME} acquisitions={TIMING["recorded_samples"]} rate_hz={TIMING["achieved_rate_hz"]} arrivals={TIMING["observed_arrivals"]} unavailable={TIMING["unavailable_arrivals"]} delay_ns={TIMING["delivery_latency_ns"]} clock={TIMING["clock_domain"]}', flush=True)
TEMPORARY.replace(TIMING_PATH)
PHASES['run_register_s'] = time.monotonic()-PHASE_STARTED
print(f'Run-register roles={REGISTER_CHECK["roles"]} telemetry_declarations={REGISTER_CHECK["telemetry_declarations"]} recorded_samples={REGISTER_CHECK["recorded_samples"]} RGB_model_calls={REGISTER_CHECK["model_calls"]} calibrated={REGISTER_CHECK["sensor_calibrated"]}', flush=True)

# %% [markdown]
# ## 5. Findings & Artifacts
# ### 5.1 Qualified Receipt
# Retain request digests per decision, the complete source census and refusal outputs. This evidence concerns the recorded component-model request boundary. It does not establish an observation-only whole controller, calibrated sensors, dynamics acceptance or a completed mission.

# %%
# Record the measured audit and its exact implementation inputs.
USAGE = resource.getrusage(resource.RUSAGE_SELF)
SOURCES = ['benchmark/src/temporal/validate_live_delivery.py', 'benchmark/tests/test_g2_inference_boundary.py', 'benchmark/tests/test_g2_live_delivery.py', 'benchmark/notebooks/g2_16_inference_boundary.py', 'benchmark/src/temporal/run_measurement_register.py', 'benchmark/tests/test_g2_run_measurement_register.py']
REPORT = {'schema': 'g2_observation_boundary_proof_v1', 'job_id': JOB, 'native_job_id': NATIVE['job_id'],
          'run_mode': RUN_MODE, 'native_root': str(INPUT), 'request_boundary': AUDIT['request_boundary'],
          'model_calls': AUDIT['model_calls'], 'decisions': sum(row['decisions'] for row in AUDIT['roles'].values()),
          'forbidden_input_fields': AUDIT['forbidden_input_fields'], 'premature_model_calls': AUDIT['premature_model_calls'],
          'callback_timing': AUDIT['callback_timing'],
          'checks_passed': TESTS.testsRun, 'checks_skipped': len(TESTS.skipped),
          'run_register': REGISTER_CHECK, 'run_register_sha256': digest(OUTPUT/'run_measurement_register.json'),
          'sources': {name: digest(REPO/name) for name in SOURCES},
          'audit_sha256': digest(OUTPUT/'audit/summary.json'), 'phases': PHASES,
          'cpu_user_s': USAGE.ru_utime, 'cpu_system_s': USAGE.ru_stime, 'peak_rss_kib': USAGE.ru_maxrss,
          'elapsed_s': time.monotonic()-STARTED, 'environment': {name: importlib.metadata.version(name) for name in ('jsonschema', 'referencing', 'nbformat', 'nbclient', 'nbconvert')},
          'new_inference_executed': False, 'whole_controller_observation_only': False, 'operational_ready': False,
          'qualification': AUDIT['request_boundary_scope']}
install(OUTPUT/'receipt.json', REPORT)
install(OUTPUT/'artifacts.json', {str(path.relative_to(OUTPUT)): {'sha256': digest(path), 'bytes': path.stat().st_size} for path in sorted(OUTPUT.rglob('*')) if path.is_file() and path.suffix in ('.json', '.csv', '.txt', '.log')})
print(f'Boundary conclusion calls={REPORT["model_calls"]} decisions={REPORT["decisions"]} tests_passed={REPORT["checks_passed"]} forbidden_fields={REPORT["forbidden_input_fields"]} new_inference={REPORT["new_inference_executed"]} operational_ready={REPORT["operational_ready"]} elapsed_s={REPORT["elapsed_s"]} receipt={OUTPUT / "receipt.json"}', flush=True)
