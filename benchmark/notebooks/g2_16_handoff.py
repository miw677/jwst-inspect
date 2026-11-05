# %% [markdown]
# # 1. G2-16 Receiving & Handoff
# Verify current published receiving metadata before assembling the observation specification and retained native inference proof. Keep historical pin mismatches, physical calibration and native-frame validation explicit.
#
# ## Contents
# - [2. Inputs & Execution](#2-inputs--execution)
# - [3. Receiving Compatibility](#3-receiving-compatibility)
# - [4. Handoff Package](#4-handoff-package)
# - [5. Findings & Conclusion](#5-findings--conclusion)

# %% [markdown]
# ## 2. Inputs & Execution
# ### 2.1 Metadata-Only Allocation
# Parse source contracts, notebook records and publication manifests. Stream file hashes without decoding images or loading simulation buffers. Use the CPU partition for this metadata-only audit.

# %%
# Require a scheduled full-mode proof and explicit input/output locations.
import csv  # reviewable compatibility changes
import importlib.metadata  # environment pins
import io  # test logs
import os  # execution parameters
from pathlib import Path  # evidence locations
import resource  # host counters
import sys  # source imports
import time  # phase durations
import unittest  # real-metadata refusal checks

REPO = Path(os.environ['G2_HANDOFF_REPO']).resolve()
RETAINED = Path(os.environ['G2_HANDOFF_RETAINED']).resolve()
OUTPUT = Path(os.environ['G2_HANDOFF_OUTPUT']).resolve()
NATIVE_REPORT = os.environ.get('G2_HANDOFF_NATIVE_REPORT')
NATIVE_ATTEMPT = os.environ.get('G2_HANDOFF_NATIVE_ATTEMPT')
RUN_MODE = os.environ.get('RUN_MODE', 'full')
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
if RUN_MODE not in ('full', 'test'):
    raise ValueError(f'Unknown run mode: {RUN_MODE}')
sys.path.insert(0, str(REPO/'benchmark/src/validation'))
import measurement_register as register  # immutable metadata writing
from g2_receiving_compatibility import verify  # publication and receiving checks
from g2_16_handoff import assemble  # source-bound review package
OUTPUT.mkdir(parents=True, exist_ok=True)
PHASES = {}
print(f'G2-16 handoff job={JOB} mode={RUN_MODE} retained={RETAINED} output={OUTPUT} classification=metadata_and_hashes_only', flush=True)

# %% [markdown]
# ## 3. Receiving Compatibility
# ### 3.1 Published Sources & Semantic Changes
# Verify current pointers and manifest members. Compare each historical register change and copied sensor section; preserve the frame-graph wording discrepancy and unavailable target/world binding.

# %%
# Complete receiving verification before packaging any acceptance claims.
PHASE_START = time.monotonic()
COMPATIBILITY = verify(REPO/'benchmark')
register.write(OUTPUT/'compatibility.json', COMPATIBILITY)
with (OUTPUT/'receiving_changes.csv.tmp').open('w', newline='') as STREAM:
    WRITER = csv.DictWriter(STREAM, fieldnames=['path', 'before_present', 'after_present', 'before', 'after', 'receiving_rule'])
    WRITER.writeheader()
    WRITER.writerows(COMPATIBILITY['mapped_changes'])
(OUTPUT/'receiving_changes.csv.tmp').replace(OUTPUT/'receiving_changes.csv')
PHASES['compatibility_s'] = time.monotonic()-PHASE_START
print(f'Receiving status={COMPATIBILITY["status"]} publications_members={len(COMPATIBILITY["publications"])} mapped_changes={len(COMPATIBILITY["mapped_changes"])} cameras={len(COMPATIBILITY["camera_bindings"])} gaps={COMPATIBILITY["gaps"]}', flush=True)

# %% [markdown]
# ### 3.2 Refusal Checks
# Exercise altered copies of real metadata and retained proof. Reject missing mappings, changed pins, noncurrent publications and damaged or incomplete proof without claiming rejected simulator executions.

# %%
# Retain all receiving and proof test results and refuse skipped evidence checks.
PHASE_START = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/tests'))
TEST_NAMES = ['test_g2_16_handoff.CompatibilityTests', 'test_g2_16_handoff.HandoffProofTests', 'test_g2_handover']
if NATIVE_REPORT is not None:
    TEST_NAMES.append('test_g2_16_handoff.NativeProofTests')
SUITE = unittest.TestLoader().loadTestsFromNames(TEST_NAMES)
STREAM = io.StringIO()
TESTS = unittest.TextTestRunner(stream=STREAM, verbosity=2).run(SUITE)
(OUTPUT/'tests.log.tmp').write_text(STREAM.getvalue())
(OUTPUT/'tests.log.tmp').replace(OUTPUT/'tests.log')
print(STREAM.getvalue(), flush=True)
if not TESTS.wasSuccessful() or TESTS.skipped:
    raise AssertionError('Every receiving and retained-proof check must pass without skips')
PHASES['checks_s'] = time.monotonic()-PHASE_START
print(f'Receiving checks passed={TESTS.testsRun} skipped={len(TESTS.skipped)} elapsed_s={PHASES["checks_s"]}', flush=True)

# %% [markdown]
# ## 4. Handoff Package
# ### 4.1 Contracts, Original Proof & Acceptance
# Copy the hash-verified original notebook and HTML with their full proof manifest. Rebuild the default measurement coverage and mission-prior declaration. Preserve every unavailable physical quantity and pending delivery gate.

# %%
# Assemble a fresh review package after successful compatibility verification.
PHASE_START = time.monotonic()
HANDOFF = assemble(REPO/'benchmark', RETAINED, OUTPUT/'package', native_report=NATIVE_REPORT, native_attempt=NATIVE_ATTEMPT)
PHASES['packaging_s'] = time.monotonic()-PHASE_START
print(f'Handoff acceptance={HANDOFF["acceptance"]} status={HANDOFF["status"]} package={OUTPUT/"package"}', flush=True)

# %% [markdown]
# ## 5. Findings & Conclusion
# ### 5.1 Qualified Proof Receipt
# Report verified specification metadata and retained-run evidence. Keep native geometry, physical calibration, full mission acceptance, standard PDF export and sealed custody outside the completed claim.

# %%
# Bind the final report to source code, artifacts and measured execution resources.
USAGE = resource.getrusage(resource.RUSAGE_SELF)
SOURCES = ['benchmark/src/validation/g2_receiving_compatibility.py', 'benchmark/src/validation/g2_16_handoff.py', 'benchmark/src/validation/reconcile_g2_handover.py', 'benchmark/src/validation/validate_g2_handover.py', 'benchmark/src/validation/measurement_register.py', 'benchmark/src/validation/mission_information.py', 'benchmark/tests/test_g2_16_handoff.py', 'benchmark/tests/test_g2_handover.py', 'benchmark/notebooks/g2_16_handoff.py']
REPORT = {'schema': 'g2_16_handoff_proof_v1', 'job_id': JOB, 'run_mode': RUN_MODE,
          'source_proof_job': HANDOFF['source_proof_job'], 'checks_passed': TESTS.testsRun,
          'checks_skipped': len(TESTS.skipped), 'mapped_changes': len(COMPATIBILITY['mapped_changes']),
          'cameras': len(COMPATIBILITY['camera_bindings']), 'published_members': len(COMPATIBILITY['publications']),
          'compatibility': COMPATIBILITY['status'], 'acceptance': HANDOFF['acceptance'],
          'sources': {name: register.digest(REPO/name) for name in SOURCES}, 'phases': PHASES,
          'package_manifest_sha256': register.digest(OUTPUT/'package/manifest.json'),
          'cpu_user_s': USAGE.ru_utime, 'cpu_system_s': USAGE.ru_stime, 'peak_rss_kib': USAGE.ru_maxrss,
          'elapsed_s': time.monotonic()-STARTED, 'environment': {name: importlib.metadata.version(name) for name in ('PyYAML', 'nbformat', 'nbclient', 'nbconvert')},
          'operational_ready': False, 'sealed_custody': False, 'pdf_export': 'pending_standard_export'}
REPORT['sources']['benchmark/src/validation/g2_16_native_proof.py'] = register.digest(REPO/'benchmark/src/validation/g2_16_native_proof.py')
REPORT['native_guard'] = HANDOFF.get('native_guard')
register.write(OUTPUT/'receipt.json', REPORT)
print(f'Handoff conclusion job={JOB} checks={REPORT["checks_passed"]} mapped_changes={REPORT["mapped_changes"]} cameras={REPORT["cameras"]} compatibility={REPORT["compatibility"]} sealed={REPORT["sealed_custody"]} elapsed_s={REPORT["elapsed_s"]} receipt={OUTPUT/"receipt.json"}', flush=True)
