# %% [markdown]
# # 1. Process Monitor Field Verification
# Replay retained real driver output and exercise the live collector around CUDA reductions of a retained native image. Preserve the original failed sampler receipts. This bounded diagnostic does not qualify a full trajectory.
#
# ## Contents
# - [2. Retained Regression](#2-retained-regression)
# - [3. Live Collector](#3-live-collector)
# - [4. Findings](#4-findings)

# %% [markdown]
# ## 2. Retained Regression
# #### 2.1 Original Driver Bytes
# Check the exact raw output against its original receipt. Preserve every previously accepted counter and unavailable value while accepting whitespace in the terminal command field.

# %%
# Verify real retained rows and replay their original sampling intervals.
import os  # parameters
import sys  # personal source
import json  # retained records
import time  # interval measurement
import subprocess  # device identity
from pathlib import Path  # artifact paths
from types import SimpleNamespace  # retained subprocess response fields
import torch  # real CUDA image reductions
from PIL import Image  # retained rendered image
REPO = Path(os.environ['G2_SAMPLER_REPO']).resolve()
OUTPUT = Path(os.environ['G2_SAMPLER_OUTPUT']).resolve()
RETAINED = Path(os.environ['G2_SAMPLER_RETAINED']).resolve()
IMAGE = Path(os.environ['G2_SAMPLER_IMAGE']).resolve()
MINIMUM = int(os.environ.get('G2_SAMPLER_VERIFY_CYCLES','5'))
STALL_FACTOR = float(os.environ.get('G2_SAMPLER_STALL_FACTOR','10'))
RUN_MODE = os.environ.get('RUN_MODE','full')
STARTED = time.monotonic()
sys.path.insert(0,str(REPO/'benchmark/src/temporal'))
from native_process_activity import pmon_row, parse_sample, ProcessActivity, digest  # production collector
if RUN_MODE!='full' or MINIMUM<2 or STALL_FACTOR<=0 or not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Sampler proof requires a scheduled full-mode verification')
ORIGINAL = {N:digest(RETAINED/N) for N in ('pmon.stdout','pmon.stderr','samples.jsonl','receipt.json','stream.json')}
STREAM = json.loads((RETAINED/'stream.json').read_text())
RECEIPT = json.loads((RETAINED/'receipt.json').read_text())
if ORIGINAL['pmon.stdout']!=STREAM['stdout_sha256'] or ORIGINAL['samples.jsonl']!=RECEIPT['samples_sha256']:
    raise ValueError('Retained monitor bytes changed')
ROWS = SPACED = LEGACY_FAILURES = 0
for LINE in (RETAINED/'pmon.stdout').read_text().splitlines():
    if LINE.startswith('#'):
        if 'pid' in LINE.split():
            NAMES = LINE.lstrip('#').split()
    elif LINE.strip():
        RECORD = pmon_row(LINE,NAMES)
        ROWS += 1
        SPACED += len(LINE.split())>len(NAMES)
        try:
            LEGACY = dict(zip(NAMES,LINE.split(),strict=True))
        except ValueError:
            LEGACY_FAILURES += 1
        else:
            if LEGACY!=RECORD:
                raise ValueError('Previously accepted driver row changed')
SAMPLES = [json.loads(L) for L in (RETAINED/'samples.jsonl').read_text().splitlines()]
for ROW in SAMPLES:
    REPLAY = parse_sample(ROW['uuid'],ROW['parent_pid'],ROW['start_ns'],ROW['host_before'],SimpleNamespace(stdout=ROW['stdout'],stderr=ROW['stderr'],returncode=ROW['returncode']),ROW['end_ns'],ROW['host_after'],ROW['command'])
    if REPLAY!=ROW:
        raise ValueError('Previously accepted sample changed')
if not SPACED or LEGACY_FAILURES!=SPACED:
    raise ValueError('Retained evidence did not reproduce the original field mismatch')
STALL = max((R['end_ns']-R['start_ns'])/1e9 for R in SAMPLES)*STALL_FACTOR
print(f'Retained replay rows={ROWS} whitespace_commands={SPACED} old_parser_failures={LEGACY_FAILURES} unchanged_samples={len(SAMPLES)} stall_s={STALL}',flush=True)

# %% [markdown]
# ## 3. Live Collector
# #### 3.1 Scheduled Image Reduction
# Keep the complete native image on the allocated device. Name the actual notebook kernel with a whitespace-bearing executable path and require the real monitor output to retain that command field.

# %%
# Check the actual allocation and monitor full-resolution CUDA reductions.
UUID = subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
BUDGET = int(subprocess.check_output(['jwst-gpu-budget','--mib'],text=True).strip())
if torch.cuda.device_count()!=1:
    raise ValueError('Sampler proof requires exactly one allocated CUDA device')
DEVICE = torch.cuda.get_device_properties(0)
if 'GPU-'+str(DEVICE.uuid).removeprefix('GPU-')!=UUID:
    raise ValueError('Torch and scheduler device UUID differ')
torch.cuda.set_per_process_memory_fraction(BUDGET*2**20/DEVICE.total_memory)
CPU_THREADS = int(os.environ['SLURM_CPUS_PER_TASK'])
torch.set_num_threads(CPU_THREADS)
with Image.open(IMAGE) as IM:
    RGB = IM.convert('RGB')
    PIXELS = torch.frombuffer(bytearray(RGB.tobytes()),dtype=torch.uint8).reshape(RGB.height,RGB.width,3).to('cuda').to(torch.float32)
BASELINE = PIXELS.mean(dim=(0,1))
torch.cuda.synchronize()
print(f'Live sampler start job={os.environ["SLURM_JOB_ID"]} pid={os.getpid()} executable={sys.executable} gpu={DEVICE.name} uuid={UUID} budget_mib={BUDGET} image={IMAGE} shape={tuple(PIXELS.shape)}',flush=True)
with ProcessActivity(UUID,OUTPUT) as MONITOR:
    PATH = OUTPUT/'process-activity/samples.jsonl'
    LAST = time.monotonic()
    COUNT = 0
    while COUNT<MINIMUM:
        if not torch.equal(PIXELS.mean(dim=(0,1)),BASELINE):
            raise ValueError('Image reduction changed during monitoring')
        torch.cuda.synchronize()
        NEW = len(PATH.read_text().splitlines()) if PATH.exists() else 0
        if NEW>COUNT:
            COUNT,LAST = NEW,time.monotonic()
            print(f'Live sampler progress samples={COUNT} expected_minimum={MINIMUM} peak_cuda_mib={torch.cuda.max_memory_reserved()/2**20}',flush=True)
        if MONITOR.process.poll() is not None or time.monotonic()-LAST>STALL:
            print(f'Sampler liveness process_status={MONITOR.process.poll()} samples={COUNT} last_progress_age_s={time.monotonic()-LAST} path={PATH}',flush=True)
            raise RuntimeError('Live collector stopped progressing')
        time.sleep(int(os.environ.get('G2_NATIVE_PROCESS_SAMPLE_S','1')))
print(f'Live collector closed samples={COUNT} elapsed_s={time.monotonic()-STARTED}',flush=True)

# %% [markdown]
# ## 4. Findings
# #### 4.1 Cleanup & Integrity
# Require completed stream cleanup, matching sample censuses and an actual whitespace-bearing command on the measured process. Keep absent counters explicit and preserve the original failed qualification.

# %%
# Bind real collector outputs and assert that the historical failure remains unchanged.
ROOT = OUTPUT/'process-activity'
LIVE = json.loads((ROOT/'receipt.json').read_text())
STREAM_LIVE = json.loads((ROOT/'stream.json').read_text())
LIVE_ROWS = [json.loads(L) for L in (ROOT/'samples.jsonl').read_text().splitlines()]
NVML = [json.loads(L) for L in (ROOT/'nvml.jsonl').read_text().splitlines()]
if not LIVE['completed'] or LIVE['failure'] or not STREAM_LIVE['completed'] or STREAM_LIVE['stop_reason']!='owner_closed_stdin':
    raise ValueError('Live collector did not finish cleanly')
if LIVE['samples']!=len(LIVE_ROWS) or len(NVML)!=len(LIVE_ROWS) or len(LIVE_ROWS)<MINIMUM:
    raise ValueError('Live collector lost samples')
COMMANDS = []
for LINE in (ROOT/'pmon.stdout').read_text().splitlines():
    if LINE.startswith('#'):
        if 'pid' in LINE.split():
            NAMES = LINE.lstrip('#').split()
    elif LINE.strip():
        ROW = pmon_row(LINE,NAMES)
        if ROW['pid']==str(os.getpid()):
            COMMANDS.append(ROW['command'])
if not any(len(C.split())>1 for C in COMMANDS):
    raise ValueError('Live run did not exercise a whitespace-bearing command for the bound PID')
if {N:digest(RETAINED/N) for N in ORIGINAL}!=ORIGINAL:
    raise ValueError('Historical telemetry changed')
for NAME,EXPECTED in (('pmon.stdout',STREAM_LIVE['stdout_sha256']),('pmon.stderr',STREAM_LIVE['stderr_sha256']),('samples.jsonl',LIVE['samples_sha256']),('nvml.jsonl',LIVE['nvml_sha256'])):
    if digest(ROOT/NAME)!=EXPECTED:
        raise ValueError(f'Live sampler checksum differs: {NAME}')
REPORT = {'schema':'g2_sampler_field_verification_v1','job':os.environ['SLURM_JOB_ID'],'retained_rows':ROWS,'whitespace_commands':SPACED,'legacy_failures':LEGACY_FAILURES,'unchanged_samples':len(SAMPLES),'live_samples':len(LIVE_ROWS),'live_commands':sorted(set(COMMANDS)),'live_cleanup_passed':True,'native_image':{'path':str(IMAGE),'sha256':digest(IMAGE),'shape':list(PIXELS.shape),'mean_rgb':BASELINE.tolist()},'device_uuid':UUID,'budget_mib':BUDGET,'peak_cuda_reserved_mib':torch.cuda.max_memory_reserved()/2**20,'unavailable_sm_samples':sum(R['sm_percent'] is None for R in LIVE_ROWS),'unavailable_memory_samples':sum(R['fb_mib'] is None for R in LIVE_ROWS),'original_files':ORIGINAL,'original_failure':RECEIPT['failure'],'original_completed':RECEIPT['completed'],'old_run_qualified':False,'long_run_qualified':False,'implementation_sha256':digest(REPO/'benchmark/src/temporal/native_process_activity.py'),'elapsed_s':time.monotonic()-STARTED}
TMP = OUTPUT/'report.tmp'
TMP.write_text(json.dumps(REPORT,indent=2)+'\n')
TMP.replace(OUTPUT/'report.json')
print(f'Sampler verification complete report={OUTPUT/"report.json"} retained_rows={ROWS} live_samples={len(LIVE_ROWS)} commands={REPORT["live_commands"]} old_run_qualified={False} elapsed_s={REPORT["elapsed_s"]}',flush=True)
