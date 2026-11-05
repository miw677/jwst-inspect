"""Inventory interrupted native evidence without repairing or relabeling it."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from tqdm import tqdm


def run(native, output, *, accounting_reference=None):
    """Bind surviving bytes and distinguish a complete arm from accepted reuse."""
    native, output = Path(native).resolve(), Path(output).resolve()
    if output == native or native in output.parents or output in native.parents:
        raise ValueError('Audit output must be separate from retained input')
    output.mkdir(parents=True, exist_ok=False)
    load = lambda p: json.loads(p.read_text())
    started = load(native/'started.json')
    job = started['job_id']
    if not str(job).isdecimal():
        raise ValueError('Invalid retained job identity')
    if accounting_reference is None:
        accounting = subprocess.check_output(['sacct','-j',job,'--parsable2','--format=JobID,State,Elapsed,ExitCode'],text=True)
    else:
        accounting_path = Path(accounting_reference['path']).resolve(strict=True)
        if hashlib.sha256(accounting_path.read_bytes()).hexdigest() != accounting_reference['sha256']:
            raise ValueError('Retained scheduler accounting changed')
        accounting = accounting_path.read_text()
    records = list(csv.DictReader(accounting.splitlines(),delimiter='|'))
    exact = [r for r in records if r['JobID']==job]
    if len(exact)!=1 or exact[0]['State'] not in ('TIMEOUT','COMPLETED','FAILED','CANCELLED','NODE_FAIL'):
        raise ValueError('Retained source must belong to a terminal job')
    (output/'accounting.csv').write_text(accounting)
    cadence = float(os.environ.get('G2_ARM_AUDIT_HEARTBEAT_S','30'))
    if cadence <= 0:
        raise ValueError('Audit heartbeat must be positive')
    files = sorted(p for p in native.rglob('*') if p.is_file())
    last = time.monotonic()
    print(f'Retained native inventory start job={job} files={len(files)} input={native}',flush=True)
    with (output/'inventory.csv').open('x',newline='') as stream:
        writer = csv.writer(stream); writer.writerow(('path','bytes','sha256'))
        for index,p in enumerate(tqdm(files,desc='Retained file hashes')):
            if p.is_symlink():
                raise ValueError('Retained native evidence contains a symlink')
            before = p.stat()
            with p.open('rb') as source:
                checksum = hashlib.file_digest(source,'sha256').hexdigest()
            after = p.stat()
            if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):
                raise ValueError(f'Retained evidence changed during audit: {p}')
            writer.writerow((str(p.relative_to(native)),after.st_size,checksum))
            if time.monotonic()-last >= cadence:
                stream.flush();print(f'Retained inventory files={index+1}/{len(files)} path={output}',flush=True);last=time.monotonic()
    if files != sorted(p for p in native.rglob('*') if p.is_file()):
        raise ValueError('Retained native file census changed during audit')
    admission = load(native/'admission.json')
    expected = admission['settings']['max_steps']
    if type(expected) is not int or expected <= 0:
        raise ValueError('Native admission has invalid horizon')
    roles = {}
    for role in admission['protocol']['arms']:
        root = native/role
        events = sorted(root.glob('progress/event_*.json'),key=lambda p:int(p.stem.split('_')[-1]))
        steps = [load(p)['step'] for p in events]
        status = load(root/'native/status.json') if (root/'native/status.json').exists() else {}
        controls = load(root/'controls/result.json') if (root/'controls/result.json').exists() else {}
        callback = load(root/'factorial-activity/receipt.json') if (root/'factorial-activity/receipt.json').exists() else {}
        trace = root/'factorial-activity/spans.jsonl'
        trace_hash = hashlib.sha256(trace.read_bytes()).hexdigest() if trace.exists() else None
        complete = len(steps)==expected and steps==list(range(1,expected+1)) and status.get('saved_rows')==expected and status.get('state')=='completed' and controls.get('decisions')==expected and callback.get('spans')==expected and callback.get('failed') is False and callback.get('trace_sha256')==trace_hash
        roles[role]={'recorded_decisions':len(steps),'expected_decisions':expected,'contiguous':steps==list(range(1,len(steps)+1)), 'capture_complete':complete,'task_success':status.get('latest',{}).get('task_success'),'termination_reason':status.get('latest',{}).get('termination_reason'),'reuse_accepted':False,'next':'Independent arm validation and original telemetry qualification' if complete else 'Preserve partial captures; native state resume unsupported'}
    with (output/'inventory.csv').open('rb') as stream:
        inventory_hash=hashlib.file_digest(stream,'sha256').hexdigest()
    result={'schema':'g2_retained_arm_audit_v1','native':str(native),'job':job,'scheduler':exact[0],'files':len(files),'inventory_sha256':inventory_hash,'roles':roles,'source_modified':False,'historical_integrity_claim':False,'paired_acceptance':False,'qualification':'New inventory binds surviving bytes; it cannot prove their pre-timeout identity or replace scientific validation.'}
    if accounting_reference is not None:
        result['accounting_reference'] = accounting_reference
    (output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'Retained arm audit result={result}',flush=True)
    return result
