"""Sample native startup in a separate process so extension calls cannot block telemetry."""
import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time


class NativeTelemetry:
    """Keep the sampler alive through native calls and close it through its input pipe."""

    def __init__(self, uuid, path, budget_mib):
        self.uuid, self.path, self.budget_mib = uuid, Path(path), budget_mib

    def check_budget(self):
        path = self.path.with_name('gpu-budget-exceeded.json')
        if path.exists():
            breach = json.loads(path.read_text())
            raise MemoryError(f'Native process VRAM exceeded grant detected_mib={breach["process_mib"]} grant_mib={breach["budget_mib"]} evidence={path}')

    def __enter__(self):
        self.process = subprocess.Popen([sys.executable, '-B', __file__, '--uuid', self.uuid,
                                         '--parent', str(os.getpid()), '--output', str(self.path),
                                         '--budget-mib', str(self.budget_mib)],
                                        stdin=subprocess.PIPE)
        return self

    def __exit__(self, kind, value, trace):
        self.process.communicate()
        if self.process.returncode:
            raise RuntimeError(f'Native telemetry exited with status={self.process.returncode}')
        if kind is None:
            self.check_budget()


def sample(uuid, parent):
    status = Path(f'/proc/{parent}/status').read_text().splitlines()
    memory = {line.split(':', 1)[0]: line.split(':', 1)[1].strip()
              for line in status if line.startswith(('VmRSS:', 'VmHWM:', 'State:'))}
    gpu = subprocess.check_output(['nvidia-smi', f'--id={uuid}',
                                   '--query-gpu=uuid,utilization.gpu,memory.used,power.draw,temperature.gpu',
                                   '--format=csv,noheader,nounits'], text=True).strip()
    processes = subprocess.check_output(['nvidia-smi', f'--id={uuid}',
                                         '--query-compute-apps=pid,used_gpu_memory',
                                         '--format=csv,noheader,nounits'], text=True).strip()
    fields = Path(f'/proc/{parent}/stat').read_text().rsplit(')', 1)[1].split()
    io = {key: int(value) for key,value in (line.split(':') for line in Path(f'/proc/{parent}/io').read_text().splitlines())}
    network = [line.split(':', 1)[1].split() for line in Path('/proc/net/dev').read_text().splitlines() if ':' in line]
    return {'monotonic_ns': time.monotonic_ns(), 'sample': gpu, 'parent_pid': parent,
            'parent_status': memory, 'device_processes': processes,
            'cpu_seconds': (int(fields[11])+int(fields[12]))/os.sysconf('SC_CLK_TCK'),
            'disk_bytes': io['read_bytes']+io['write_bytes'], 'network_host_bytes': sum(int(row[0])+int(row[8]) for row in network),
            'memory_scope': 'device total and separate process census; other jobs may share the device'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uuid', required=True)
    parser.add_argument('--parent', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget-mib', type=float, required=True)
    args = parser.parse_args()
    cadence = float(os.environ.get('G2_NATIVE_PROJECTION_SAMPLE_S', '1'))
    if cadence <= 0 or args.budget_mib <= 0:
        raise ValueError('GPU cadence and memory grant must be positive')
    print(f'Native telemetry start parent={args.parent} cadence_s={cadence} output={args.output}', flush=True)
    with args.output.open('x') as stream:
        previous = None
        while not select.select([sys.stdin], [], [], cadence)[0]:
            try:
                row = sample(args.uuid, args.parent)
            except FileNotFoundError:
                if Path(f'/proc/{args.parent}').exists():
                    raise
                print(f'Native telemetry parent exited parent={args.parent}', flush=True)
                break
            row['cpu_percent'] = None if previous is None else (row['cpu_seconds']-previous['cpu_seconds'])/(row['monotonic_ns']-previous['monotonic_ns'])*1e11
            previous = row
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            values = [float(line.split(',')[1]) for line in row['device_processes'].splitlines()
                      if line.split(',')[0].strip() == str(args.parent) and line.split(',')[1].strip().isdigit()]
            breach = args.output.with_name('gpu-budget-exceeded.json')
            if values and max(values) > args.budget_mib and not breach.exists():
                payload = {**row, 'process_mib': max(values), 'budget_mib': args.budget_mib}
                temporary = breach.with_suffix('.tmp')
                temporary.write_text(json.dumps(payload) + '\n')
                temporary.replace(breach)
                print(f'Native GPU budget exceeded detected_mib={max(values)} grant_mib={args.budget_mib} evidence={breach}', flush=True)
    print(f'Native telemetry finished parent={args.parent} output={args.output}', flush=True)


if __name__ == '__main__':
    main()
