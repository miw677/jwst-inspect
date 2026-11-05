"""Keep the native process monitor alive across complete sampling cycles."""
import math
from pathlib import Path
import hashlib
import io
import json
import os
import select
import signal
import subprocess
import sys
import time
from types import SimpleNamespace


def cycles(uuid, pid, cadence, output, host, parse, *, stop_fd=None):
    """Retain raw cycles and stop only the collector when its owner closes stdin."""
    command = ['nvidia-smi', 'pmon', '-i', uuid, '-s', 'um', '-d', str(cadence), '-o', 'T']
    factor = float(os.environ.get('G2_ACTIVITY_MAX_GAP_CADENCES', '2'))
    stall = float(os.environ.get('G2_NATIVE_PMON_STALL_S', '18.45230811'))
    if not math.isfinite(factor) or factor <= 0 or not math.isfinite(stall) or stall <= cadence*factor:
        raise ValueError('Native stream coverage window must be finite and positive')
    with (output/'pmon.stdout').open('xb') as raw, (output/'pmon.stderr').open('xb') as errors, (output/'stream-events.jsonl').open('x') as events:
        before, initial = time.monotonic_ns(), host(pid)
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, bufsize=0)
        temporary = output/'stream-live.tmp'
        temporary.write_text(json.dumps({'pid':process.pid, 'owner_pid':pid, 'start_ns':before, 'stall_s':stall, 'coverage_gap_s':cadence*factor})+'\n')
        temporary.replace(output/'stream-live.json')
        buffer, header, pending, stamp = b'', None, [], None
        end, final, last_bytes = before, initial, time.monotonic()
        completed, reason, closed_at = False, None, None
        gap_open = False
        def event(kind):
            row = {'event':kind, 'monotonic_ns':time.monotonic_ns(), 'last_byte_age_s':time.monotonic()-last_bytes, 'pid':process.pid, 'returncode':process.poll(), 'owner_closed':closed_at is not None}
            events.write(json.dumps(row)+'\n')
            events.flush()
            print(f'Native pmon liveness {json.dumps(row)}', file=sys.stderr, flush=True)
        try:
            while True:
                readers = [process.stdout] if closed_at is not None else [sys.stdin, process.stdout]
                if stop_fd is not None:
                    readers.append(stop_fd)
                ready = select.select(readers, [], [], cadence)[0]
                if stop_fd is not None and stop_fd in ready:
                    reason = 'sampler_stopped'
                    event('sampler_stop_requested')
                    return
                if sys.stdin in ready:
                    reason, closed_at = 'owner_closed_stdin', time.monotonic_ns()
                if process.stdout not in ready:
                    age = time.monotonic()-last_bytes
                    if age > cadence*factor and not gap_open:
                        event('coverage_gap')
                        gap_open = True
                    if age > stall:
                        event('stall_failure')
                        raise RuntimeError('Native continuous pmon stopped emitting samples')
                    continue
                data = os.read(process.stdout.fileno(), io.DEFAULT_BUFFER_SIZE)
                if not data:
                    raise RuntimeError(f'Native continuous pmon exited early: {process.poll()}')
                raw.write(data)
                raw.flush()
                if gap_open:
                    event('output_resumed')
                    gap_open = False
                last_bytes = time.monotonic()
                buffer += data
                while b'\n' in buffer:
                    line, buffer = buffer.split(b'\n', 1)
                    text = line.decode()
                    if text.startswith('#'):
                        if 'pid' in text.split():
                            header = text
                        continue
                    if not text.strip():
                        continue
                    current = text.split()[0]
                    if header is None or header.lstrip('#').split()[0] != 'Time':
                        raise ValueError('Native continuous pmon omitted timestamped columns')
                    if stamp is not None and current != stamp:
                        result = SimpleNamespace(stdout=header+'\n'+'\n'.join(pending)+'\n', stderr='', returncode=0)
                        yield parse(uuid, pid, before, initial, result, end, final, command)
                        if closed_at is not None and end >= closed_at:
                            pending = [text]
                            completed = True
                            return
                        before, initial, pending = end, final, []
                    stamp = current
                    pending.append(text)
                    final, end = host(pid), time.monotonic_ns()
        finally:
            print(f'Native pmon collector cleanup pid={process.pid} returncode={process.poll()} raw_bytes={raw.tell()} last_byte_age_s={time.monotonic()-last_bytes} owner_closed={reason == "owner_closed_stdin"}', file=sys.stderr, flush=True)
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            remainder, _ = process.communicate()
            raw.write(remainder)
            raw.flush()
            errors.flush()
            def digest(path):
                with path.open('rb') as stream:
                    return hashlib.file_digest(stream, 'sha256').hexdigest()
            receipt = {'command': command, 'pid': process.pid, 'returncode': process.returncode,
                'completed': completed, 'stop_reason': reason, 'unconfirmed_tail_lines': len(pending),
                'stall_s':stall, 'coverage_gap_s':cadence*factor, 'events_sha256':digest(output/'stream-events.jsonl'),
                'stdout_sha256': digest(output/'pmon.stdout'), 'stderr_sha256': digest(output/'pmon.stderr'),
                'implementation_sha256': digest(Path(__file__)),
                'qualification': 'Each confirmed cycle is bounded by consecutive process-monitor readouts; the unconfirmed shutdown tail remains in raw output and never substitutes for a missing active counter.'}
            temporary = output/'stream.tmp'
            temporary.write_text(json.dumps(receipt)+'\n')
            temporary.replace(output/'stream.json')
            if completed and (process.returncode not in (0, -signal.SIGINT) or (output/'pmon.stderr').stat().st_size):
                raise RuntimeError('Native continuous pmon cleanup reported an error')
