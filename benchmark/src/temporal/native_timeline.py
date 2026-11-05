"""Bind a bounded Nsight Systems capture to the unchanged native acquisition path."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess

from handoff import digest, install, load_json


def configuration(steps, arms):
    root = Path(os.environ.get('G2_NSYS_ROOT', '/usr/local/cuda-13.0/nsight-systems-2025.3.2')).resolve()
    binary = root/'target-linux-x64/nsys'
    step = int(os.environ.get('G2_TIMELINE_STEP', str(steps//2)))
    cycles = int(os.environ.get('G2_TIMELINE_CYCLES', '0'))
    if not 0 <= step < steps or cycles < 0 or (cycles and step+cycles >= steps):
        raise ValueError('Timeline requires its selected steps and a following closing boundary')
    return {'root': str(root), 'binary': str(binary), 'binary_sha256': digest(binary),
            'version': subprocess.check_output([str(binary), '--version'], text=True).strip(),
            'step': step, 'cycle_count': cycles, 'ranges': arms, 'trace': os.environ.get('G2_NSYS_TRACE', 'cuda,nvtx,osrt,vulkan'),
            'vulkan_gpu_workload': os.environ.get('G2_NSYS_VULKAN_WORKLOAD', 'batch'),
            'sample': 'none', 'cpuctxsw': 'none',
            'qualification': 'CPU instruction/context-switch sampling unavailable under the measured workstation policy; retain API timelines and host stage counters'}


def command(original, config, output):
    """Use selected capture ranges while leaving every native step and output intact."""
    if digest(config['binary']) != config['binary_sha256'] or os.environ.get('G2_TIMELINE_STEP') != str(config['step']):
        raise ValueError('Native profiler binary or selected step changed')
    if int(os.environ.get('G2_TIMELINE_CYCLES', '0')) != config.get('cycle_count', 0):
        raise ValueError('Native profiler cycle window changed')
    output = Path(output)/'timeline'
    output.mkdir(exist_ok=True)
    result = [config['binary'], 'profile', '--trace='+config['trace'], '--sample='+config['sample'],
              '--cpuctxsw='+config['cpuctxsw'], '--capture-range=nvtx', '--nvtx-capture=g2_capture_profile',
              '--capture-range-end=repeat:'+str(config['ranges']), '--kill=none', '--force-overwrite=false',
              '--vulkan-gpu-workload='+config['vulkan_gpu_workload'],
              '--export=sqlite', '--output='+str(output/'capture'), *original]
    install(output/'launch.json', {'configuration': config, 'command': result,
            'nvtx_registered_only': '0', 'implementation_sha256': digest(__file__)})
    return result


def interval_union(rows):
    """Count covered wall time once across overlapping trace intervals."""
    total, boundary = 0, None
    for start, end in sorted(rows):
        total += max(0, end-max(start, boundary if boundary is not None else start))
        boundary = max(end, boundary if boundary is not None else end)
    return total


def summarize(db, marker):
    """Separate same-thread API waits from overlapping GPU queue spans."""
    start, end, thread = marker['start_ns'], marker['end_ns'], marker['thread']
    result = {'wall_ns': end-start, 'apis': {}, 'gpu_queue_span_union_ns': {}}
    for table in ('OSRT_API', 'VULKAN_API', 'CUPTI_ACTIVITY_KIND_RUNTIME'):
        rows = db.execute(f'SELECT s.value, MIN(a.end,?)-MAX(a.start,?) FROM {table} a '
            'JOIN StringIds s ON a.nameId=s.id WHERE a.globalTid=? AND a.start<? AND a.end>?',
            (end, start, thread, end, start))
        groups = {}
        for name, duration in rows:
            group = groups.setdefault(name, {'calls': 0, 'total_ns': 0})
            group['calls'] += 1
            group['total_ns'] += duration
        result['apis'][table] = groups
    for table in ('VULKAN_WORKLOAD', 'CUPTI_ACTIVITY_KIND_KERNEL', 'CUPTI_ACTIVITY_KIND_MEMCPY'):
        rows = db.execute(f'SELECT MAX(start,?),MIN(end,?) FROM {table} WHERE start<? AND end>?',
                          (start, end, end, start)).fetchall()
        result['gpu_queue_span_union_ns'][table] = interval_union(rows)
    chains = db.execute('SELECT a.callchainId,MIN(a.end,?)-MAX(a.start,?) FROM OSRT_API a '
        'JOIN StringIds s ON a.nameId=s.id WHERE s.value=? AND a.globalTid=? AND a.start<? AND a.end>?',
        (end, start, 'poll', thread, end, start)).fetchall()
    callers, stacks = {}, {}
    for chain, duration in chains:
        if chain not in stacks:
            stacks[chain] = [dict(zip(('depth', 'symbol', 'module', 'unresolved'), row)) for row in db.execute(
                'SELECT c.stackDepth,s.value,m.value,c.unresolved FROM OSRT_CALLCHAINS c '
                'JOIN StringIds s ON s.id=c.symbol JOIN StringIds m ON m.id=c.module '
                'WHERE c.id=? ORDER BY c.stackDepth', (chain,))]
        modules = list(dict.fromkeys(row['module'] for row in stacks[chain]))
        key = json.dumps(modules)
        caller = callers.setdefault(key, {'modules': modules, 'calls': 0, 'total_ns': 0, 'example_chain': chain})
        caller['calls'] += 1
        caller['total_ns'] += duration
    result['poll_callers'] = sorted(callers.values(), key=lambda row: row['total_ns'], reverse=True)
    result['poll_stacks'] = stacks
    return result


def audit(native, output, config):
    """Require every selected stage marker and retain the actual exported table census."""
    root = Path(output)/'timeline'
    databases = sorted(root.glob('*.sqlite'))
    reports = sorted(root.glob('*.nsys-rep'))
    if not databases or len(databases) != len(reports):
        raise ValueError('Native profiler omitted its reports or SQLite exports')
    markers, inventory, diagnostics, summaries = {}, {}, {}, {}
    for path in databases:
        with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as db:
            if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('Profiler SQLite integrity failed')
            tables = [row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            inventory[path.name] = {table: db.execute('SELECT COUNT(*) FROM "'+table.replace('"','""')+'"').fetchone()[0] for table in tables}
            diagnostics[path.name] = [dict(zip(('timestamp', 'severity', 'text', 'global_pid'), row)) for row in
                db.execute('SELECT timestamp,severity,text,globalPid FROM DIAGNOSTIC_EVENT')]
            rows = db.execute('SELECT ne.start, ne.end, COALESCE(s.value,ne.text), ne.globalTid FROM NVTX_EVENTS ne LEFT JOIN StringIds s ON ne.textId=s.id')
            for start, end, tag, thread in rows:
                if tag and tag.startswith('g2:'):
                    if tag in markers or end is None or end < start:
                        raise ValueError('Profiler contains duplicate or unfinished selected ranges')
                    markers[tag] = {'start_ns': start, 'end_ns': end, 'thread': thread, 'database': path.name}
                    if tag.split(':')[4] in ('capture', 'renderer_capture', 'viewport_wait', 'png_readback_write_decode', 'observation_preparation',
                            'renderer_settings', 'viewport_configuration', 'render_product_validation', 'capture_request',
                            'capture_future_wait', 'png_persistence_completion', 'png_decode_validation', 'native_file_capture_request', 'native_capture_drain'):
                        summaries[tag] = summarize(db, markers[tag])
    expected, bindings = {}, {}
    for role in load_json(Path(native)/'result.json')['arms']:
        path = Path(native)/role/'stage-timing/spans.jsonl'
        for line in path.read_text().splitlines():
            span = json.loads(line)
            if span['step'] == config['step']:
                tag = f'g2:{role}:{span["step"]}:{span["sequence"]}:{span["stage"]}:{span["detail"]}'
                expected[tag] = span
        bindings[role] = {'path': str(path), 'sha256': digest(path)}
    if set(markers) != set(expected):
        raise ValueError(f'Profiler marker census differs expected={len(expected)} detected={len(markers)} missing={sorted(set(expected)-set(markers))}')
    receipt = {'schema': 'g2_native_timeline_v1', 'passed': True, 'configuration': config,
               'markers': markers, 'inventory': inventory, 'stage_sources': bindings,
               'diagnostics': diagnostics, 'stage_summaries': summaries,
               'gpu_timestamp_loss_reported': any('excess events will not be captured' in row['text'] for rows in diagnostics.values() for row in rows),
               'reports': {path.name: {'sha256': digest(path), 'bytes': path.stat().st_size} for path in [*reports, *databases]},
               'qualification': 'Selected marker census verified, not universal trace completeness. Retain all profiler diagnostics. Same-thread API sums can nest across tables; GPU queue-span unions can overlap host waits and include stalls, and are not SM occupancy. Trace overhead and unsupported driver diagnostics preclude a throughput or isolated GPU utilization claim.'}
    install(root/'receipt.json', receipt)
    print(f'Native timeline verified markers={len(markers)} databases={len(databases)} output={root}', flush=True)
    return receipt
