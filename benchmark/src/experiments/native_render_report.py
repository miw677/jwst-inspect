"""Verify a completed renderer diagnostic and export every wait measurement."""
import argparse
import csv
import math
from pathlib import Path
import subprocess

from full_flight_launch import digest, load, write


def report(attempt):
    attempt = Path(attempt).resolve()
    job = (attempt/'job_id.txt').read_text().strip()
    if not job.isdecimal():
        raise ValueError('Invalid renderer diagnostic job')
    accounting = subprocess.check_output(['sacct','-j',job,'--parsable2','--format=JobID,State,ExitCode,ElapsedRaw'],text=True)
    records = list(csv.DictReader(accounting.splitlines(),delimiter='|'))
    if not any(r['JobID']==job for r in records) or any(r['State']!='COMPLETED' or r['ExitCode']!='0:0' for r in records):
        raise ValueError('Renderer diagnostic did not complete successfully')
    cells = [c for c in load(attempt/'evidence.ipynb')['cells'] if c['cell_type']=='code']
    if not cells or not all(c['execution_count'] is not None and c['outputs'] for c in cells) or any(o['output_type']=='error' for c in cells for o in c['outputs']):
        raise ValueError('Renderer diagnostic notebook is incomplete')
    trace = attempt/'render-trace'
    summary = load(trace/'summary.json')
    rows = []
    for name, checksum in summary['sources'].items():
        path = trace/name
        if digest(path) != checksum:
            raise ValueError('Capture trace changed after notebook verification')
        item = load(path)
        if not item['complete']:
            raise ValueError('Incomplete capture trace')
        for phase in ('wait_for_viewport_frames_steps','_write_viewport_png_steps','total'):
            rows.append({'sequence':item['sequence'],'renderer':item['renderer_mode'],'output_name':item['output_name'],'phase':phase,**item[phase],'source_sha256':checksum})
    native = attempt/'run/native'
    if {str(p.relative_to(native)):digest(p) for p in native.rglob('*') if p.is_file()} != load(attempt/'run/audit/identity.json')['source_files']:
        raise ValueError('Native evidence changed after audit')
    if not load(attempt/'run/audit/summary.json')['retrospective_policy_passed'] or not load(attempt/'run/safety/summary.json')['all_state_checks_passed']:
        raise ValueError('Native temporal or safety audit failed')
    clock_fields = ('elapsed_s','process_cpu_s','thread_cpu_s','generator_resume_wall_s','generator_resume_thread_cpu_s')
    cpu_available = all(all(key in row for key in clock_fields) for row in rows)
    clock_summary = {}
    if cpu_available:
        if any(not math.isfinite(row[key]) or row[key] < 0 for row in rows for key in clock_fields):
            raise ValueError('Renderer clocks are nonfinite or negative')
        for mode in sorted({row['renderer'] for row in rows}):
            clock_summary[mode] = {}
            for phase in ('wait_for_viewport_frames_steps','_write_viewport_png_steps','total'):
                selected = [row for row in rows if row['renderer']==mode and row['phase']==phase]
                clock_summary[mode][phase] = {'captures':len(selected), **{key:sum(row[key] for row in selected) for key in clock_fields}}
    target = trace/'measurements.csv'
    if target.exists() or (attempt/'render-verification.json').exists():
        raise ValueError('Completed renderer report already exists')
    temporary = target.with_suffix('.tmp')
    with temporary.open('x', newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)
    paths = (attempt/'evidence.ipynb',attempt/'evidence.html',trace/'summary.json',target,attempt/'render-identity.json')
    result = {'job_id':job,'accounting':accounting,'code_cells':len(cells),'rows':len(rows),'counts':summary['counts'],'renderer_determinism_established':False,'files':{str(p.relative_to(attempt)):digest(p) for p in paths},'report_source_sha256':digest(__file__), 'cpu_clocks_available':cpu_available, 'clock_summary':clock_summary, 'clock_scope':'Nested phases overlap; total is authoritative. Process CPU sums all threads and may exceed wall time. Thread clocks include caller work across generator yields. CPU clocks do not identify GPU kernel or memory-bandwidth bottlenecks.', 'preflight_bottleneck':None}
    write(attempt/'render-verification.json',result)
    print(f'Renderer report verified job={job} rows={len(rows)} counts={summary["counts"]} receipt={attempt/"render-verification.json"}',flush=True)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',type=Path,required=True)
    report(parser.parse_args().attempt)
