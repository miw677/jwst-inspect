"""Compare complete cache-disabled CPU probes without opening image buffers."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess

from full_flight_launch import load, write, digest, refusal


def analyze(attempts, output):
    output = Path(output).resolve()
    reason = refusal(output)
    if reason or output.exists():
        raise ValueError(reason or 'CPU report output must be fresh')
    points, identity = [], None
    for attempt in map(Path, attempts):
        spec = load(attempt/'submission.json')
        size = load(spec['environment']['G2_OPERATING_SIZING'])
        job = (attempt/'job_id.txt').read_text().strip()
        if not job.isdecimal():
            raise ValueError('Invalid scheduler identity')
        accounting = subprocess.check_output(['sacct','-j',job,'--parsable2','--format=JobID,State%40,ExitCode,ElapsedRaw'], text=True)
        rows = list(csv.DictReader(accounting.splitlines(), delimiter='|'))
        if not {job,job+'.0'} <= {r['JobID'] for r in rows} or any(r['State']!='COMPLETED' or r['ExitCode']!='0:0' for r in rows):
            raise ValueError('CPU ladder requires successful terminal scheduler steps')
        cells = [c for c in load(attempt/'evidence.ipynb')['cells'] if c['cell_type']=='code']
        if not cells or any(c['execution_count'] is None or not c['outputs'] or any(o['output_type']=='error' for o in c['outputs']) for c in cells):
            raise ValueError('CPU ladder notebook is incomplete')
        allocation = load(attempt/'run/cpu-allocation.json')
        if allocation['requested_cpus']!=spec['cpus'] or len(allocation['effective_cpus'])!=spec['cpus'] or allocation['schema_cache_entries']!=0 or spec['environment']['G2_SCHEMA_CACHE_ENTRIES']!='0':
            raise ValueError('Effective CPU allocation or cache setting differs')
        native = load(attempt/'run/native/result.json')
        audit = load(attempt/'run/audit/summary.json')
        safety = load(attempt/'run/safety/summary.json')
        controls = load(attempt/'run/controls-audit/summary.json')
        inventory = load(attempt/'run/audit/identity.json')['source_files']
        actual = {str(p.relative_to(attempt/'run/native')):digest(p) for p in (attempt/'run/native').rglob('*') if p.is_file()}
        if actual!=inventory or not audit['retrospective_policy_passed'] or not safety['all_state_checks_passed'] or not controls['exact_count_agreement']:
            raise ValueError('Native evidence changed or acceptance failed')
        source = load(attempt/'run/native-inputs.json')
        common = {'source':source['source'],'harness':source['harness_sha256'],'profile':source['profile_sha256'],'controls':load(attempt/'enrollment/enrollment.json')['controls'],'steps':native['probe_steps'],'missions':{k:v['mission'] for k,v in native['arms'].items()},'device_uuid':size['device_uuid'],'gres':size['gres'],'resolution':size['resolution'],'spp':size['samples_per_pixel'],'container':spec['environment']['G2_OPERATING_CONTAINER']}
        if identity is not None and identity!=common:
            raise ValueError('CPU points changed native workload identity')
        identity = common
        accepted = sum(r['decisions'] for r in audit['native_execution']['roles'].values())
        if accepted!=native['probe_steps']*len(native['arms']):
            raise ValueError('Native decision census differs')
        samples = [json.loads(line) for line in (attempt/'run/native/gpu_samples.jsonl').read_text().splitlines()]
        warmup = float(os.environ.get('GPU_PREFLIGHT_WARMUP_S','60'))
        steady = [r for r in samples if r['monotonic_ns']-samples[0]['monotonic_ns']>=warmup*1e9]
        peaks = [int(f[1]) for r in samples for line in r['device_processes'].splitlines() if len(f:=line.split(','))==2 and f[0].strip()==str(r['parent_pid']) and f[1].strip().isdigit()]
        if not steady or not peaks:
            raise ValueError('Missing steady telemetry or native process memory')
        elapsed = float(next(r['ElapsedRaw'] for r in rows if r['JobID']==job))
        point = {'value':spec['cpus'],'attempt':str(attempt),'job_id':job,'accepted_decisions':accepted,'elapsed_s':elapsed,'native_elapsed_s':native['elapsed_s'],'throughput':accepted/elapsed,'native_throughput':accepted/native['elapsed_s'],'peak_process_vram_mib':max(peaks),'shared_sm_median':statistics.median(float(r['sample'].split(',')[1]) for r in steady),'native_sha256':digest(attempt/'run/native/result.json'),'notebook_sha256':digest(attempt/'evidence.ipynb'),'allocation_sha256':digest(attempt/'run/cpu-allocation.json'),'telemetry_hashes':{k:digest(v['telemetry_path']) for k,v in native['arms'].items()},'accounting':accounting}
        points.append(point)
        print(f'CPU point cpus={point["value"]} throughput={point["throughput"]} native_throughput={point["native_throughput"]} peak_mib={point["peak_process_vram_mib"]}',flush=True)
    points.sort(key=lambda p:p['value'])
    required = int(os.environ.get('GPU_PREFLIGHT_LADDER_POINTS','3'))
    if len(points)<required or len({p['value'] for p in points})!=len(points):
        raise ValueError('CPU ladder needs distinct complete points')
    tolerance = float(os.environ.get('GPU_PREFLIGHT_LADDER_FLAT_FRAC','0.05'))
    flat = abs(points[-1]['throughput']/points[-2]['throughput']-1)<=tolerance
    telemetry_equal = all(p['telemetry_hashes']==points[0]['telemetry_hashes'] for p in points)
    result = {'schema':'g2_native_cpu_ladder_v1','points':points,'identity':identity,'last_two_flat':flat,'flat_fraction':tolerance,'telemetry_equal':telemetry_equal,'best_measured_cpus':max(points,key=lambda p:p['throughput'])['value'],'operating_point_qualified':False,'renderer_reproducibility_solved':False,'source_sha256':digest(__file__),'qualification':'CPU allocation comparison, not a worker-count ladder or automatic preflight approval. Shared GPU utilization includes co-tenants. Image byte equality is not asserted. Review bottleneck evidence and per-condition identity before any long run.'}
    output.mkdir(parents=True)
    write(output/'summary.json',result)
    write(output/'ladder.json',{'knob':'cpus_per_native_owner','points':[{'value':p['value'],'throughput':p['throughput'],'source':p['attempt']} for p in points]})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    analyze(args.attempt,args.output)
