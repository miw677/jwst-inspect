"""Measure retained radiation phases without fitting an observability detector."""
import csv
import os
from pathlib import Path

from full_flight_launch import digest,load,write


def audit(attempts,output):
    import torch
    from tqdm.auto import tqdm

    output=Path(output)
    if output.exists() or not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count()!=1:
        raise ValueError('Factorial signal audit needs a fresh output and scheduled CUDA device')
    rows,sources=[],{}
    expected_plan=None
    expected_cases=None
    for case,root_value in tqdm(sorted(attempts.items()),desc='Retained factorial conditions'):
        root=Path(root_value)
        control=load(root/'enrollment/enrollment.json')['controls']
        planref=control['plan']
        if digest(planref['path'])!=planref['sha256'] or control['case']!=case:
            raise ValueError('Factorial enrollment identity differs')
        plan=load(planref['path'])
        if expected_plan is None:
            expected_plan=planref['sha256'];expected_cases=set(plan['cases'])
        if expected_plan!=planref['sha256']:
            raise ValueError('Conditions have different causal plans')
        report=load(root/'run/controls-audit/summary.json')
        sample_path=root/'run/controls-audit/samples.csv'
        if not report['exact_count_agreement'] or digest(sample_path)!=report['samples_sha256'] or digest(root/'run/native/result.json')!=report['native_sha256']:
            raise ValueError('Retained radiation audit is inconsistent')
        with sample_path.open() as stream:
            samples=list(csv.DictReader(stream))
        for role in report['roles']:
            selected=[r for r in samples if r['role']==role]
            if len(selected)!=report['roles'][role]['samples']:
                raise ValueError('Radiation sample census differs')
            value=torch.tensor([float(r['measured_cps']) for r in selected],device='cuda',dtype=torch.float64)
            ends=torch.tensor([int(r['integration_end_ns']) for r in selected],device='cuda',dtype=torch.int64)
            if not torch.isfinite(value).all():
                raise ValueError('Radiation observation is nonfinite')
            period=plan['sample_period_ns']
            masks={'before':ends<=plan['onset_ns'],'during':(ends>plan['onset_ns'])&(ends-period<plan['onset_ns']+plan['duration_ns']),'after':ends-period>=plan['onset_ns']+plan['duration_ns']}
            if not torch.all(sum(mask.to(torch.int64) for mask in masks.values())==1):
                raise ValueError('Phase masks overlap or omit observations')
            for phase,mask in masks.items():
                values=value[mask]
                count=values.numel()
                metrics=torch.stack((values.mean(),values.var(correction=0),values.min(),values.max())).cpu().tolist() if count else [None]*4
                rows.append({'case':case,'role':role,'radiation_enabled':control['factors']['radiation'],'damage_enabled':control['factors']['damage'],'phase':phase,'samples':count,'mean_cps':metrics[0],'population_variance_cps2':metrics[1],'minimum_cps':metrics[2],'maximum_cps':metrics[3]})
        sources[case]={'attempt':str(root),'control_report_sha256':digest(root/'run/controls-audit/summary.json'),'samples_sha256':digest(sample_path),'native_sha256':report['native_sha256'],'plan_sha256':planref['sha256']}
        print(f'Factorial signal case={case} observations={len(samples)} onset_crossed={report["all_onsets_crossed"]}',flush=True)
    if set(attempts)!=expected_cases:
        raise ValueError('Signal audit omitted an enrolled factorial condition')
    output.mkdir(parents=True)
    temporary=output/'phases.csv.tmp'
    with temporary.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temporary.replace(output/'phases.csv')
    result={'schema':'g2_factorial_signal_audit_v1','sources':sources,'phase_rows':rows,'complete_event_coverage':all(r['samples']>0 for r in rows),'detector_calibrated':False,'observable_ns':None,'observability_measured':False,'scientific_acceptance':False,'source_sha256':digest(__file__),'csv_sha256':digest(output/'phases.csv'),'qualification':'Descriptive evaluator-only phase statistics using intervention labels; no fitted detector, held-out false-alert estimate, independent lighting replication or rendered-damage visibility claim'}
    write(output/'summary.json',result)
    print(f'Factorial signal coverage_complete={result["complete_event_coverage"]} csv={output/"phases.csv"}',flush=True)
    return result
