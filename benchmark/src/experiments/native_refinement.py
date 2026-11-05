"""Compare native integration refinements without inventing a convergence tolerance."""
import csv
import hashlib
import json
from pathlib import Path

from native_abort_observer import write


def compare(current, baseline, device):
    import torch

    current, baseline = Path(current), Path(baseline)
    def read(root):
        result = json.loads((root/'result.json').read_text())
        path = root/'trajectory.csv'
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if result['failure'] is not None or checksum != result['trajectory_sha256']:
            raise ValueError('Refinement input failed or changed')
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        config = json.loads((root/'configuration.json').read_text())
        return result, rows, config
    a, left, ca = read(baseline)
    b, right, cb = read(current)
    if {k:v for k,v in ca.items() if k!='steps'} != {k:v for k,v in cb.items() if k!='steps'}:
        raise ValueError('Refinement changed the mission or control horizon')
    initial_a = json.loads((baseline/'initial-state.json').read_text())
    initial_b = json.loads((current/'initial-state.json').read_text())
    if initial_a != initial_b:
        raise ValueError('Refinement changed initial state')
    count = min(len(left), len(right))
    if not count or any(x['step']!=y['step'] for x,y in zip(left,right)):
        raise ValueError('Refinement inputs lack matching control epochs')
    metrics = {}
    for prefix,unit in (('position','m'),('linear_velocity','mps'),('angular_velocity','radps')):
        keys = [f'{prefix}_{axis}_{unit}' for axis in 'xyz']
        x = torch.tensor([[float(row[k]) for k in keys] for row in left[:count]],device=device,dtype=torch.float64)
        y = torch.tensor([[float(row[k]) for k in keys] for row in right[:count]],device=device,dtype=torch.float64)
        delta = torch.linalg.vector_norm(x-y,dim=1)
        if not torch.isfinite(delta).all():
            raise ValueError('Nonfinite refinement difference')
        metrics[prefix] = {'unit':unit,'max':float(delta.max()),'rms':float(delta.square().mean().sqrt()),'last_common_epoch':float(delta[-1])}
    report = {'schema':'g2_native_refinement_v1','baseline':str(baseline),
              'baseline_trajectory_sha256':a['trajectory_sha256'],'trajectory_sha256':b['trajectory_sha256'],
              'common_control_steps':count,'baseline_steps':len(left),'current_steps':len(right),
              'baseline_completion':a['completion'],'current_completion':b['completion'],
              'metrics':metrics,'convergence_validated':False,
              'qualification':'Two-resolution closed-loop sensitivity; completion boundaries can differ. No convergence order, physical tolerance or continuous-safety acceptance is inferred.'}
    write(current/'refinement-comparison.json',report)
    print(f'Native refinement comparison steps={count} metrics={metrics} convergence_validated={False}',flush=True)
    return report


def compare_three(current, coarse, middle, device):
    import math
    import torch

    roots = [Path(coarse),Path(middle),Path(current)]
    records, identities, configs, initials, intervals = [], [], [], [], []
    for root in roots:
        result = json.loads((root/'result.json').read_text())
        trajectory = root/'trajectory.csv'
        if result['failure'] is not None or hashlib.sha256(trajectory.read_bytes()).hexdigest()!=result['trajectory_sha256']:
            raise ValueError('Three-step input failed or changed')
        with trajectory.open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows)!=result['steps'] or any(int(row['step'])!=index+1 for index,row in enumerate(rows)):
            raise ValueError('Three-step trajectory is incomplete or unordered')
        config = json.loads((root/'configuration.json').read_text())
        configs.append({k:v for k,v in config.items() if k!='steps'})
        initials.append(json.loads((root/'initial-state.json').read_text()))
        trace = json.loads((root/'collision/trace.json').read_text())
        dt = trace['physics_dt_s']
        if not math.isfinite(dt) or dt<=0 or dt*trace['decimation']!=config['mission']['dt_s']:
            raise ValueError('Three-step comparison changed the control interval')
        intervals.append(dt)
        records.append(rows)
        identities.append({'root':str(root),'trajectory_sha256':result['trajectory_sha256'],
                           'configuration_sha256':hashlib.sha256((root/'configuration.json').read_bytes()).hexdigest(),
                           'trace_sha256':hashlib.sha256((root/'collision/trace.json').read_bytes()).hexdigest(),
                           'steps':len(rows),'request':result['request'],'completion':result['completion']})
    if any(c!=configs[0] for c in configs) or any(i!=initials[0] for i in initials):
        raise ValueError('Three-step comparison changed mission, seed or initial state')
    ratio = intervals[0]/intervals[1]
    if ratio<=1 or ratio!=intervals[1]/intervals[2]:
        raise ValueError('Three-step comparison requires equal decreasing refinement ratios')
    count = min(map(len,records))
    if not count:
        raise ValueError('Three-step comparison has no common epochs')
    metrics, columns = {}, {}
    for prefix,unit in (('position','m'),('linear_velocity','mps'),('angular_velocity','radps')):
        keys = [f'{prefix}_{axis}_{unit}' for axis in 'xyz']
        values = torch.tensor([[[float(row[k]) for k in keys] for row in rows[:count]] for rows in records],device=device,dtype=torch.float64)
        differences = torch.linalg.vector_norm(values[:-1]-values[1:],dim=-1)
        if not torch.isfinite(differences).all():
            raise ValueError('Nonfinite three-step differences')
        rms = differences.square().mean(dim=1).sqrt().tolist()
        maximum = differences.max(dim=1).values.tolist()
        metrics[prefix] = {'unit':unit,'coarse_middle_rms':rms[0],'middle_fine_rms':rms[1],
                          'coarse_middle_max':maximum[0],'middle_fine_max':maximum[1],
                          'rms_decreases':rms[1]<rms[0],
                          'empirical_rms_order':math.log(rms[0]/rms[1])/math.log(ratio) if min(rms)>0 else None}
        for name,data in zip(('coarse_middle','middle_fine'),differences.tolist()):
            columns[f'{prefix}_{name}_{unit}']=data
    path = Path(current)/'three-step-differences.csv'
    temporary = path.with_suffix('.csv.partial')
    with temporary.open('x',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['control_step',*columns])
        writer.writerows([index+1,*[data[index] for data in columns.values()]] for index in range(count))
    temporary.replace(path)
    report={'schema':'g2_native_three_step_v1','inputs':identities,'physics_dt_s':intervals,
            'control_dt_s':configs[0]['mission']['dt_s'],'common_control_steps':count,'metrics':metrics,
            'all_completed':all(row['completion'] is not None for row in identities),
            'all_rms_decrease':all(row['rms_decreases'] for row in metrics.values()),
            'differences_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'convergence_validated':False,
            'qualification':'Matched closed-loop three-resolution sensitivity. Empirical orders are descriptive, not an asymptotic-order proof or a physical acceptance tolerance.'}
    write(Path(current)/'three-step-comparison.json',report)
    print(f'Three-step comparison intervals={intervals} common_steps={count} metrics={metrics}',flush=True)
    return report
