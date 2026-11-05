"""Bind native angular-rate and position-iteration comparisons into a complete matrix."""
import argparse
import csv
import io
from pathlib import Path

from flight_acceptance import refusal, write as write_bytes
from full_flight_launch import digest, load, write
from native_spin_report import compare


def matrix(attempts, output):
    """Verify every matrix row and column with a single changing diagnostic axis."""
    roots = [Path(p).resolve() for p in attempts]
    if not roots or len(roots)!=len(set(roots)):
        raise ValueError('Spin matrix requires distinct attempts')
    cells = {}
    for root in roots:
        case = load(root/'run/native/spin-audit.json')['case']
        count = load(root/'run/native/collision/angular-api.json')['position_iteration_override']
        if case not in ('plateau','motion') or type(count) is not int or count<1:
            raise ValueError('Spin matrix requires retained rate cases and positive explicit clamps')
        if (case,count) in cells:
            raise ValueError('Spin matrix contains a duplicate rate and iteration cell')
        cells[case,count] = root
    counts = sorted({count for _,count in cells})
    cases = ('plateau','motion')
    if len(counts)<2 or set(cells)!={(case,count) for case in cases for count in counts}:
        raise ValueError('Spin matrix requires both retained rates at every iteration clamp')
    output = Path(output).resolve()
    staging = output.with_name(output.name+'.partial')
    reason = refusal(output) or refusal(staging)
    if reason or output.exists() or staging.exists() or any(q.is_relative_to(p) or p.is_relative_to(q) for p in roots for q in (output,staging)):
        raise ValueError(reason or 'Spin matrix output must be new and separate from its attempts')
    staging.mkdir(parents=True)
    print(f'Native spin matrix start cases={len(cases)} clamps={len(counts)} output={output}',flush=True)
    comparisons = {}
    for case in cases:
        path = staging/f'iterations-{case}.json'
        compare([cells[case,count] for count in counts],path,vary_position_iterations=True)
        comparisons[path.name] = digest(path)
    for count in counts:
        path = staging/f'rates-{count}.json'
        compare([cells[case,count] for case in cases],path)
        comparisons[path.name] = digest(path)
    rows = []
    for case in cases:
        for count in counts:
            root = cells[case,count]
            spin = load(root/'verification.json')['spin']
            rows.append({'case':case,'position_iterations':count,'attempt':str(root),
                         'job_id':(root/'job_id.txt').read_text().strip(),
                         'verification_sha256':digest(root/'verification.json'),
                         'physics_dt_s':spin['physics_dt_s'],
                         'initial_speed_radps':spin['initial_speed_radps'],
                         'orientation_path_rad':spin['orientation_path_rad'],
                         'trapezoid_rate_path_rad':spin['trapezoid_rate_path_rad'],
                         'orientation_to_rate_path_ratio':spin['orientation_to_rate_path_ratio'],
                         'unchanged_orientation_intervals':spin['unchanged_orientation_intervals'],
                         'intervals':spin['samples']-1})
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_bytes(staging/'matrix.csv',stream.getvalue().encode())
    result = {'schema':'g2_native_spin_matrix_v1','runs':rows,'comparisons':comparisons,
              'matrix_csv_sha256':digest(staging/'matrix.csv'),'source_sha256':digest(__file__),
              'comparison_source_sha256':digest(Path(__file__).with_name('native_spin_report.py')),
              'matched_rows_and_columns':True,'convergence_validated':False,'root_cause_confirmed':False,
              'qualification':'Matched native rate and iteration diagnostics; no production-setting recommendation or dynamics and safety acceptance.'}
    write(staging/'matrix.json',result)
    staging.rename(output)
    print(f'Native spin matrix complete cells={len(rows)} comparisons={len(comparisons)} report={output/"matrix.json"}',flush=True)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    matrix(args.attempt,args.output)
