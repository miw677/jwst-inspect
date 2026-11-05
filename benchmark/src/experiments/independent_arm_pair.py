"""Bind independently validated arms without concealing rejected evidence."""
import csv
from pathlib import Path

from independent_arm_validation import digest, install, load_json
import independent_arm_validation


def run(receipts, output):
    """Require all enrolled roles and unchanged source identities before pairing."""
    output = Path(output).resolve()
    arms, refs = [], {}
    for path in map(lambda p:Path(p).resolve(),receipts):
        arm=load_json(path)
        if arm['schema']!='g2_independent_arm_validation_v1' or arm['implementation_sha256']!=digest(independent_arm_validation.__file__):
            raise ValueError('Unknown or changed independent-arm validator')
        if output==Path(arm['native']) or Path(arm['native']) in output.parents:
            raise ValueError('Pairing cannot modify retained native evidence')
        for dependency,checksum in arm['dependencies'].items():
            if digest(dependency)!=checksum:
                raise ValueError(f'Arm validation dependency changed: {dependency}')
        with Path(arm['inventory']).open() as stream:
            inventory=list(csv.DictReader(stream))
        native=Path(arm['native'])
        if {r['path'] for r in inventory}!={str(p.relative_to(native)) for p in native.rglob('*') if p.is_file()}:
            raise ValueError('Arm native census changed after validation')
        from tqdm import tqdm
        for row in tqdm(inventory,desc='Pair input hashes'):
            target=(native/row['path']).resolve()
            target.relative_to(native)
            if digest(target)!=row['sha256'] or target.stat().st_size!=int(row['bytes']):
                raise ValueError('Arm native evidence changed after validation')
        refs[str(path)] = digest(path)
        arms.append(arm)
    if not arms:
        raise ValueError('Pairing requires explicit arm receipts')
    roles=[arm['role'] for arm in arms]
    required=set(arms[0]['identity']['protocol']['arms'])
    checks={'exact_roles':len(roles)==len(set(roles)) and set(roles)==required,
            'same_workload':all(arm['identity']==arms[0]['identity'] for arm in arms),
            'complete_horizons':all(arm['checks']['full_horizon'] for arm in arms),
            'all_arm_checks':all(set(arm['checks'])==independent_arm_validation.REQUIRED_CHECKS and all(v is True for v in arm['checks'].values()) and arm['capture_reuse_accepted'] is True and arm['validation_stage']=='complete' for arm in arms)}
    result={'schema':'g2_independent_arm_pair_v1','checks':checks,'pair_ready':all(checks.values()),
            'arms':[{'role':arm['role'],'job':arm['job'],'native':arm['native'],'checks':arm['checks'],'failures':arm['failures'],'mission_success':arm['mission_success']} for arm in arms],
            'receipts':refs,'implementation_sha256':digest(__file__),'full_mission_accepted':False,'continuous_safety_proven':False,
            'qualification':'Pair readiness requires validated complete captures with unchanged scientific identity; mission success and continuous safety remain separate.'}
    output.mkdir(parents=True,exist_ok=False)
    install(output/'receipt.json',result)
    print(f'Independent pair ready={result["pair_ready"]} checks={checks} output={output}',flush=True)
    return result
