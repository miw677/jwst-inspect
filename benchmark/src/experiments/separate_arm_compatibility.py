"""Verify the exact separate-arm transformation and unchanged runtime dependencies."""
import ast
import os
from pathlib import Path

from full_flight_launch import digest, load, write


def imports(path, *, selected_functions=None):
    """Collect local imports, excluding only the separately checked offline adapter."""
    tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if selected_functions is None or not isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) or n.name in selected_functions]
    result=set()
    for node in nodes:
        for value in ast.walk(node):
            if isinstance(value,ast.Import):
                result.update(a.name.split('.')[0] for a in value.names)
            elif isinstance(value,ast.ImportFrom) and value.module:
                result.add(value.module.split('.')[0])
    return result


def run(original, candidate, output):
    """Bind exact source compatibility without claiming renderer repeatability."""
    original,candidate,output=map(Path,(original,candidate,output))
    repo=Path(__file__).resolve().parents[3]
    import sys
    sys.path.insert(0,str(repo/'benchmark/src/temporal'))
    from native_separate_arm import adapt
    old_env=load(original/'submission.json')['environment']
    new_env=load(candidate/'submission.json')['environment']
    old_harness,new_harness=map(Path,(old_env['G2_OPERATING_HARNESS'],new_env['G2_OPERATING_HARNESS']))
    old,new=load(old_harness/'harness.json'),load(new_harness/'harness.json')
    if 'warmup_sha256' in new or 'factorial_stage_timing_sha256' in new:
        from measured_arm_compatibility import run as measured
        return measured(original, candidate, output)
    inputs=load(original/'run/native-inputs.json')
    size=load(candidate/'configuration/sizing.json')
    if digest(old_harness/'harness.json')!=inputs['harness_sha256'] or digest(new_harness/'harness.json')!=size['native_harness']['sha256']:
        raise ValueError('Harness identity differs from execution or preparation')
    if old['source_commit']!=new['source_commit'] or old['source_files']!=new['source_files'] or set(old['files'])!=set(new['files']):
        raise ValueError('Separate harness changes its pinned upstream source')
    changed=[]
    for name in old['files']:
        if digest(old_harness/name)!=old['files'][name] or digest(new_harness/name)!=new['files'][name]:
            raise ValueError('Harness bytes changed after binding')
        if old['files'][name]!=new['files'][name]:
            changed.append(name)
    entry='src/perception/run_group3_pilot.py'
    if changed!=[entry] or adapt((old_harness/entry).read_text())!=(new_harness/entry).read_text():
        raise ValueError('Separate harness differs beyond the explicit arm selection and receipt transformation')
    before=inputs['source']
    after={Path(k).name:v for k,v in size['source_tree'].items()}
    if set(after)-set(before)!={'native_separate_arm.py'} or set(before)-set(after):
        raise ValueError('Unexpected native module additions or removals')
    dirs=[new_harness/'src/perception',repo/'benchmark/src/temporal',repo/'benchmark/src/generation']
    pending=['run_group3_pilot','group3_container'];seen={}
    while pending:
        module=pending.pop()
        if module in seen:
            continue
        paths=[d/(module+'.py') for d in dirs if (d/(module+'.py')).exists()]
        if not paths:
            continue
        path=paths[0];seen[module]=path
        pending.extend(imports(path,selected_functions={'select','record'} if module=='native_separate_arm' else None))
    runtime_changes=[]
    changed_modules=[name for name in before if before[name]!=after[name]]
    for name in changed_modules:
        if name.removesuffix('.py') in seen:
            runtime_changes.append(name)
    helper_compatibility=[]
    exporter='prepare_live_delivery.py'
    if exporter in runtime_changes:
        old_path=Path(old_env['G2_OPERATING_REPO'])/'benchmark/src/temporal'/exporter
        new_path=repo/'benchmark/src/temporal'/exporter
        if digest(old_path)!=before[exporter]:
            raise ValueError('Original exporter source no longer matches native identity')
        trees=[ast.parse(p.read_text()) for p in (old_path,new_path)]
        for tree in trees:
            functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepare']
            if len(functions)!=1 or functions[0].decorator_list or any(not isinstance(n,ast.Constant) for n in functions[0].args.defaults+functions[0].args.kw_defaults if n is not None):
                raise ValueError('Exporter definition has unexpected import-time effects')
        without_prepare=lambda tree:ast.dump(ast.Module(body=[n for n in tree.body if not (isinstance(n,ast.FunctionDef) and n.name=='prepare')],type_ignores=[]))
        if without_prepare(trees[0])!=without_prepare(trees[1]):
            raise ValueError('Exporter changes imported helpers or module initialization')
        for module,path in seen.items():
            if module=='prepare_live_delivery':
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node,ast.Import) and any(a.name=='prepare_live_delivery' for a in node.names):
                    raise ValueError('Native dependency imports the whole exporter')
                if isinstance(node,ast.ImportFrom) and node.module=='prepare_live_delivery' and {a.name for a in node.names}!={'replace'}:
                    raise ValueError('Native dependency imports a changed exporter function')
        runtime_changes.remove(exporter)
        helper_compatibility.append({'module':exporter,'imported_symbol':'replace','unchanged_outside_function':'prepare','original_sha256':digest(old_path),'candidate_sha256':digest(new_path)})
    sampler_compatibility = None
    if runtime_changes:
        from sampler_source_compatibility import verify
        normal, fault = os.environ.get('G2_SEPARATE_SAMPLER_NORMAL'), os.environ.get('G2_SEPARATE_SAMPLER_FAULT')
        if not normal or not fault:
            raise ValueError(f'Separate arm changes runtime dependencies without sampler proof: {runtime_changes}')
        sampler_compatibility = verify(original, candidate, normal, fault, runtime_changes)
    if any(digest(repo/'benchmark/src/temporal'/name)!=checksum for name,checksum in after.items()):
        raise ValueError('Candidate native module changed')
    enrollment=load(candidate/'enrollment/enrollment.json')
    original_enrollment=load(original/'enrollment/enrollment.json')
    if any(enrollment[k]!=original_enrollment[k] for k in ('family_id','identity','controls')) or old_env['G2_OPERATING_CONTAINER']!=new_env['G2_OPERATING_CONTAINER']:
        raise ValueError('Separate arm scientific family or container differs')
    refs=[original/'run/native-inputs.json',original/'submission.json',candidate/'submission.json',candidate/'configuration/sizing.json',old_harness/'harness.json',new_harness/'harness.json',candidate/'enrollment/enrollment.json',original/'enrollment/enrollment.json']+list(seen.values())
    result={'schema':'g2_separate_arm_compatibility_v1','compatible_source':True,'entry_transformation':changed,'changed_offline_modules':changed_modules,
            'compatible_helper_modules':helper_compatibility,'runtime_modules':sorted(seen),'old_harness_sha256':digest(old_harness/'harness.json'),'new_harness_sha256':digest(new_harness/'harness.json'),
            'sampler_compatibility':sampler_compatibility,
            'old_native_sources':before,'new_native_sources':after,'dependencies':{str(p):digest(p) for p in refs},'implementation_sha256':digest(__file__),
            'renderer_repeatability_proven':False,'pair_ready':False,'qualification':'Exact arm-selection transformation with unchanged scientific callback work. Any monitoring lifecycle change carries separate native success and refusal evidence. Complete-arm validation remains required.'}
    output.mkdir(parents=True,exist_ok=False)
    write(output/'receipt.json',result)
    print(f'Separate arm source compatible={True} changed_offline_modules={changed_modules} output={output}',flush=True)
    return result
