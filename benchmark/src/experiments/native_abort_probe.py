"""Prepare isolated native body readback and public abort-command diagnostics."""
import argparse
from pathlib import Path
import shutil
import subprocess

from full_flight_launch import load, write, digest
from native_profile_probe import prepare as prepare_profile
from native_cpu_probe import ALLOCATION


def prepare(report):
    root = prepare_profile(report)
    spec = load(root/'submission.json')
    repo = Path(spec['environment']['G2_OPERATING_REPO'])
    prior = Path(load(report)['evidence']['enrollment/enrollment.json']['path']).parent.parent
    original = Path(load(prior/'submission.json')['environment']['G2_OPERATING_HARNESS'])
    copied = Path(spec['environment']['G2_OPERATING_HARNESS'])
    entry = copied/'src/perception/run_group3_pilot.py'
    source = (original/'src/perception/run_group3_pilot.py').read_text()
    edits = {
        '        stack.callback(environment.close)':"        stack.callback(environment.close)\n        from native_abort_observer import parameters\n        parameters(environment, args.output/'parameter-audit')",
        '        timing = {}':"        timing = {}\n        from native_abort_observer import AbortObserver\n        abort_observer = AbortObserver(environment, root/'abort-diagnostic')",
        '        def before(episode, seed, step):':"        def before(episode, seed, step):\n            abort_observer.before(step)",
    }
    for marker, replacement in edits.items():
        if source.count(marker)!=1:
            raise ValueError('Native diagnostic insertion boundary changed')
        source=source.replace(marker,replacement)
    compile(source,str(entry),'exec');entry.write_text(source)
    module=copied/'src/perception/native_abort_observer.py'
    shutil.copy2(Path(__file__).with_name('native_abort_observer.py'),module)
    receipt=load(copied/'harness.json');receipt.pop('profiling',None)
    receipt['files'].update({str(p.relative_to(copied)):digest(p) for p in (entry,module)})
    receipt['abort_diagnostic']={'source_harness_sha256':digest(original/'harness.json'),'adapter_sha256':digest(__file__),'purpose':'Read live body properties; request abort through the public eligibility contract without forcing state; not factorial or abort-completion acceptance'}
    write(copied/'harness.json',receipt)
    sizepath=Path(spec['environment']['G2_OPERATING_SIZING']);size=load(sizepath)
    size['native_harness']['sha256']=digest(copied/'harness.json')
    size['purpose']='Bounded native parameter and abort-request diagnostic; no abort-completion acceptance'
    write(sizepath,size)
    spec['environment'].pop('G2_NATIVE_PROFILE_OUTPUT')
    spec['environment']['G2_SCHEMA_CACHE_ENTRIES']='0'
    spec['profiled']=False;spec['abort_diagnostic']=True
    write(root/'submission.json',spec)
    notebook=(repo/'benchmark/notebooks/g2_operating_profile_evidence.py').read_text()
    notebook=notebook.replace('# %% [markdown]\n# ## 1.2 Native Execution',ALLOCATION+'\n# %% [markdown]\n# ## 1.2 Native Execution')
    notebook+=(Path(__file__).parents[2]/'notebooks/g2_native_abort_probe.py').read_text()
    (root/'evidence.py').write_text(notebook)
    subprocess.run(['jwst-nb','check',str(root/'evidence.py')],check=True)
    subprocess.run(['jwst-nb','build',str(root/'evidence.py')],check=True)
    identity=load(root/'profile-identity.json');identity['files']={name:digest(name) for name in identity['files']}
    identity['files'].update({str(p):digest(p) for p in (entry,module,Path(__file__).resolve(),root/'evidence.py')})
    write(root/'abort-identity.json',identity)
    print(f'Abort diagnostic prepared attempt={root} native_state_forced={False}',flush=True)
    return root


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    prepare(parser.parse_args().report)
