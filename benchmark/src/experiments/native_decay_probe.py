"""Prepare a separate native zero-input decay experiment without flight capture."""
import argparse
from pathlib import Path
import shutil
import subprocess

from native_abort_probe import prepare as prepare_abort
from full_flight_launch import load,write,digest


def prepare(report):
    root=prepare_abort(report)
    spec=load(root/'submission.json')
    harness=Path(spec['environment']['G2_OPERATING_HARNESS'])
    entry=harness/'src/perception/run_group3_pilot.py'
    source=entry.read_text()
    marker="        parameters(environment, args.output/'parameter-audit')"
    if source.count(marker)!=1:
        raise ValueError('Native parameter boundary changed')
    source=source.replace(marker,"        from native_free_decay import run as run_decay\n        return run_decay(environment, args.output)")
    compile(source,str(entry),'exec');entry.write_text(source)
    module=harness/'src/perception/native_free_decay.py'
    shutil.copy2(Path(__file__).with_name('native_free_decay.py'),module)
    receipt=load(harness/'harness.json')
    receipt['files'].update({str(p.relative_to(harness)):digest(p) for p in (entry,module)})
    receipt['diagnostic_purpose']='Separate zero-input native decay; not paired flight or abort acceptance'
    write(harness/'harness.json',receipt)
    sizepath=Path(spec['environment']['G2_OPERATING_SIZING']);size=load(sizepath)
    size['native_harness']['sha256']=digest(harness/'harness.json')
    size['purpose']='Separate native free-decay diagnostic, no camera dataset or abort acceptance'
    write(sizepath,size)
    source=(root/'evidence.py').read_text().split('# %% [markdown]\n# ## 1.3 Native Evidence Audit')[0]
    source+=(Path(__file__).parents[2]/'notebooks/g2_native_free_decay.py').read_text()
    source='\n'.join(line for line in source.splitlines() if not line.startswith('# - [1.') or any(x in line for x in ('1.1','1.2')))+'\n'
    source=source.replace('# - [1.2 Native Execution](#12-native-execution)','# - [1.2 Native Execution](#12-native-execution)\n# - [1.3 Free Decay Evidence](#13-free-decay-evidence)')
    (root/'evidence.py').write_text(source)
    subprocess.run(['jwst-nb','check',str(root/'evidence.py')],check=True)
    subprocess.run(['jwst-nb','build',str(root/'evidence.py')],check=True)
    identity=load(root/'abort-identity.json');identity['files']={name:digest(name) for name in identity['files']}
    identity['files'].update({str(p):digest(p) for p in (module,Path(__file__).resolve())})
    write(root/'decay-identity.json',identity)
    print(f'Native decay prepared attempt={root} submitted={False}',flush=True)
    return root


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    prepare(parser.parse_args().report)
