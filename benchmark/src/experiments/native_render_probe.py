"""Prepare an isolated native viewport-wait diagnostic from measured evidence."""
import argparse
from pathlib import Path
import shutil
import subprocess

from full_flight_launch import digest, load, write
from native_profile_probe import prepare as prepare_profile


def prepare(report):
    root = prepare_profile(report)
    spec = load(root/'submission.json')
    repo = Path(spec['environment']['G2_OPERATING_REPO'])
    prior = Path(load(report)['evidence']['enrollment/enrollment.json']['path']).parent.parent
    original = Path(load(prior/'submission.json')['environment']['G2_OPERATING_HARNESS'])
    copied = Path(spec['environment']['G2_OPERATING_HARNESS'])
    entry = copied/'src/perception/run_group3_pilot.py'
    source = (original/'src/perception/run_group3_pilot.py').read_text()
    marker = '        capture = _create_group2_capture(environment, native, run_config)'
    if source.count(marker) != 1:
        raise ValueError('Native capture construction changed')
    source = source.replace(marker, "        from native_render_trace import install_trace\n        install_trace(os.environ['G2_RENDER_TRACE_OUTPUT'])\n"+marker)
    compile(source,str(entry),'exec')
    entry.write_text(source)
    module = copied/'src/perception/native_render_trace.py'
    shutil.copy2(Path(__file__).with_name('native_render_trace.py'), module)
    receipt = load(copied/'harness.json')
    receipt.pop('profiling', None)
    receipt['files'].update({str(p.relative_to(copied)):digest(p) for p in (entry,module)})
    receipt['render_trace'] = {'source_harness_sha256':digest(original/'harness.json'),'adapter_sha256':digest(__file__),'settings_modified':False}
    write(copied/'harness.json',receipt)
    sizepath = Path(spec['environment']['G2_OPERATING_SIZING'])
    size = load(sizepath)
    size['purpose'] = 'Bounded viewport wait diagnostic; no renderer settings or fidelity changes'
    size['native_harness']['sha256'] = digest(copied/'harness.json')
    write(sizepath,size)
    spec['environment'].pop('G2_NATIVE_PROFILE_OUTPUT')
    spec['environment']['G2_RENDER_TRACE_OUTPUT'] = str(root/'render-trace')
    spec['profiled'] = False
    spec['render_trace'] = True
    write(root/'submission.json',spec)
    notebook = (repo/'benchmark/notebooks/g2_operating_profile_evidence.py').read_text()
    notebook += (Path(__file__).parents[2]/'notebooks/g2_native_render_trace.py').read_text()
    (root/'evidence.py').write_text(notebook)
    subprocess.run(['jwst-nb','check',str(root/'evidence.py')],check=True)
    subprocess.run(['jwst-nb','build',str(root/'evidence.py')],check=True)
    identity = load(root/'profile-identity.json')
    identity['files'] = {name:digest(name) for name in identity['files']}
    identity['files'].update({str(p):digest(p) for p in (module,Path(__file__).resolve(),root/'evidence.py')})
    write(root/'render-identity.json',identity)
    print(f'Render diagnostic prepared attempt={root} settings_modified={False}',flush=True)
    return root


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    prepare(parser.parse_args().report)
