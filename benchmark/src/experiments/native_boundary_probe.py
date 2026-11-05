"""Prepare the measured native capture-boundary experiment in an isolated harness."""
import argparse
from pathlib import Path
import shutil
import subprocess

from full_flight_launch import digest,load,write
from native_render_probe import prepare as prepare_trace


def prepare(report):
    root = prepare_trace(report)
    spec = load(root/'submission.json')
    harness = Path(spec['environment']['G2_OPERATING_HARNESS'])
    entry = harness/'src/perception/run_group3_pilot.py'
    source = entry.read_text()
    marker = "        install_trace(os.environ['G2_RENDER_TRACE_OUTPUT'])"
    if source.count(marker) != 1:
        raise ValueError('Trace installation changed')
    source = source.replace(marker,marker+"\n        from native_readback_boundary import install_boundary\n        install_boundary(os.environ['G2_READBACK_BOUNDARY_OUTPUT'])")
    compile(source,str(entry),'exec')
    entry.write_text(source)
    module = harness/'src/perception/native_readback_boundary.py'
    shutil.copy2(Path(__file__).with_name(module.name),module)
    receipt = load(harness/'harness.json')
    receipt['files'].update({str(p.relative_to(harness)):digest(p) for p in (entry,module)})
    receipt['readback_boundary'] = {'adapter_sha256':digest(__file__),'production_enabled':False}
    write(harness/'harness.json',receipt)
    sizepath = Path(spec['environment']['G2_OPERATING_SIZING'])
    size = load(sizepath)
    size['native_harness']['sha256'] = digest(harness/'harness.json')
    size['purpose'] = 'Bounded readback boundary experiment; prior measured grant, unchanged fidelity'
    write(sizepath,size)
    spec['environment']['G2_READBACK_BOUNDARY_OUTPUT'] = str(root/'readback-boundary')
    spec['readback_boundary'] = True
    write(root/'submission.json',spec)
    script = root/'evidence.py'
    script.write_text(script.read_text()+(Path(__file__).parents[2]/'notebooks/g2_readback_boundary.py').read_text())
    subprocess.run(['jwst-nb','check',str(script)],check=True)
    subprocess.run(['jwst-nb','build',str(script)],check=True)
    identity = load(root/'render-identity.json')
    identity['files'] = {name:digest(name) for name in identity['files']}
    identity['files'].update({str(p):digest(p) for p in (module,Path(__file__).resolve())})
    write(root/'boundary-identity.json',identity)
    print(f'Boundary experiment prepared attempt={root} production_enabled={False}',flush=True)
    return root


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    prepare(parser.parse_args().report)
