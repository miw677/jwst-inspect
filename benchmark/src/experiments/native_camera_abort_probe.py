"""Prepare live camera-policy abort authority evidence on the unchanged native capture path."""
import argparse
from pathlib import Path
import shutil
import subprocess

from native_abort_probe import prepare as prepare_abort
from full_flight_launch import load, write, digest


def prepare(report):
    root = prepare_abort(report)
    spec = load(root/'submission.json')
    harness = Path(spec['environment']['G2_OPERATING_HARNESS'])
    entry = harness/'src/perception/run_group3_pilot.py'
    source = entry.read_text()
    changes = {
        "        abort_observer = AbortObserver(environment, root/'abort-diagnostic')":
        "        abort_observer = AbortObserver(environment, root/'abort-diagnostic')\n        from native_camera_abort import CameraAbortAudit\n        camera_abort = CameraAbortAudit(root)",
        '            outcome = callbacks.after_step(step, action, row)':
        '            outcome = callbacks.after_step(step, action, row)\n            camera_abort.record(outcome)',
    }
    for before,after in changes.items():
        if source.count(before)!=1:
            raise ValueError('Native camera abort callback boundary changed')
        source = source.replace(before,after)
    compile(source,str(entry),'exec');entry.write_text(source)
    module = harness/'src/perception/native_camera_abort.py'
    shutil.copy2(Path(__file__).with_name(module.name),module)
    receipt = load(harness/'harness.json')
    receipt['files'].update({str(p.relative_to(harness)):digest(p) for p in (entry,module)})
    receipt['camera_abort_audit'] = {'source_sha256':digest(__file__),'purpose':'Actual camera belief, command, abort authority and native completion links'}
    write(harness/'harness.json',receipt)
    sizepath = Path(spec['environment']['G2_OPERATING_SIZING']);size = load(sizepath)
    size['native_harness']['sha256'] = digest(harness/'harness.json');write(sizepath,size)
    source = (root/'evidence.py').read_text()
    source += "\n# %%\n# Retain explicit unexercised status when the camera prefix never reaches abort eligibility.\nCAMERA_ABORT = {role:load_json(NATIVE/role/'camera-abort.json') for role in SUMMARY['native_execution']['roles']}\ninstall(OUTPUT/'camera-abort-proof.json', {'native_sha256':digest(NATIVE/'result.json'),'roles':{role:{'sha256':digest(NATIVE/role/'camera-abort.json'),'camera_abort_completed':row['camera_abort_completed']} for role,row in CAMERA_ABORT.items()}})\nprint(f'Camera abort evidence={CAMERA_ABORT}',flush=True)\n"
    (root/'evidence.py').write_text(source)
    subprocess.run(['jwst-nb','check',str(root/'evidence.py')],check=True)
    subprocess.run(['jwst-nb','build',str(root/'evidence.py')],check=True)
    identity = load(root/'abort-identity.json');identity['files'] = {p:digest(p) for p in identity['files']}
    identity['files'].update({str(p):digest(p) for p in (module,Path(__file__).resolve())})
    write(root/'camera-abort-identity.json',identity)
    print(f'Camera abort prepared attempt={root} submitted={False}',flush=True)
    return root


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    prepare(parser.parse_args().report)
