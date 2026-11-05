"""Copy verified proof artifacts into a new review folder without claiming sealed custody."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from flight_acceptance import refusal, write


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def package(attempts, output):
    output = Path(output).resolve()
    sources = [Path(p).resolve() for p in attempts]
    if not sources or len(set(sources))!=len(sources):
        raise ValueError('Review package requires distinct attempts')
    reason = refusal(output)
    if reason or output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output) for p in sources):
        raise ValueError(reason or 'Review output must be new and separate')
    selected = {}
    for index,root in enumerate(sources):
        verification = json.loads((root/'verification.json').read_text())
        refs = dict(verification['files'])
        refs['verification.json'] = digest(root/'verification.json')
        contact = root/'run/contacts-proof.json'
        if contact.exists():
            for relative, checksum in json.loads(contact.read_text())['files'].items():
                refs['run/native/'+relative]=checksum
        for relative in ('run/native/trajectory.csv','run/native/collision/physics.csv','run/native/configuration.json','run/native/initial-state.json','run/native/integration.json','run/native/refinement-comparison.json','run/refinement-proof.json'):
            if (root/relative).exists():
                refs.setdefault(relative,digest(root/relative))
        for relative,checksum in refs.items():
            path = (root/relative).resolve()
            if Path(relative).is_absolute() or not path.is_relative_to(root) or path.is_symlink() or digest(path)!=checksum:
                raise ValueError(f'Review source changed or escapes its attempt: {relative}')
            selected[f'attempt_{index}/{relative}']={'source':str(path),'sha256':checksum,'bytes':path.stat().st_size}
    total = sum(r['bytes'] for r in selected.values())
    limit = int(os.environ.get('G2_REVIEW_MAX_BYTES','100000000'))
    if limit<=0 or total>limit:
        raise ValueError(f'Review package bytes={total} exceeds configured limit={limit}; arrange asset handling')
    staging = output.with_name(output.name+'.partial')
    staging.mkdir(parents=True,exist_ok=False)
    print(f'Review copy start files={len(selected)} bytes={total} output={output}',flush=True)
    for relative,row in selected.items():
        target = staging/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        with Path(row['source']).open('rb') as source, target.open('xb') as destination:
            shutil.copyfileobj(source,destination)
        target.chmod(target.stat().st_mode | 0o040)
        if digest(target)!=row['sha256']:
            raise ValueError(f'Review copy checksum failed: {relative}')
    receipt = {'schema':'g2_review_evidence_v1','files':selected,'total_bytes':total,
               'source_sha256':digest(Path(__file__)),'sealed_custody':False,'recipient_open_verified':False,
               'qualification':'Verified proof snapshot for review; source paths are provenance. External execution inputs are not bundled, PDF and sealed release remain separate.'}
    write(staging/'manifest.json',(json.dumps(receipt,indent=2)+'\n').encode())
    write(staging/'README.txt',b'Open each attempt/evidence.html or evidence.ipynb for the recorded outputs.\nVerify artifact hashes against manifest.json. This is a review copy, not a sealed release or a self-contained rerun package.\n')
    staging.rename(output)
    print(f'Review copy complete files={len(selected)} bytes={total} sealed={False} output={output}',flush=True)
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',action='append',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();package(args.attempt,args.output)
