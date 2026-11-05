"""Verify original capture references against the retained native inventory."""
import csv
import hashlib
import json
from pathlib import Path


def run(audit, output):
    """Check producer-written byte references without granting scientific reuse."""
    audit, output = Path(audit), Path(output)
    receipt = json.loads((audit/'receipt.json').read_text())
    native = Path(receipt['native'])
    if hashlib.sha256((audit/'inventory.csv').read_bytes()).hexdigest()!=receipt['inventory_sha256']:
        raise ValueError('Retained inventory changed')
    with (audit/'inventory.csv').open() as stream:
        inventory = {r['path']:r['sha256'] for r in csv.DictReader(stream)}
    def read(path):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=inventory[str(path.relative_to(native))]:
            raise ValueError('Retained receipt changed after inventory')
        return json.loads(path.read_text())
    def verify(root, ref):
        path = (root/ref['path']).resolve()
        path.relative_to(root)
        if inventory.get(str(path.relative_to(native)))!=ref['sha256']:
            raise ValueError(f'Original producer reference differs from surviving bytes: {path}')
    result = {}
    for role in receipt['roles']:
        root = native/role
        captures = sorted(root.glob('group3_captures/*/receipt.json'))
        frames, cameras = [], list(root.glob('source_camera/capture_*.json'))
        for path in captures:
            item = read(path)
            for ref in list(item['images'].values())+[item['restricted_frame'],item['source']]:
                verify(root,ref)
            frames.append(item['identity']['control_step'])
        for path in cameras:
            item = read(path)
            verify(root,item['asset'])
            for ref in item['events']:
                verify(root,ref)
        if len(frames)!=len(set(frames)):
            raise ValueError('Duplicate retained capture control steps')
        result[role]={'capture_pairs':len(captures),'source_camera_receipts':len(cameras),'original_references_verified':True,'reuse_accepted':False}
        print(f'Retained capture references role={role} pairs={len(captures)} camera_receipts={len(cameras)}',flush=True)
    output.mkdir(parents=True,exist_ok=False)
    report={'schema':'g2_retained_arm_bindings_v1','inventory_sha256':receipt['inventory_sha256'],'roles':result,'scientific_acceptance':False}
    (output/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
