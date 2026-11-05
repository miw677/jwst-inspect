"""Reconcile perception producer dataset fingerprints without importing training code."""
import hashlib
import re
from pathlib import Path
from .config import contained,digest

def _optional_text(data,key,pattern=None):
    value=data.get(key)
    if value is not None and (not isinstance(value,str) or (pattern and not re.fullmatch(pattern,value))):
        raise ValueError('Invalid report provenance '+key)
    return value

def _public_provenance(**values):
    fields=('status','reason','recorded_fingerprint','observed_fingerprint','content_sha256','population','producer_location_recorded')
    public={key:values[key] for key in fields if key in values}
    if any(value is not None and type(value) not in (str,int,bool) for value in public.values()):
        raise ValueError('Invalid public dataset provenance')
    return public

def dataset_binding(data,dataset,roots):
    if not isinstance(data,dict):raise ValueError('Report must be an aggregate object')
    # Validate before every unresolved branch, which also serializes provenance.
    recorded=_optional_text(data,'dataset_fingerprint',r'[0-9a-f]{16}')
    expected=_optional_text(data,'dataset_content_sha256',r'[0-9a-f]{64}')
    recorded_path=_optional_text(data,'dataset')
    renderer=_optional_text(data,'renderer')
    count=data.get('num_frames')
    if count is not None and (type(count) is not int or count<0):
        raise ValueError('Invalid report provenance num_frames')
    notes=[]
    if not dataset or dataset.get('format')!='factory':
        return _public_provenance(status='unresolved',reason='Unsupported or missing dataset layout'),['dataset content identity unresolved']
    root=contained(dataset['root'],roots)
    if renderer not in ('rt','pt','raster'):
        return _public_provenance(status='unresolved',reason='Renderer/population unspecified'),['dataset content identity unresolved']
    items=[]
    for rgb in sorted(root.glob(f'rgb_{renderer}_*.png')):
        frame=rgb.stem.rsplit('_',1)[-1]
        seg=root/f'semantic_segmentation_{frame}.png';labels=root/f'segmentation_classes_{frame}.json'
        if seg.is_file() and labels.is_file():items.append((rgb,seg,labels))
    if not items or (count is not None and count!=len(items)):
        return _public_provenance(status='unresolved',reason='Recorded population differs or is not enrolled',recorded_fingerprint=recorded),['dataset scoring population unresolved']
    weak=hashlib.sha256()
    for row in items:
        for path in row:
            path=contained(path,[root]);weak.update(f'{path.name}:{path.stat().st_size}|'.encode())
    observed=weak.hexdigest()[:16]
    if recorded and recorded!=observed:raise ValueError('Report dataset_fingerprint contradicts selected dataset')
    # Producer legacy fingerprints hash names and sizes, not bytes. They cannot certify content.
    status='unresolved'
    if expected:
        strong=hashlib.sha256()
        for row in items:
            for path in row:strong.update(f'{path.name}:{digest(path)}|'.encode())
        if strong.hexdigest()!=expected:raise ValueError('Report dataset content digest mismatch')
        status='verified'
    else:notes.append('Legacy dataset fingerprint is not a content digest')
    if recorded_path and Path(recorded_path).resolve() not in (root,root.parent if root.name=='dataset' else root):
        notes.append('Producer dataset location differs; content identity required for relocation')
    # Preserve useful evidence without serializing the producer private location.
    return _public_provenance(status=status,recorded_fingerprint=recorded,observed_fingerprint=observed,
            content_sha256=expected,population=len(items),producer_location_recorded=bool(recorded_path)),notes
