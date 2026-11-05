"""Shared validation of retained Raster buffers; no appearance scoring."""
import json
import numpy as np
from pathlib import Path
from .frozen_raster import BUFFERS, digest

def validate_buffers(packet,result,resolution):
    packet=Path(packet).resolve();root=packet/'raster'
    report_path=root/'capture.json'
    if digest(report_path)!=result.get('report_sha256'):raise ValueError('Raster capture report hash mismatch')
    report=json.loads(report_path.read_text())
    if not isinstance(report,dict) or report.get('schema')!='nvdiffrast_capture_v1' or len(report.get('captures',[]))!=1:
        raise ValueError('Invalid Raster capture report')
    buffers=report['captures'][0]['buffers']
    if set(buffers)!=set(BUFFERS) or set(result.get('output_sha256',{}))!=set(BUFFERS):
        raise ValueError('Missing required Raster buffers')
    if [report.get('width'),report.get('height')]!=resolution:raise ValueError('Raster report dimensions mismatch')
    paths={}
    for name,row in buffers.items():
        path=(root/row['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file():raise ValueError('Raster buffer missing or outside packet')
        if digest(path)!=result['output_sha256'][name]:raise ValueError('Raster buffer hash mismatch: '+name)
        a=np.load(path,mmap_mode='r',allow_pickle=False)
        if list(a.shape)!=row['shape'] or str(a.dtype)!=row['dtype']:raise ValueError('Raster buffer shape/dtype mismatch: '+name)
        if a.ndim<2 or [a.shape[1],a.shape[0]]!=resolution:raise ValueError('Raster buffer resolution mismatch: '+name)
        paths[name]=path
    return paths


def validate_packet(packet,resolution,frame_id,published):
    """Validate held receipt, every buffer and paired/published RGB without rendering."""
    packet=Path(packet).resolve()
    complete=json.loads((packet/'triplet_complete.json').read_text())
    if complete.get('frame_id')!=frame_id or complete.get('capture_mode')!='held' or complete.get('owner_freeze_check')!='passed':
        raise ValueError('Invalid held Raster completion')
    for name,key in (('request.json','request_sha256'),('paired_capture.json','paired_capture_sha256'),('raster/result.json','raster_result_sha256')):
        if digest(packet/name)!=complete.get(key):raise ValueError('Held receipt hash mismatch')
    result=json.loads((packet/'raster/result.json').read_text())
    validate_buffers(packet,result,resolution)
    pair=json.loads((packet/'paired_capture.json').read_text())
    if pair.get('frame_id')!=frame_id:raise ValueError('Pair frame identity mismatch')
    for name,path in published.items():
        row=pair['pair'][name]
        if digest(row['path'])!=row['sha256'] or digest(path)!=row['sha256']:
            raise ValueError('Published/sealed RGB mismatch')
    keys=('freeze_started_ns','raster_requested_ns','raster_started_ns','raster_finished_ns','freeze_checked_ns','sealed_ns')
    times=[complete.get(k) for k in keys]
    if any(type(v)!=int for v in times) or times!=sorted(times):raise ValueError('Invalid held timing order')
