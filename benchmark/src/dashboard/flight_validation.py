"""Validate completed flight output before declaring a capture successful."""
import json
from pathlib import Path
from PIL import Image
from .config import contained,digest

def validate_frame(path,output,controls):
    data=json.loads(path.read_text())
    if not isinstance(data,dict):raise ValueError('Frame record must be a JSON object')
    if data.get('capture_status') not in (None,'completed','success') or data.get('freeze_check')!='passed' or data.get('semantic_gt_verified') is not True:
        raise ValueError('Capture status/freeze/semantic GT failed or unverified')
    if type(data.get('frame_id'))!=int or type(data.get('control_step'))!=int:
        raise ValueError('Missing frame/step identity')
    expected=controls.get('resolution',data.get('resolution'))
    if not expected or data.get('resolution')!=expected:raise ValueError('Capture resolution mismatch')
    for name in ('rgb_rt.png','rgb_pt.png','semantic_segmentation.png','component_ids.png'):
        asset=contained(path.parent/name,[output])
        with Image.open(asset) as image:
            if list(image.size)!=expected:raise ValueError('Capture asset dimensions mismatch')
            image.verify()
    for name in ('class_mapping.json','component_labels.json'):
        if not isinstance(json.loads((path.parent/name).read_text()),dict):raise ValueError('Missing label mapping')
    if 'raster' in controls.get('renderers',[]):
        raster=data.get('raster',{})
        if not isinstance(raster,dict):raise ValueError('Raster record must be an object')
        if raster.get('backend')!='nvdiffrast':raise ValueError('Raster backend missing')
        packet=contained(raster['packet'],[output])
        receipt_path=contained(raster['completion'],[packet])
        if receipt_path!=packet/'triplet_complete.json':raise ValueError('Invalid Raster receipt location')
        receipt=json.loads(receipt_path.read_text())
        if not isinstance(receipt,dict):raise ValueError('Raster receipt must be an object')
        if receipt.get('frame_id')!=data['frame_id'] or receipt.get('capture_mode')!='held' or receipt.get('owner_freeze_check')!='passed':raise ValueError('Invalid Raster completion identity/freeze')
        for filename,key in (('request.json','request_sha256'),('paired_capture.json','paired_capture_sha256'),('raster/result.json','raster_result_sha256')):
            if digest(packet/filename)!=receipt.get(key):raise ValueError('Raster receipt hash mismatch')
        times=[receipt.get(key) for key in ('freeze_started_ns','raster_requested_ns','raster_started_ns','raster_finished_ns','freeze_checked_ns','sealed_ns')]
        if any(type(v)!=int for v in times) or times!=sorted(times):raise ValueError('Raster freeze ordering invalid')
        hdr=contained(raster['hdr'],[packet])
        if not hdr.is_file() or not hdr.stat().st_size:raise ValueError('Raster HDR missing')
        result=json.loads((packet/'raster/result.json').read_text())
        if not isinstance(result,dict):raise ValueError('Raster result must be an object')
        from generation.factory.raster_integrity import validate_buffers
        buffers=validate_buffers(packet,result,expected)
        if hdr!=buffers['HdrColor']:raise ValueError('Raster HDR binding mismatch')
        pair=json.loads((packet/'paired_capture.json').read_text())
        request=json.loads((packet/'request.json').read_text())
        if not isinstance(pair,dict) or not isinstance(request,dict):raise ValueError('Raster request/pair must be objects')
        if request.get('resolution')!=expected or pair.get('frame_id')!=data['frame_id']:
            raise ValueError('Raster request/pair identity mismatch')
        for renderer,name in (('realtime','rgb_rt.png'),('pathtraced','rgb_pt.png')):
            binding=pair['pair'][renderer]
            sealed=contained(binding['path'],[packet])
            published=contained(path.parent/name,[output])
            if digest(sealed)!=binding['sha256'] or digest(published)!=binding['sha256']:
                raise ValueError('Sealed/published RGB payload hash mismatch: '+renderer)
    return data['control_step']

def population(output,prepared):
    frames=list((output/'group2/optionB/auto_capture').glob('*/episode_*/step_*/frame.json'))
    valid=0;errors=[];steps=set()
    for path in frames:
        try:
            step=validate_frame(path,output,prepared.get('controls',{}))
            if step in steps:raise ValueError('Duplicate capture step')
            steps.add(step);valid+=1
        except (OSError,ValueError,KeyError,TypeError) as error:errors.append(path.parent.name+': '+str(error))
    argv=prepared.get('argv',[])
    def arg(name):
        return int(argv[argv.index(name)+1]) if name in argv else None
    cadence=arg('--group2-capture-every');duration=arg('--max-steps')
    # Older packages without explicit cadence remain population-count checked.
    if cadence and duration and steps!=set(range(0,duration,cadence)):
        errors.append('Captured steps do not match the requested schedule')
    target=prepared['requested_captures']
    return {'valid':valid,'records':len(frames),'target':target,'errors':errors,
            'complete':valid==target and len(frames)==target and not errors}
