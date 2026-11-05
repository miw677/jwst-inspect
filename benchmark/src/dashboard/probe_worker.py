"""Run exactly one held-state triplet inside a scheduled GPU allocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run(args):
    root=args.run
    request=json.loads((root/'request.json').read_text())
    for path,value in json.loads((root/'source_pins.json').read_text()).items():
        if sha(path)!=value:raise ValueError('Executing source changed: '+path)
    for pin in request['source_pins']:
        if sha(pin['path'])!=pin['sha256']:raise ValueError('Reference source changed')
    reference=Path(request['reference_root'])
    original=json.loads((reference/'inputs.json').read_text())[request['pose']]
    row=json.loads(json.dumps(original))
    frame=row['frame'];frame['resolution']=request['resolution']
    optics=frame['camera_calibration']
    optics['vertical_aperture']=optics['horizontal_aperture']*request['resolution'][1]/request['resolution'][0]
    (root/'inputs.json').write_text(json.dumps([row],indent=2))
    (root/'active_target.json').write_text(json.dumps({'target':1,'capture_mode':'held'}))
    prepared=root/'source-prepared';prepared.mkdir()
    scene=reference/'source-prepared/source_composition.usda'
    (prepared/'source_composition.usda').write_text('#usda 1.0\n(\n subLayers = [@'+str(scene)+'@]\n)\n')
    print('Probe phase: initializing one held camera view',flush=True)
    subprocess.run([sys.executable,str(ROOT/'benchmark/tests/launch_factory_triplets.py'),'--run',str(root),'--start','0','--stop','1','--held','--host-python',sys.executable,'--raster-python',str(args.raster_python)],check=True)
    # Fixed per-reference-pose display scale prevents each candidate auto-brightening itself.
    import numpy as np
    from PIL import Image
    display=json.loads((reference/'previews/triplets.sidecar.json').read_text())
    scale=next(x['raster_display_scale'] for x in display['rows'] if x['frame_id']==request['pose'])
    raw=np.load(root/'packets/raster_packet_0000/raster/frame_0000__HdrColor.npy',allow_pickle=False)[...,:3]
    rgb=np.clip(np.log1p(np.maximum(raw,0)/scale)/np.log(2),0,1)
    Image.fromarray(np.rint(rgb*255).astype(np.uint8)).save(root/'raster-display.png')
    paths={'raster':'raster-display.png','rt':'rtx/0000/rgb_rt_0000.png','pt':'rtx/0000/rgb_pt_0000.png'}
    result={'images':{k:{'path':v,'sha256':sha(root/v)} for k,v in paths.items()},'request':request,
            'raster_display':{'reference_scale':scale,'transform':'clip(log1p(max(HDR,0)/reference_scale)/log(2),0,1)','scope':'Fixed reference display; not calibrated RGB or equal tone mapping to RTX'},
            'validation':json.loads((root/'validation.json').read_text()),'scope':'Lighting inspection only; not production data or model acceptance'}
    (root/'result.json.tmp').write_text(json.dumps(result,indent=2));(root/'result.json.tmp').replace(root/'result.json')
    print('Probe phase: completed; all three new images validated',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--raster-python',type=Path,required=True);run(p.parse_args())
