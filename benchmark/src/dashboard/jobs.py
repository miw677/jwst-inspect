"""Export capture jobs from dashboard settings without a browser or job submission."""
import argparse
import io
import json
from pathlib import Path
import zipfile
from .config import load_config
from .setup_catalog import load_setup

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('check','export'))
    parser.add_argument('--config',type=Path)
    parser.add_argument('--overlay',type=Path)
    parser.add_argument('--settings',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    try:
        config=load_config(args.config,args.overlay)
        if args.command=='check':
            setup=load_setup(config)
            checks=[]
            for section in ('lighting_probe','dataset_capture'):
                for pin in config.get(section,{}).get('pins',[]):
                    from .config import digest
                    try:valid=digest(pin['path'])==pin['sha256'];detail='hash matched' if valid else 'hash mismatch'
                    except OSError as error:valid=False;detail=str(error)
                    checks.append({'feature':section,'path':pin['path'],'ready':valid,'detail':detail})
                for key in ('host_python','raster_python'):
                    path=config.get(section,{}).get(key)
                    if path:checks.append({'feature':section,'path':path,'ready':Path(path).is_file(),'detail':key})
            flight=config['flight_capture']
            from .config import ROOT
            checks.append({'feature':'flight_capture','path':flight['python'],'ready':Path(flight['python']).is_file(),'detail':'Flight Python'})
            checks.append({'feature':'flight_capture','path':flight['package'],'ready':(ROOT.parent/flight['package']/'launchers/run_cli.py').is_file(),'detail':'Flight source'})
            print(json.dumps({'checks':checks,'setup_errors':setup['errors'],'scope':'Path and pin checks only; no render, GPU allocation or recipient execution qualification'},indent=2))
            return int(any(not item['ready'] for item in checks) or bool(setup['errors']))
        if not args.settings or not args.output:parser.error('export requires --settings and --output')
        settings=json.loads(args.settings.read_text())
        if settings.get('viewpoint_source')=='randomized':
            from .slurm_export import export_bundle
            request={'experiment':settings.get('name'),'viewpoint_source':'randomized',
                'resolution':settings['resolution'],'lighting':settings['lighting_condition'],
                'fills':settings.get('directional_fill_multipliers') or {},
                'exposure_ev':settings.get('exposure_offset_ev'),'seed':settings['seed'],
                'budget':settings['image_count'],'renderers':settings['renderers']}
            content=export_bundle(request,config['dataset_capture'],settings)
        else:
            from .flight_capture import export
            content=export(settings,config)
        with args.output.open('xb') as stream:stream.write(content)
        with zipfile.ZipFile(io.BytesIO(content)) as bundle:names=bundle.namelist()
        print(json.dumps({'package':str(args.output.resolve()),'files':names,'submitted':False},indent=2))
        return 0
    except (OSError,ValueError,KeyError,TypeError) as error:
        parser.exit(1,str(error)+'\n')

if __name__=='__main__':
    raise SystemExit(main())
