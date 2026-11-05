"""Audit published receiving semantics and observation-export eligibility without GPU scoring."""
import argparse
import json
from pathlib import Path
import sys

from flight_acceptance import refusal, write
from observability_admission import assess

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'validation'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'temporal'))
from reconcile_g2_handover import reconcile
from receiving import ReceivingMap


def prepare(output, calibration, evaluation):
    output=Path(output).resolve()
    reason=refusal(output)
    if reason or output.exists():
        raise ValueError(reason or 'Readiness output already exists')
    output.mkdir(parents=True)
    root=Path(__file__).resolve().parents[2]
    results={}
    for name,operation in (
        ('handover',lambda:reconcile(root/'configs/g2_handover.json',root/'interface/inspector_sensor_reference_v2.json',root/'interface/measurement_register_v1.yaml',root.parent)),
        ('receiving',lambda:{'identity':ReceivingMap().identity,'declared_source_verified':True,'sensor_calibrated':False})):
        try:
            results[name]={'completed':True,'report':operation()}
        except (OSError,ValueError,KeyError,TypeError) as error:
            results[name]={'completed':False,'error_type':type(error).__name__,'error':str(error)}
        write(output/(name+'.json'),(json.dumps(results[name],indent=2)+'\n').encode())
        print(f'Readiness check={name} completed={results[name]["completed"]} output={output}',flush=True)
    results['observability']={}
    for modality in ('radiation','damage'):
        report=assess(calibration,evaluation,modality,output/modality)
        results['observability'][modality]={'input_admitted':report['input_admitted'],'reasons':report['reasons'],'integrity_errors':report['integrity_errors']}
    results['scientific_acceptance']=False
    write(output/'readiness.json',(json.dumps(results,indent=2)+'\n').encode())
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration',action='append',type=Path,default=[])
    parser.add_argument('--evaluation',action='append',type=Path,default=[])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();prepare(args.output,args.calibration,args.evaluation)
