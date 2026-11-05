"""Serialize only permitted aggregate metrics, with explicit provenance qualification."""
import math
from .config import contained, digest, read_json

def aggregate(data):
    if not isinstance(data,dict): raise ValueError('Report must be an aggregate object')
    output={}
    for key in ('mIoU_core','mIoU_all'):
        if key in data:
            value=data[key]
            if value is not None and (type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1):
                raise ValueError('Invalid aggregate score')
            output[key]=value
    for key in ('per_class_IoU','splits'):
        if key not in data:continue
        values=data[key]
        if not isinstance(values,dict):raise ValueError('Invalid aggregate map')
        for name,value in values.items():
            if not isinstance(name,str) or len(name)>100:raise ValueError('Invalid aggregate label')
            if key=='splits':
                if name not in ('train','val','validation','test','final_hidden') or type(value)!=int or value<0:raise ValueError('Invalid aggregate split count')
            elif value is not None and (type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1):
                raise ValueError('Invalid per-class score')
        output[key]=values
    for key in ('core_classes','classes_scored'):
        if key in data:
            if not isinstance(data[key],list) or any(type(v) not in (str,int) for v in data[key]):raise ValueError('Invalid class list')
            output[key]=data[key]
    # No arbitrary nested report payload or per-frame rows cross this boundary.
    for key in ('model','renderer','split_source'):
        if isinstance(data.get(key),str):output[key]=data[key]
    return output

def load_reports(config):
    reports,errors=[],[]
    datasets={d['id']:d for d in config['datasets']}
    fields=('model_sha256','split_sha256','configuration_sha256','class_mapping_sha256','scoring_population_sha256')
    for source in config['metric_reports']:
        try:
            if source['access']!='development_review':
                reports.append({'id':source['id'],'dataset_id':source.get('dataset_id'),'protected':True});continue
            dataset=datasets.get(source.get('dataset_id'))
            if source.get('dataset_id') and dataset is None:raise ValueError('Report references an unknown dataset')
            path=contained(source['path'],config['data_roots'])
            if digest(path)!=source['sha256']:raise ValueError('Metric report hash mismatch')
            data=read_json(path)
            from .dataset_binding import dataset_binding
            provenance,notes=dataset_binding(data,dataset,config['data_roots'])
            if dataset is None:notes.append('Dataset binding unresolved')
            for key in fields:
                expected=(dataset or {}).get(key)
                if key=='class_mapping_sha256':expected=(dataset or {}).get('gt_class_mapping_sha256')
                supplied=source.get(key)
                recorded=data.get(key) if isinstance(data,dict) else None
                if supplied and expected and supplied!=expected:raise ValueError('Incompatible report '+key)
                if supplied and recorded and supplied!=recorded:raise ValueError('Report content/enrollment mismatch: '+key)
                if not supplied or not expected or not recorded:notes.append(key+' unresolved')
            reports.append({'id':source['id'],'label':source['label'],'scope':source['scope'],
                'source':str(path),'sha256':source['sha256'],'dataset_id':source.get('dataset_id'),
                **{key:source.get(key) for key in fields},'data':aggregate(data),
                'dataset_provenance':provenance,'binding_status':'unresolved' if notes or provenance['status']!='verified' else 'verified','binding_notes':notes,
                'warning':'Permitted aggregate fields only; original scoring population, not a score for the selected image. Unresolved provenance is not a qualified dataset/model comparison.'})
        except (OSError,ValueError,KeyError,TypeError) as error:errors.append(f"{source['id']}: {error}")
    return reports,errors
