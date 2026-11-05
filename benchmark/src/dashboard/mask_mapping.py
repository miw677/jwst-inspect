"""Validate saved integer-mask taxonomies without importing a renderer."""
from .config import read_json

def gt_mapping_pin(dataset,frame):
    if 'gt_class_mapping_sha256_by_frame' in dataset:
        if 'gt_class_mapping_sha256' in dataset:
            raise ValueError('Use either one GT class-map pin or per-frame pins')
        return dataset['gt_class_mapping_sha256_by_frame'].get(frame)
    return dataset.get('gt_class_mapping_sha256')

def validate_map_schema(mapping,dataset_format):
    if not isinstance(mapping,dict):raise ValueError('Invalid class map')
    if dataset_format=='flight':
        if mapping.get('schema')!='group3-component-gt-v1':
            raise ValueError('Unsupported native flight class-map schema')
    elif dataset_format!='factory' or 'schema' in mapping:
        raise ValueError('Unsupported class-map schema or dataset format')

def integer_labels(mapping,path,frame,resolution,dataset_format):
    validate_map_schema(mapping,dataset_format)
    if dataset_format=='flight':
        record=read_json(path.parent/'frame.json')
        ids=mapping.get('class_ids')
        if not isinstance(record,dict) or not isinstance(ids,dict):
            raise ValueError('Invalid native flight class map')
        step=record.get('control_step');identity=record.get('frame_id')
        if type(step)!=int or step<0 or type(identity)!=int or identity<0 or path.parent.name!=frame or frame!=f'step_{step:08d}':
            raise ValueError('Native flight frame/control-step identity mismatch')
        if mapping.get('taxonomy_version')!='jwst-component-families-v1' or type(mapping.get('frame_id'))!=int or mapping['frame_id']!=identity or mapping.get('resolution')!=list(resolution) or record.get('resolution')!=list(resolution):
            raise ValueError('Native flight map identity/resolution mismatch')
        expected_ids={name:i for i,name in enumerate(('background','mirror','structure','sunshield','bus','solar_array','antenna','sensor','mli','inspector'))}
        if ids!=expected_ids or ids.get('background')!=0 or ids.get('inspector')!=9 or type(mapping.get('ignore_id'))!=int or mapping['ignore_id']!=255 or any(type(v)!=int or not 0<=v<255 for v in ids.values()) or len(set(ids.values()))!=len(ids):
            raise ValueError('Invalid native flight label IDs')
        return set(ids.values())|{255}
    classes=mapping.get('classes',{})
    if not isinstance(classes,dict):raise ValueError('Invalid class map')
    return {int(key) for key in classes if str(key).isdigit()}
