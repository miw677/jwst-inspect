"""Validate optional randomized camera radii measured from the target bounds centre."""
import math

def validate_distance(value):
    if value is None:return None
    if not isinstance(value,dict) or set(value)!={'min','max'}:raise ValueError('Camera distance requires min and max in metres')
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in value.values()):raise ValueError('Camera distances must be finite positive metres')
    if value['max']<value['min']:raise ValueError('Camera maximum distance must be at least its minimum')
    return {key:float(value[key]) for key in ('min','max')}

def apply_distance(config,value):
    distance=validate_distance(value)
    if distance is None:return
    cameras=config.get('randomization',{}).get('cameras',{})
    if cameras.get('enabled') is not True or cameras.get('strategy')!='engineering_constrained':raise ValueError('Camera distance requires enabled engineering_constrained camera randomization')
    cameras['distance']={'mode':'absolute_m',**distance}

def validate_framing(value):
    if value is None:return 'template'
    if not isinstance(value,str) or value not in ('template','partial_target'):raise ValueError('Camera framing must be template or partial_target')
    return value

def apply_camera_policy(config,distance,framing=None):
    apply_distance(config,distance)
    if validate_framing(framing)=='template':return
    cameras=config.get('randomization',{}).get('cameras',{})
    if cameras.get('enabled') is not True or cameras.get('strategy')!='engineering_constrained':raise ValueError('Partial framing requires enabled engineering_constrained camera randomization')
    validation=cameras.get('validation',{})
    if validation.get('enabled') is not True or validation.get('clipping',{}).get('enabled') is not True:raise ValueError('Partial framing requires enabled camera validation and clipping checks')
    bounds=validation.get('framing',{})
    minimum=bounds.get('min_occupancy')
    if type(minimum) not in (int,float) or not math.isfinite(minimum) or not 0<minimum<=1:raise ValueError('Partial framing requires an existing positive minimum occupancy')
    bounds.update(enabled=True,require_fully_visible=False,max_occupancy=1.0)
    validation['framing']=bounds
