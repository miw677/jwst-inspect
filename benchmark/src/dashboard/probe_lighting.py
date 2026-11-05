"""Apply a dashboard probe's lighting to its isolated native stage."""
import json

def apply(stage,path):
    from pxr import UsdLux
    request=json.loads(path.read_text())
    mode=request['lighting'];directions=request['fills'];observed=[];found=set()
    names={'InspectionFill'+''.join(part.title() for part in key.split('_')):key for key in ('positive_x','negative_x','positive_y','negative_y','positive_z','negative_z')}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdLux.LightAPI):continue
        attr=UsdLux.LightAPI(prim).GetIntensityAttr();original=attr.Get()
        if original is None:continue
        value=original
        if mode=='sun_only_candidate' and prim.GetName()!='Sun':value=0
        elif mode=='fixed_fill_candidate' and prim.GetName() in names:
            key=names[prim.GetName()];found.add(key);value=original*directions[key]
        if value!=original:attr.Set(value)
        observed.append({'path':str(prim.GetPath()),'type':prim.GetTypeName(),'original_intensity':original,'applied_intensity':value})
    if mode=='fixed_fill_candidate' and found!=set(directions):raise ValueError('Scene does not contain all six enrolled fill lights')
    (path.parent/'applied_lighting.json').write_text(json.dumps(observed,indent=2))
