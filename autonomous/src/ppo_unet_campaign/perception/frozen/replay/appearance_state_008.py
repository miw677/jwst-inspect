"""Read effective render/light/material state, without changing it."""
from pathlib import Path
import json,hashlib,math
def serial(v):
    if isinstance(v,dict):return {str(k):serial(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [serial(x) for x in v]
    if isinstance(v,float) and not math.isfinite(v):return str(v)
    if isinstance(v,(str,int,float,bool)) or v is None:return v
    if hasattr(v,'tolist'):return serial(v.tolist())
    return str(v)
def snapshot(stage,settings,path,extra=None):
    from pxr import Usd,UsdGeom,UsdLux,UsdShade
    path=Path(path);lights=[];bindings=[];assets=[]
    for prim in stage.Traverse():
        if prim.HasAPI(UsdLux.LightAPI):
            lights.append(dict(path=str(prim.GetPath()),type=str(prim.GetTypeName()),active=prim.IsActive(),visibility=str(UsdGeom.Imageable(prim).ComputeVisibility()),world_transform=serial(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())),attributes={str(a.GetName()):serial(a.Get()) for a in prim.GetAttributes()}))
        if prim.IsA(UsdGeom.Mesh):
            mat,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial();bindings.append(dict(mesh=str(prim.GetPath()),material=str(mat.GetPath()) if mat else None))
        if prim.IsA(UsdShade.Shader):
            for a in prim.GetAttributes():
                if 'asset' in str(a.GetTypeName()).lower():assets.append(dict(prim=str(prim.GetPath()),attribute=str(a.GetName()),value=serial(a.Get())))
    layers={}
    for name,layer in [('root',stage.GetRootLayer()),('session',stage.GetSessionLayer())]:
        blob=layer.ExportToString().encode();p=path.with_name(path.stem+'-'+name+'.usda');p.write_bytes(blob);layers[name]=dict(path=p.name,sha256=hashlib.sha256(blob).hexdigest())
    import omni.usd
    context=omni.usd.get_context();active=context.get_stage()
    context_info=dict(same_stage_object=active==stage,stage_id=context.get_stage_id(),argument_root_layer=stage.GetRootLayer().identifier,argument_session_layer=stage.GetSessionLayer().identifier,
        active_root_layer=active.GetRootLayer().identifier if active else None,active_session_layer=active.GetSessionLayer().identifier if active else None,
        active_light_prims=[dict(path=str(p.GetPath()),attributes={str(a.GetName()):serial(a.Get()) for a in p.GetAttributes()}) for p in active.Traverse() if p.HasAPI(UsdLux.LightAPI)] if active else [])
    products=[dict(path=str(p.GetPath()),type=str(p.GetTypeName()),attributes={str(a.GetName()):serial(a.Get()) for a in p.GetAttributes()}) for p in stage.Traverse() if str(p.GetTypeName()) in ['RenderSettings','RenderProduct','RenderVar']]
    data=dict(settings={k:serial(settings.get(k)) for k in ['/rtx','/rtx-defaults','/persistent/rtx','/renderer']},effective_lights=lights,effective_mesh_material_bindings=bindings,resolved_shader_asset_attributes=assets,render_products=products,USD_context=context_info,layer_opinions=layers,extra=serial(extra))
    with path.open('x') as f:json.dump(data,f,indent=2,allow_nan=False)
    return dict(path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),lights=len(lights),mesh_bindings=len(bindings))
