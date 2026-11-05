"""Send a complete native script through the session-bound, byte-retaining connector."""

import argparse
import ast
import hashlib
import inspect
import json
import sys
from pathlib import Path

from control import call


def validation_script_source(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    compile(text, str(path), "exec")
    source = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "text": text}
    return (
        "observatory_validation_source="
        + repr(source)
        + '\nexec(compile(observatory_validation_source["text"],observatory_validation_source["path"],"exec"),globals())\n'
    )


def refresh_presentation_source():
    base = Path(__file__).resolve().parents[2]
    sources = {name: (base / "src/observatory" / (name + ".py")).read_text() for name in ("presentation", "director", "overlay")}
    for name, code in sources.items():
        compile(code, str(base / "src/observatory" / (name + ".py")), "exec")
    palette = (base / "config/observatory/director_palette.json").read_text()
    json.loads(palette)
    return (
        """import gc,hashlib,json,os,sys,uuid
import numpy as np
from observatory.runtime import Runtime
from observatory.common import atomic_json,utc
r=Runtime.active_instance
if r.playing or r.physics.future or r.encounter.busy or r.capture_hold or r.recorder.busy or r.transition or r.tour or r.flyover or r.recording.active:raise RuntimeError('presentation refresh requires paused and settled owners')
sources="""
        + repr(sources)
        + """
palette="""
        + repr(palette)
        + """
out=r.root/'logs'/r.session/'refreshes'/uuid.uuid4().hex
source=out/'study/src/observatory';source.mkdir(parents=True)
configuration=out/'study/config';configuration.mkdir(parents=True)
palette_path=configuration/'director_palette.json';palette_path.write_text(palette)
saved={name:dict(sys.modules['observatory.'+name].__dict__) for name in sources}
owners={name:getattr(r,name) for name in ('snapshot','physics','encounter','recorder','recording','terrain','camera_adapter','timeline','transport','sub','actions','stage','camera_op')}
packet=r.encounter.packet;service=r.encounter.service;provider=r.physics.provider
camera=r.camera_op.Get();vectors={name:getattr(r,name).copy() for name in ('eye','target','origin','rotation')}
navigation={name:getattr(r,name) for name in ('focus','preset','frame','camera_owned','follow_enabled','playing','rate')}
layers={layer.identifier:hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in r.stage.GetLayerStack(includeSessionLayers=True)}
old_class=r.overlay.__class__;old_palette=os.environ.get('OBS_PRESENTATION_PALETTE')
missing=object();old_palette_source=getattr(r.overlay,'palette_source',missing)
old_annotation_colors=[(widget,widget.color) for widget in [*(label for transform,label in r.overlay.labels),*r.overlay.leaders]]
extensions=[value for value in gc.get_objects() if type(value).__module__=='dt_solar_observatory.entrypoint' and type(value).__name__=='ObservatoryExtension' and value.runtime is r]
if len(extensions)!=1:raise RuntimeError('presentation refresh requires one identified active extension registry')
registry=extensions[0]._registry;previous_capabilities=registry['observatory.capabilities']
selected_year=r.year_model.as_int;selected_day=r.day_model.as_float
director_attribute_names={name for name in vars(r) if name.startswith('director_') or name=='year_field'}
def control_signature(control):
    params=dict(control.params)
    if control.action=='focus':params.setdefault('preset','body')
    return control.identifier,control.action,json.dumps(params,sort_keys=True)
before={control_signature(control) for control,widget in r.director_controls}
record={'utc':utc(),'status':'pending','session':r.session,'pid':r.identity()['pid'],'stage':r.stage_path,'modules':{name:hashlib.sha256(code.encode()).hexdigest() for name,code in sources.items()},'palette':{'path':str(palette_path),'sha256':hashlib.sha256(palette.encode()).hexdigest()}}
atomic_json(out/'result.json',record)
try:
    os.environ['OBS_PRESENTATION_PALETTE']=str(palette_path)
    for name,code in sources.items():
        path=source/(name+'.py');path.write_text(code);module=sys.modules['observatory.'+name];module.__file__=str(path);exec(compile(code,str(path),'exec'),module.__dict__)
    sys.modules['observatory.director'].build_director(r)
    r.year_model.set_value(selected_year);r.day_model.set_value(selected_day)
    r.overlay.__class__=sys.modules['observatory.overlay'].Overlay;r.overlay.initialize_contexts();r.overlay.last=0.;r.overlay.update()
    after={control_signature(control) for control,widget in r.director_controls}
    if not before<=after:raise RuntimeError('presentation refresh changed an existing control identifier, action or parameters')
    if any(getattr(r,name) is not value for name,value in owners.items()) or r.encounter.packet is not packet or r.encounter.service is not service or r.physics.provider is not provider:raise RuntimeError('presentation refresh replaced a physical or runtime owner')
    if r.camera_op.Get()!=camera or any(not np.array_equal(getattr(r,name),value) for name,value in vectors.items()) or any(getattr(r,name)!=value for name,value in navigation.items()):raise RuntimeError('presentation refresh changed the camera, transport or physical epoch')
    if layers!={layer.identifier:hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in r.stage.GetLayerStack(includeSessionLayers=True)}:raise RuntimeError('presentation refresh authored a USD scene change')
    def presented_capabilities(previous=previous_capabilities,runtime=r):return {**previous(),'presentation':sys.modules['observatory.director'].director_catalog(runtime)}
    registry['observatory.capabilities']=presented_capabilities
    record.update(status='adopted',existing_controls_preserved=True,physical_owners_preserved=True,camera_preserved=True,usd_layers_preserved=True,controls_before=len(before),controls_after=len(after))
    atomic_json(out/'result.json',record);r.live_controls_refresh={'receipt':str(out/'result.json'),'sha256':hashlib.sha256((out/'result.json').read_bytes()).hexdigest(),'modules':record['modules'],'palette':record['palette'],'scope':'presentation only; physical solver and controls retain their existing owners'}
    r.live_annotations_refresh=r.live_controls_refresh
    r.activity.emit('runtime.presentation_refreshed',**r.live_controls_refresh);print(json.dumps(record))
except BaseException as exc:
    registry['observatory.capabilities']=previous_capabilities
    if old_palette is None:os.environ.pop('OBS_PRESENTATION_PALETTE',None)
    else:os.environ['OBS_PRESENTATION_PALETTE']=old_palette
    for name,values in saved.items():module=sys.modules['observatory.'+name];module.__dict__.clear();module.__dict__.update(values)
    r.overlay.__class__=old_class
    cleanup=[]
    try:
        sys.modules['observatory.director'].build_director(r);r.year_model.set_value(selected_year);r.day_model.set_value(selected_day)
        r.overlay.last=0.;r.overlay.last_projection=None;r.overlay.update()
        for widget,color in old_annotation_colors:widget.color=color
        if old_palette_source is missing:r.overlay.__dict__.pop('palette_source',None)
        else:r.overlay.palette_source=old_palette_source
    except BaseException as error:cleanup.append(f'{type(error).__name__}: {error}')
    for name in list(vars(r)):
        if (name.startswith('director_') or name=='year_field') and name not in director_attribute_names:r.__dict__.pop(name,None)
    record.update(status='rolled_back',error=f'{type(exc).__name__}: {exc}',cleanup_errors=cleanup);atomic_json(out/'result.json',record)
    raise
"""
    )


def refresh_tour_source(predecessor, source_directory=None, control_predecessor=None):
    directory = Path(source_directory or Path(__file__).resolve().parents[2] / "src/observatory")
    sources = {}
    controls = {}
    for name in ("calibration_state", "tour"):
        sources[name] = {}
        for version, base in (("predecessor", Path(predecessor)), ("candidate", directory)):
            path = (base / (name + ".py")).resolve()
            raw = path.read_bytes()
            code = raw.decode("utf-8")
            compile(code, str(path), "exec")
            sources[name][version] = {"path": str(path), "text": code, "sha256": hashlib.sha256(raw).hexdigest()}
    if control_predecessor:
        for module, owner, names in (("runtime", "Runtime", ("dispatch", "set_tour")), ("director", None, ("control_status",))):
            spec = {"owner": owner, "names": names}
            definitions = {}
            for version, base in (("predecessor", Path(control_predecessor)), ("candidate", directory)):
                path = (base / (module + ".py")).resolve()
                raw = path.read_bytes()
                code = raw.decode()
                compile(code, str(path), "exec")
                tree = ast.parse(code)
                nodes = next(node.body for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner) if owner else tree.body
                methods = {node.name: node for node in nodes if isinstance(node, ast.FunctionDef) and node.name in names}
                if set(methods) != set(names) or any(node.decorator_list for node in methods.values()):
                    raise RuntimeError(f"tour control source definitions differ: {module}")
                definitions[version] = {name: ast.dump(node.args, include_attributes=False) for name, node in methods.items()}
                try:
                    spec[version + "_defaults"] = {
                        name: {
                            "positional": tuple(ast.literal_eval(value) for value in node.args.defaults) or None,
                            "keyword": {
                                arg.arg: ast.literal_eval(value)
                                for arg, value in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=False)
                                if value is not None
                            }
                            or None,
                        }
                        for name, node in methods.items()
                    }
                except (ValueError, TypeError) as exc:
                    raise RuntimeError(f"tour control requires literal verified defaults: {module}") from exc
                spec[version] = {"path": str(path), "text": code, "sha256": hashlib.sha256(raw).hexdigest()}
            if definitions["predecessor"] != definitions["candidate"]:
                raise RuntimeError(f"tour control signatures changed: {module}")
            controls[module] = spec
    return (
        """import __future__,hashlib,json,sys,types,uuid
import numpy as np
from observatory.runtime import Runtime
from observatory.common import atomic_json,utc
r=Runtime.active_instance
if r.runtime_error or r.sub is None:raise RuntimeError('tour refresh requires healthy runtime updates')
if r.playing or r.physics.future or r.encounter.busy or r.transition or r.flyover or r.tour or r.capture_hold or r.recorder.busy or r.recording.active:raise RuntimeError('tour refresh requires paused and settled owners')
tasks=list(getattr(r,'capture_tasks',()))
tasks.extend(getattr(r,name,None) for name in ('calendar_task','provider_transition','reset_task','encounter_recovery_task'))
tasks.extend(getattr(r.terrain,name,None) for name in ('future','coastal_future','ocean_init','ocean_future'))
tasks.extend(getattr(r.terrain,'route_preparation_futures',()))
if any(task is not None and not task.done() for task in tasks):raise RuntimeError('tour refresh requires asynchronous work to settle')
sources="""
        + repr(sources)
        + """
controls="""
        + repr(controls)
        + """
def code_value(value):
    if isinstance(value,types.CodeType):
        names=('co_argcount','co_posonlyargcount','co_kwonlyargcount','co_nlocals','co_stacksize','co_flags','co_code','co_consts','co_names','co_varnames','co_freevars','co_cellvars','co_name','co_qualname','co_exceptiontable')
        return {name:code_value(getattr(value,name)) for name in names}
    if isinstance(value,(tuple,list)):return [code_value(item) for item in value]
    if isinstance(value,frozenset):return sorted((code_value(item) for item in value),key=repr)
    return repr(value)
def functions(module):
    result={}
    for name,value in vars(module).items():
        if getattr(value,'__module__',None)!=module.__name__:continue
        if isinstance(value,types.FunctionType):result[name]=value
        elif isinstance(value,type):
            for method,function in vars(value).items():
                if isinstance(function,(classmethod,staticmethod)):function=function.__func__
                if isinstance(function,types.FunctionType):result[name+'.'+method]=function
    return result
def signatures(module):
    return {name:hashlib.sha256(json.dumps([code_value(function.__code__),repr(function.__defaults__),repr(function.__kwdefaults__)],sort_keys=True).encode()).hexdigest() for name,function in functions(module).items()}
def candidate(name,spec,flags):
    module=types.ModuleType('observatory.'+name);module.__package__='observatory';module.__file__=spec['path']
    exec(compile(spec['text'],spec['path'],'exec',flags=flags,dont_inherit=True),module.__dict__)
    return module
package=sys.modules['observatory'];previous={};identities={};expected_signatures={};flags={}
future_mask=0
for name in __future__.all_feature_names:future_mask|=getattr(__future__,name).compiler_flag
for name,spec in sources.items():
    module=sys.modules.get('observatory.'+name)
    if module is None:
        if hasattr(package,name):raise RuntimeError(f'tour refresh refuses an unregistered package module: {name}')
        previous[name]=None;flags[name]=0;identities[name]={'module_absent':True};expected_signatures[name]=signatures(candidate(name,spec['predecessor'],0));continue
    previous[name]=module;values={function.__code__.co_flags&future_mask for function in functions(module).values()}
    if len(values)!=1:raise RuntimeError(f'tour refresh requires one compiler-feature policy: {name}')
    flags[name]=values.pop();expected=candidate(name,spec['predecessor'],flags[name]);observed=signatures(module)
    if observed!=signatures(expected):raise RuntimeError(f'tour refresh refuses unknown loaded predecessor: {name}')
    identities[name]=observed;expected_signatures[name]=signatures(expected)
def owned_code(spec,owner,name,flags):
    code=compile(spec['text'],spec['path'],'exec',flags=flags,dont_inherit=True)
    if owner:
        matches=[item for item in code.co_consts if isinstance(item,types.CodeType) and item.co_name==owner]
        if len(matches)!=1:raise RuntimeError('tour control class code is ambiguous')
        code=matches[0]
    matches=[item for item in code.co_consts if isinstance(item,types.CodeType) and item.co_name==name]
    if len(matches)!=1:raise RuntimeError('tour control function code is ambiguous')
    return matches[0]
method_plan=[];control_identities={}
for module_name,spec in controls.items():
    module=sys.modules['observatory.'+module_name];owner=getattr(module,spec['owner']) if spec['owner'] else module
    for name in spec['names']:
        old=getattr(owner,name)
        if not isinstance(old,types.FunctionType) or old.__closure__ or spec['owner'] and name in r.__dict__:raise RuntimeError('tour refresh refuses overridden control binding')
        expected_defaults=spec['predecessor_defaults'][name]
        if old.__defaults__!=expected_defaults['positional'] or old.__kwdefaults__!=expected_defaults['keyword']:raise RuntimeError(f'tour refresh refuses unknown control defaults: {module_name}.{name}')
        compiler_flags=old.__code__.co_flags&future_mask;expected=owned_code(spec['predecessor'],spec['owner'],name,compiler_flags)
        if code_value(old.__code__)!=code_value(expected):raise RuntimeError(f'tour refresh refuses unknown loaded control: {module_name}.{name}')
        code=owned_code(spec['candidate'],spec['owner'],name,compiler_flags);current=types.FunctionType(code,module.__dict__,name,old.__defaults__)
        current.__kwdefaults__=old.__kwdefaults__;current.__annotations__=dict(old.__annotations__);current.__qualname__=code.co_qualname
        method_plan.append((owner,name,old,current));control_identities[module_name+'.'+name]=hashlib.sha256(json.dumps(code_value(old.__code__),sort_keys=True).encode()).hexdigest()
old_actions=dict(r.actions)
if controls and (getattr(old_actions.get('tour'),'__self__',None) is not r or getattr(old_actions.get('tour'),'__func__',None) is not Runtime.set_tour):raise RuntimeError('tour action binding differs from the reviewed runtime method')
owners={name:getattr(r,name) for name in ('physics','snapshot','encounter','recorder','recording','terrain','camera_adapter','timeline','transport','sub','actions','stage','camera_op')}
packet=r.encounter.packet;provider=r.physics.provider;service=r.encounter.service;pool=r.encounter.pool
camera=r.camera_op.Get();vectors={name:getattr(r,name).copy() for name in ('eye','target','rotation')}
navigation={name:getattr(r,name) for name in ('focus','preset','frame','camera_owned','follow_enabled','playing','rate','tour','transition','flyover')}
layers=tuple(r.stage.GetLayerStack(includeSessionLayers=True));layer_hashes={layer.identifier:hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in layers}
missing=object();attributes={name:getattr(package,name,missing) for name in sources};old_refresh=getattr(r,'live_tour_refresh',missing);old_director_context=r.__dict__.get('director_last_context',missing)
out=r.root/'logs'/r.session/'refreshes'/uuid.uuid4().hex;out.mkdir(parents=True)
for name,versions in sources.items():
    for version,spec in versions.items():(out/(name+'_'+version+'.py')).write_bytes(spec['text'].encode())
for name,spec in controls.items():
    for version in ('candidate','predecessor'):(out/(name+'_'+version+'.py')).write_bytes(spec[version]['text'].encode())
record={'schema':'observatory-tour-refresh-v1','utc':utc(),'status':'pending','session':r.session,'pid':r.identity()['pid'],'stage':r.stage_path,'sources':{name:{version:{key:value for key,value in spec.items() if key!='text'} for version,spec in versions.items()} for name,versions in sources.items()},'predecessor_signatures':identities,'stage_layer_sha256_before':layer_hashes,'window_actions':[]}
record['controls']={name:{'owner':spec['owner'],'names':spec['names'],**{version:{key:value for key,value in spec[version].items() if key!='text'} for version in ('candidate','predecessor')}} for name,spec in controls.items()};record['control_predecessor_signatures']=control_identities
atomic_json(out/'result.json',record)
try:
    for name,spec in sources.items():
        module=candidate(name,spec['candidate'],flags[name])
        if name=='calibration_state':
            before={key:value for key,value in expected_signatures[name].items() if key.startswith('CalibrationState.')};after={key:value for key,value in signatures(module).items() if key.startswith('CalibrationState.')}
            if before!=after:raise RuntimeError('tour refresh may only add chapter helpers; existing calibration owner changed')
        sys.modules[module.__name__]=module;setattr(package,name,module)
    for owner,name,old,current in method_plan:setattr(owner,name,current)
    if controls:r.actions['tour']=r.set_tour;r.director_last_context=None
    if any(r.actions.get(name) is not value for name,value in old_actions.items() if not controls or name!='tour') or set(r.actions)!=set(old_actions):raise RuntimeError('tour refresh changed another action binding')
    if any(getattr(r,name) is not value for name,value in owners.items()) or r.encounter.packet is not packet or r.encounter.service is not service or r.encounter.pool is not pool or r.physics.provider is not provider:raise RuntimeError('tour refresh changed retained owners or physical packet')
    if r.camera_op.Get()!=camera or any(not np.array_equal(getattr(r,name),value) for name,value in vectors.items()) or any(getattr(r,name)!=value for name,value in navigation.items()):raise RuntimeError('tour refresh changed navigation or playback')
    after={layer.identifier:hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in r.stage.GetLayerStack(includeSessionLayers=True)}
    if after!=layer_hashes:raise RuntimeError('tour refresh authored scene layers')
    record.update(status='adopted',stage_layer_sha256_after=after,physical_packet_preserved=True,camera_preserved=True,playback_preserved=True,solver_replaced=False,scene_reopened=False,ui_rebuilt=False)
    atomic_json(out/'result.json',record)
    r.live_tour_refresh={'receipt':str(out/'result.json'),'sha256':hashlib.sha256((out/'result.json').read_bytes()).hexdigest(),'modules':{name:spec['candidate']['sha256'] for name,spec in sources.items()}}
    r.activity.emit('runtime.tour_refreshed',**r.live_tour_refresh);print(r.live_tour_refresh)
except BaseException as exc:
    for owner,name,old,current in method_plan:setattr(owner,name,old)
    r.actions.clear();r.actions.update(old_actions)
    for name,module in previous.items():
        if module is None:sys.modules.pop('observatory.'+name,None)
        else:sys.modules['observatory.'+name]=module
    for name,value in attributes.items():
        if value is missing:
            if hasattr(package,name):delattr(package,name)
        else:setattr(package,name,value)
    if old_refresh is missing:r.__dict__.pop('live_tour_refresh',None)
    else:r.live_tour_refresh=old_refresh
    if old_director_context is missing:r.__dict__.pop('director_last_context',None)
    else:r.director_last_context=old_director_context
    record.update(status='rolled_back',error={'type':type(exc).__name__,'message':str(exc)});atomic_json(out/'result.json',record)
    raise
"""
    )


def visibility_method_sources():
    directory = Path(__file__).resolve().parents[2] / "src/observatory"
    result = {}
    for module, class_name, names in (("encounter_runtime", "EncounterRuntime", ("render",)), ("terrain_runtime", "TerrainRuntime", ("author", "update"))):
        path = directory / (module + ".py")
        text = path.read_text()
        tree = ast.parse(text)
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
        methods = [node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name in names]
        if {node.name for node in methods} != set(names):
            raise RuntimeError(f"visibility methods unavailable: {class_name}")
        fragments = {}
        lines = text.splitlines(keepends=True)
        for method in methods:
            if method.decorator_list or method.args.defaults or any(value is not None for value in method.args.kw_defaults):
                raise RuntimeError(f"visibility refresh requires undecorated methods without default arguments: {class_name}.{method.name}")
            matches = []
            for node in ast.walk(method):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "Set"
                    and len(node.args) == 1
                    and not node.keywords
                    and ast.unparse(node.args[0]) == "UsdGeom.Tokens.inherited"
                ):
                    value = node.func.value
                    if (
                        isinstance(value, ast.Call)
                        and isinstance(value.func, ast.Attribute)
                        and value.func.attr == "GetVisibilityAttr"
                        and not value.args
                        and not value.keywords
                    ):
                        matches.append((node, value.func.value))
            if len(matches) != 1:
                raise RuntimeError(f"visibility method must contain exactly one own-prim visibility change: {class_name}.{method.name}")
            node, base = matches[0]
            if node.lineno != node.end_lineno:
                raise RuntimeError("visibility replacement must preserve the existing source line layout")
            prefix = "".join(lines[: node.lineno - 1]).encode("utf-8")
            line = lines[node.lineno - 1].encode("utf-8")
            predecessor = (
                prefix
                + line[: node.col_offset]
                + (ast.get_source_segment(text, base) + ".MakeVisible()").encode("utf-8")
                + line[node.end_col_offset :]
                + "".join(lines[node.lineno :]).encode("utf-8")
            ).decode("utf-8")
            fragments[method.name] = {"current": text, "predecessor": predecessor}
        result[module] = {"path": str(path), "source": text, "class_name": class_name, "methods": fragments}
    return result


def visibility_method_code(source, path, class_name, method_name, flags=0):
    import types

    root = compile(source, path, "exec", flags=flags, dont_inherit=True)
    classes = [value for value in root.co_consts if isinstance(value, types.CodeType) and value.co_name == class_name]
    if len(classes) != 1:
        raise RuntimeError(f"visibility source class is ambiguous: {class_name}")
    methods = [value for value in classes[0].co_consts if isinstance(value, types.CodeType) and value.co_name == method_name]
    if len(methods) != 1:
        raise RuntimeError(f"visibility source method is ambiguous: {class_name}.{method_name}")
    return methods[0]


def refresh_visibility_source():
    sources = visibility_method_sources()
    return (
        inspect.getsource(visibility_method_code)
        + """\nimport __future__,hashlib,json,sys,types,uuid
from observatory.runtime import Runtime
from observatory.common import atomic_json,utc
r=Runtime.active_instance
if getattr(r,'runtime_error',None) or r.sub is None:raise RuntimeError('visibility refresh requires a healthy runtime')
if r.playing or r.physics.future or r.encounter.busy or r.capture_hold or r.recorder.busy or r.recording.active or r.transition:raise RuntimeError('visibility refresh requires paused and settled physical, capture and navigation owners')
for name in ('provider_transition','reset_task','calendar_task','encounter_recovery_task'):
    task=getattr(r,name,None)
    if task is not None and not task.done():raise RuntimeError(f'visibility refresh requires ownership operation to settle: {name}')
for name in ('tour','flyover'):
    value=getattr(r,name,None);future=getattr(value,'future',None)
    if value is not None and (not future.done() if future is not None else bool(getattr(value,'running',True))):raise RuntimeError(f'visibility refresh requires navigation to settle: {name}')
pending=list(getattr(r,'capture_tasks',()))+list(getattr(r.terrain,'route_preparation_futures',()))
pending.extend(getattr(r.terrain,name) for name in ('future','coastal_future','ocean_init','ocean_future') if getattr(r.terrain,name,None) is not None)
if any(not task.done() for task in pending) or getattr(r.terrain,'ocean_request',None) or getattr(r.terrain,'ocean_apply_queue',None):raise RuntimeError('visibility refresh requires terrain, ocean and owned asynchronous work to settle')
sources="""
        + repr(sources)
        + """
def structural_code(code):
    def value(item):
        if isinstance(item,types.CodeType):return structural_code(item)
        if isinstance(item,bytes):return ['bytes',item.hex()]
        if isinstance(item,tuple):return ['tuple',[value(part) for part in item]]
        if isinstance(item,frozenset):return ['frozenset',sorted((value(part) for part in item),key=repr)]
        if isinstance(item,float):return ['float',item.hex()]
        if isinstance(item,complex):return ['complex',item.real.hex(),item.imag.hex()]
        if item is Ellipsis:return ['ellipsis']
        return [type(item).__name__,item]
    fields=('co_argcount','co_posonlyargcount','co_kwonlyargcount','co_nlocals','co_stacksize','co_flags','co_code','co_consts','co_names','co_varnames','co_freevars','co_cellvars','co_name','co_qualname','co_exceptiontable')
    return {name:value(getattr(code,name)) for name in fields}
def fingerprint(function):
    if not isinstance(function,types.FunctionType):raise RuntimeError('visibility refresh requires ordinary class-owned Python methods')
    return hashlib.sha256(json.dumps(structural_code(function.__code__),sort_keys=True,separators=(',',':')).encode()).hexdigest()
owners={name:getattr(r,name) for name in ('physics','encounter','terrain','snapshot','stage','camera_op','recorder','recording','transport','timeline','sub','actions')}
missing=object();previous=r.__dict__.get('live_visibility_refresh',missing);methods=[];identities={}
for module_name,spec in sources.items():
    module=sys.modules['observatory.'+module_name];owner=r.encounter if module_name=='encounter_runtime' else r.terrain;cls=type(owner)
    if cls is not getattr(module,spec['class_name']):raise RuntimeError(f'visibility refresh class differs from loaded module: {module_name}')
    identities[module_name]={}
    for name,fragments in spec['methods'].items():
        if name in owner.__dict__:raise RuntimeError(f'visibility refresh refuses instance-owned override: {module_name}.{name}')
        old=getattr(cls,name);candidates={}
        if not isinstance(old,types.FunctionType) or old.__defaults__ or old.__kwdefaults__ or old.__closure__:raise RuntimeError(f'visibility refresh refuses changed method binding: {module_name}.{name}')
        future_mask=0
        for feature in __future__.all_feature_names:future_mask|=getattr(__future__,feature).compiler_flag
        compiler_flags=old.__code__.co_flags&future_mask
        for version,fragment in fragments.items():
            code=visibility_method_code(fragment,spec['path'],spec['class_name'],name,flags=compiler_flags)
            candidate=types.FunctionType(code,module.__dict__,name)
            candidate.__annotations__=dict(old.__annotations__);candidate.__qualname__=code.co_qualname
            candidates[version]=candidate
        observed=fingerprint(old);expected={key:fingerprint(value) for key,value in candidates.items()}
        if observed not in expected.values():raise RuntimeError(f'visibility refresh refuses unknown loaded predecessor {module_name}.{name}: observed={observed} expected={expected}')
        identities[module_name][name]={'loaded':observed,**expected,'already_current':observed==expected['current'],'compiler_feature_flags':compiler_flags}
        methods.append((cls,name,old,candidates['current']))
worker=r.physics;provider=worker.provider;encounter=r.encounter;packet=encounter.packet;service=encounter.service;pool=encounter.pool
camera=r.camera_op.Get();vectors={name:getattr(r,name).copy() for name in ('eye','target','rotation')}
navigation={name:getattr(r,name,missing) for name in ('camera_adapter','camera_owned','focus','frame','preset','follow_enabled','transition','flyover','tour')}
recorder_state={name:getattr(r.recorder,name,missing) for name in ('writer','product','pool','attached','busy')}
terrain_state=dict(r.terrain.__dict__);terrain_contents={name:dict(value) if isinstance(value,dict) else set(value) if isinstance(value,set) else list(value) for name,value in terrain_state.items() if isinstance(value,(dict,set,list))}
subscriptions={name:getattr(r.timeline,name,missing) for name in ('subscriptions','command_subscriptions')};subscription_values={name:tuple(value) for name,value in subscriptions.items() if value is not missing}
playing=r.playing;rate=r.rate;actions=dict(r.actions)
layers=tuple(r.stage.GetLayerStack(includeSessionLayers=True));layer_hashes={layer.identifier:hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in layers}
out=r.root/'logs'/r.session/'refreshes'/uuid.uuid4().hex;out.mkdir(parents=True);retained={}
def retain(path,text):
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(text);temporary.replace(path)
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
for module_name,spec in sources.items():
    retained[module_name]={'source_file':spec['path'],**retain(out/(module_name+'.py'),spec['source']),'methods':{}}
    for name,fragments in spec['methods'].items():retained[module_name]['methods'][name]={version:retain(out/(module_name+'_'+name+'_'+version+'.py'),fragment) for version,fragment in fragments.items()}
record={'schema':'observatory-visibility-refresh-v1','utc':utc(),'status':'pending','session':r.session,'pid':r.identity()['pid'],'stage':r.stage_path,'sources':retained,'method_fingerprints':identities,'stage_layer_sha256_before':layer_hashes,'qualification':'own-prim visibility methods only; no correction of existing authored scene opinions'}
try:
    atomic_json(out/'result.json',record)
    for cls,name,old,current in methods:setattr(cls,name,current)
    if any(getattr(r,name) is not owner for name,owner in owners.items()) or worker.provider is not provider or encounter.packet is not packet or encounter.service is not service or encounter.pool is not pool:raise RuntimeError('visibility refresh changed a physical owner or packet')
    if r.camera_op.Get()!=camera or any(not (getattr(r,name)==value).all() for name,value in vectors.items()):raise RuntimeError('visibility refresh changed camera pose')
    if any(getattr(r,name,missing) is not value for name,value in navigation.items()) or r.actions!=actions:raise RuntimeError('visibility refresh changed navigation or actions')
    if any(getattr(r.recorder,name,missing) is not value for name,value in recorder_state.items()) or r.playing!=playing or r.rate!=rate:raise RuntimeError('visibility refresh changed recorder or playback')
    if set(r.terrain.__dict__)!=set(terrain_state) or any(r.terrain.__dict__[name] is not value for name,value in terrain_state.items()) or any(r.terrain.__dict__[name]!=value for name,value in terrain_contents.items()):raise RuntimeError('visibility refresh changed terrain workers, pool, material or tile state')
    if any(getattr(r.timeline,name,missing) is not value for name,value in subscriptions.items()) or any(tuple(getattr(r.timeline,name))!=value for name,value in subscription_values.items()):raise RuntimeError('visibility refresh changed timeline subscriptions')
    final_hashes={layer.identifier:hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in r.stage.GetLayerStack(includeSessionLayers=True)}
    if final_hashes!=layer_hashes:raise RuntimeError('visibility refresh modified scene layers')
    record.update(status='adopted',physical_owners_preserved=True,physical_packet_preserved=True,camera_preserved=True,recorder_preserved=True,terrain_state_preserved=True,subscriptions_preserved=True,stage_layer_sha256_after=final_hashes,scene_reopened=False,ui_rebuilt=False)
    atomic_json(out/'result.json',record)
    r.live_visibility_refresh={'receipt':str(out/'result.json'),'sha256':hashlib.sha256((out/'result.json').read_bytes()).hexdigest(),'sources':{name:value['sha256'] for name,value in retained.items()}}
    r.activity.emit('runtime.visibility_refreshed',**r.live_visibility_refresh);print(record)
except BaseException as exc:
    for cls,name,old,current in methods:setattr(cls,name,old)
    if previous is missing:r.__dict__.pop('live_visibility_refresh',None)
    else:r.live_visibility_refresh=previous
    record.update(status='rolled_back',failure={'type':type(exc).__name__,'message':str(exc)},rollback_scope='three visibility methods and refresh identity; source modules, workers and scene opinions untouched')
    try:atomic_json(out/'result.json',record)
    except Exception as cleanup:exc.add_note(f'visibility rollback receipt: {type(cleanup).__name__}: {cleanup}')
    raise
"""
    )


def refresh_inspectors_source():
    directory = Path(__file__).resolve().parents[2] / "src/observatory"
    source = directory / "inspectors.py"
    code = source.read_text()
    compile(code, str(source), "exec")
    names = ("dispatch", "inspect", "transport_status")
    tree = ast.parse((directory / "runtime.py").read_text())
    runtime = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
    methods = [node for node in runtime.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in methods} != set(names):
        raise RuntimeError("inspector prerequisite runtime methods are incomplete")
    fragment = ast.unparse(ast.Module(body=[ast.ClassDef(name="Runtime", bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[]))
    tree = ast.parse((directory / "transport.py").read_text())
    timeline = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "KitTimeline")
    methods = [node for node in timeline.body if isinstance(node, ast.FunctionDef) and node.name == "toolbar_command"]
    if len(methods) != 1:
        raise RuntimeError("inspector prerequisite toolbar method is unavailable")
    toolbar = ast.unparse(ast.Module(body=[ast.ClassDef(name="KitTimeline", bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[]))
    director = (directory / "director.py").read_text()
    compile(director, str(directory / "director.py"), "exec")
    return (
        """import hashlib,sys,types,uuid
from observatory.runtime import Runtime
from observatory.common import atomic_json,utc
r=Runtime.active_instance
if getattr(r,'runtime_error',None) or r.sub is None:raise RuntimeError('inspector refresh requires a healthy runtime')
if r.playing or r.physics.future or r.encounter.busy or r.capture_hold or r.recorder.busy or r.recording.active or r.transition:raise RuntimeError('inspector refresh requires paused and settled physics, capture and navigation')
pending=[task for task in tuple(getattr(r,'capture_tasks',())) if not task.done()]
if pending:raise RuntimeError('inspector refresh requires owned asynchronous tool and capture tasks to settle')
for name in ('provider_transition','reset_task','calendar_task','encounter_recovery_task'):
    task=getattr(r,name,None)
    if task is not None and not task.done():raise RuntimeError(f'inspector refresh requires ownership operation to settle: {name}')
for name in ('tour','flyover'):
    value=getattr(r,name,None);future=getattr(value,'future',None)
    if value is not None and (not future.done() if future is not None else bool(getattr(value,'running',True))):raise RuntimeError(f'inspector refresh requires navigation to settle: {name}')
code="""
        + repr(code)
        + """
source_file="""
        + repr(str(source))
        + """
fragment="""
        + repr(fragment)
        + """
toolbar="""
        + repr(toolbar)
        + """
director="""
        + repr(director)
        + """
names="""
        + repr(names)
        + """
key='observatory.inspectors';package=sys.modules['observatory'];missing=object()
module=sys.modules.get(key);saved=None if module is None else dict(module.__dict__);package_value=package.__dict__.get('inspectors',missing)
previous=r.__dict__.get('live_inspectors_refresh',missing)
RuntimeClass=type(r);TimelineClass=type(r.timeline)
if 'toolbar_command' in r.timeline.__dict__:raise RuntimeError('inspector prerequisite refresh requires the class-owned toolbar callback')
saved_methods={name:getattr(RuntimeClass,name) for name in names};saved_toolbar=TimelineClass.toolbar_command
director_module=sys.modules['observatory.director'];saved_director=dict(director_module.__dict__)
previous_context=r.__dict__.get('director_last_context',missing)
subscriptions={name:getattr(r.timeline,name,missing) for name in ('subscriptions','command_subscriptions')}
subscription_values={name:tuple(value) for name,value in subscriptions.items() if value is not missing}
owners={name:getattr(r,name) for name in ('physics','encounter','snapshot','stage','recorder','recording','transport','timeline','sub','actions','tool_windows','terrain','camera_op')}
worker=r.physics;provider=worker.provider;encounter=r.encounter;packet=encounter.packet;service=encounter.service;pool=encounter.pool
camera=r.camera_op.Get();vectors={name:getattr(r,name).copy() for name in ('eye','target','rotation')}
actions=dict(r.actions);windows=dict(r.tool_windows);playing=r.playing;rate=r.rate
navigation={name:getattr(r,name,missing) for name in ('camera_adapter','camera_owned','focus','frame','preset','follow_enabled','transition','flyover','tour')}
recorder_state={name:getattr(r.recorder,name,missing) for name in ('writer','product','pool','attached','busy')}
layers=(r.stage.GetRootLayer(),r.stage.GetSessionLayer());layer_hashes=[hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in layers]
out=r.root/'logs'/r.session/'refreshes'/uuid.uuid4().hex;out.mkdir(parents=True);retained=out/'inspectors.py';retained.write_text(code)
retained_methods={}
for label,payload in (('runtime_fragment',fragment),('toolbar_fragment',toolbar),('director',director)):
    target=out/(label+'.py');target.write_text(payload);retained_methods[label]={'path':str(target),'sha256':hashlib.sha256(payload.encode()).hexdigest()}
record={'schema':'observatory-inspectors-refresh-v1','utc':utc(),'status':'pending','session':r.session,'pid':r.identity()['pid'],'stage':r.stage_path,'source_file':source_file,'retained_source':str(retained),'source_sha256':hashlib.sha256(code.encode()).hexdigest(),'stage_layer_sha256_before':layer_hashes,'prerequisite_sources':retained_methods,'runtime_methods':list(names)}
try:
    atomic_json(out/'result.json',record)
    if module is None:module=types.ModuleType(key);sys.modules[key]=module
    module.__package__='observatory';module.__file__=source_file;setattr(package,'inspectors',module)
    exec(compile(code,str(retained),'exec'),module.__dict__)
    namespace=dict(sys.modules['observatory.runtime'].__dict__);namespace['__package__']='observatory'
    exec(compile(fragment,str(out/'runtime_fragment.py'),'exec'),namespace);candidate=namespace['Runtime'];namespace['Runtime']=RuntimeClass
    timeline_namespace=dict(sys.modules['observatory.transport'].__dict__);timeline_namespace['__package__']='observatory'
    exec(compile(toolbar,str(out/'toolbar_fragment.py'),'exec'),timeline_namespace)
    for name in names:setattr(RuntimeClass,name,getattr(candidate,name))
    TimelineClass.toolbar_command=timeline_namespace['KitTimeline'].toolbar_command
    exec(compile(director,str(out/'director.py'),'exec'),director_module.__dict__)
    r.actions['inspect']=r.inspect;r.director_last_context=None
    if any(getattr(r,name) is not owner for name,owner in owners.items()) or worker.provider is not provider or encounter.packet is not packet or encounter.service is not service or encounter.pool is not pool:raise RuntimeError('inspector refresh changed a runtime or physical owner')
    if r.camera_op.Get()!=camera or any(not (getattr(r,name)==value).all() for name,value in vectors.items()):raise RuntimeError('inspector refresh changed the camera pose')
    expected_actions={**actions,'inspect':r.inspect}
    if r.actions!=expected_actions or r.tool_windows!=windows or any(getattr(r,name,missing) is not value for name,value in navigation.items()):raise RuntimeError('inspector refresh changed actions, tool windows or navigation')
    if any(getattr(r.recorder,name,missing) is not value for name,value in recorder_state.items()) or r.playing!=playing or r.rate!=rate:raise RuntimeError('inspector refresh changed recording or playback ownership')
    if any(getattr(r.timeline,name,missing) is not value for name,value in subscriptions.items()) or any(tuple(getattr(r.timeline,name))!=values for name,values in subscription_values.items()):raise RuntimeError('inspector prerequisite refresh changed retained toolbar subscriptions')
    final_hashes=[hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in layers]
    if final_hashes!=layer_hashes:raise RuntimeError('inspector refresh modified scene layers')
    record.update(status='adopted',physical_owners_preserved=True,physical_packet_preserved=True,camera_preserved=True,recorder_preserved=True,update_subscription_preserved=True,scene_reopened=False,ui_rebuilt=False,inspector_action_invoked=False,toolbar_subscriptions_preserved=True,stage_layer_sha256_after=final_hashes)
    atomic_json(out/'result.json',record)
    r.live_inspectors_refresh={'receipt':str(out/'result.json'),'sha256':hashlib.sha256((out/'result.json').read_bytes()).hexdigest(),'source_sha256':record['source_sha256']}
    r.activity.emit('runtime.inspectors_refreshed',**r.live_inspectors_refresh);print(record)
except BaseException as exc:
    if saved is None:sys.modules.pop(key,None)
    else:module.__dict__.clear();module.__dict__.update(saved);sys.modules[key]=module
    if package_value is missing:package.__dict__.pop('inspectors',None)
    else:setattr(package,'inspectors',package_value)
    for name,method in saved_methods.items():setattr(RuntimeClass,name,method)
    TimelineClass.toolbar_command=saved_toolbar
    director_module.__dict__.clear();director_module.__dict__.update(saved_director)
    r.actions.clear();r.actions.update(actions)
    if previous_context is missing:r.__dict__.pop('director_last_context',None)
    else:r.director_last_context=previous_context
    if previous is missing:r.__dict__.pop('live_inspectors_refresh',None)
    else:r.live_inspectors_refresh=previous
    record.update(status='rolled_back',failure={'type':type(exc).__name__,'message':str(exc)},rollback_scope='inspector and Director modules, Runtime prerequisites, retained toolbar method, action binding, context cache and refresh identity; no tool action or UI rebuild')
    try:atomic_json(out/'result.json',record)
    except Exception as cleanup:exc.add_note(f'inspector rollback receipt: {type(cleanup).__name__}: {cleanup}')
    raise
"""
    )


def refresh_route_reporting_source():
    source = Path(__file__).resolve().parents[2] / "src/observatory/surface_route.py"
    code = source.read_text()
    compile(code, str(source), "exec")
    return (
        """import hashlib,sys,uuid
from observatory.runtime import Runtime
from observatory.common import atomic_json,utc
r=Runtime.active_instance
def navigation_active(value):
    if value is None:return False
    future=getattr(value,'future',None)
    return not future.done() if future is not None else bool(getattr(value,'running',True))
if getattr(r,'runtime_error',None) or r.sub is None:raise RuntimeError('route reporting refresh requires a healthy runtime')
if r.transition or navigation_active(r.flyover) or navigation_active(r.tour):raise RuntimeError('route reporting refresh requires settled navigation and flyovers')
if r.capture_hold or r.recorder.busy or r.recording.active:raise RuntimeError('route reporting refresh requires settled scientific capture')
pending=[index for index,future in enumerate(tuple(getattr(r.terrain,'route_preparation_futures',()))) if not future.done()]
if pending:raise RuntimeError(f'route reporting refresh requires route preparation workers to settle: {pending}')
for name in ('provider_transition','reset_task','calendar_task','encounter_recovery_task'):
    future=getattr(r,name,None)
    if future is not None and not future.done():raise RuntimeError(f'route reporting refresh requires ownership operation to settle: {name}')
code="""
        + repr(code)
        + """
source_file="""
        + repr(str(source))
        + """
module=sys.modules['observatory.surface_route'];flyover=sys.modules['observatory.flyover'];saved=dict(module.__dict__)
aliases={name:getattr(flyover,name) for name in ('SurfaceRoute','prepare_route')};missing=object();previous=r.__dict__.get('live_route_reporting_refresh',missing)
physical=r.snapshot;worker=r.physics;provider=worker.provider;encounter=r.encounter;packet=encounter.packet;service=encounter.service;pool=encounter.pool
camera=r.camera_op.Get();camera_owner=r.camera_op;camera_vectors={name:getattr(r,name).copy() for name in ('eye','target','rotation')}
navigation={name:getattr(r,name,missing) for name in ('camera_adapter','camera_owned','focus','frame','preset','follow_enabled','transition','flyover','tour')}
owners={name:getattr(r,name) for name in ('terrain','recorder','recording','transport','timeline','sub','actions')}
recorder_state={name:getattr(r.recorder,name,missing) for name in ('writer','product','pool','attached','busy')}
terrain_state={name:getattr(r.terrain,name,missing) for name in ('pool','factory','route_preparation_futures')}
playing=r.playing;rate=r.rate
layers=(r.stage.GetRootLayer(),r.stage.GetSessionLayer());layer_hashes=[hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in layers]
out=r.root/'logs'/r.session/'refreshes'/uuid.uuid4().hex;out.mkdir(parents=True);retained=out/'surface_route.py';retained.write_text(code)
record={'schema':'observatory-route-reporting-refresh-v1','utc':utc(),'session':r.session,'pid':r.identity()['pid'],'stage':r.stage_path,'status':'pending','source_file':source_file,'retained_source':str(retained),'source_sha256':hashlib.sha256(code.encode()).hexdigest(),'aliases':list(aliases),'initial_physical_et':float(physical['et']),'initial_encounter_et':float(packet['et']) if packet else None,'playing':playing,'requested_rate_s_s':rate,'stage_layer_sha256_before':layer_hashes}
atomic_json(out/'result.json',record)
try:
    module.__file__=source_file;exec(compile(code,str(retained),'exec'),module.__dict__)
    for name in aliases:setattr(flyover,name,getattr(module,name))
    if r.snapshot is not physical or r.physics is not worker or worker.provider is not provider or r.encounter is not encounter or encounter.packet is not packet or encounter.service is not service or encounter.pool is not pool:raise RuntimeError('route reporting refresh changed a physical owner or packet')
    if r.camera_op is not camera_owner or r.camera_op.Get()!=camera or any(not (getattr(r,name)==value).all() for name,value in camera_vectors.items()):raise RuntimeError('route reporting refresh changed the camera pose')
    if any(getattr(r,name,missing) is not value for name,value in navigation.items()):raise RuntimeError('route reporting refresh changed navigation ownership or settings')
    if any(getattr(r,name) is not value for name,value in owners.items()):raise RuntimeError('route reporting refresh changed a runtime owner')
    if any(getattr(r.recorder,name,missing) is not value for name,value in recorder_state.items()) or any(getattr(r.terrain,name,missing) is not value for name,value in terrain_state.items()):raise RuntimeError('route reporting refresh changed recorder or terrain ownership')
    if r.playing!=playing or r.rate!=rate:raise RuntimeError('route reporting refresh changed physical playback intent')
    final_hashes=[hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in layers]
    if final_hashes!=layer_hashes:raise RuntimeError('route reporting refresh modified scene layers')
    record.update(status='adopted',physical_packet_preserved=True,physical_owners_preserved=True,camera_preserved=True,recorder_preserved=True,terrain_pool_preserved=True,scene_reopened=False,ui_rebuilt=False,stage_layer_sha256_after=final_hashes)
    atomic_json(out/'result.json',record)
    r.live_route_reporting_refresh={'receipt':str(out/'result.json'),'sha256':hashlib.sha256((out/'result.json').read_bytes()).hexdigest(),'source_sha256':record['source_sha256']}
    r.activity.emit('runtime.route_reporting_refreshed',**r.live_route_reporting_refresh);print(record)
except BaseException as exc:
    module.__dict__.clear();module.__dict__.update(saved)
    for name,value in aliases.items():setattr(flyover,name,value)
    if previous is missing:r.__dict__.pop('live_route_reporting_refresh',None)
    else:r.live_route_reporting_refresh=previous
    record.update(status='rolled_back',rollback_scope='route module, flyover aliases and refresh identity',failure=f'{type(exc).__name__}: {exc}')
    atomic_json(out/'result.json',record);raise
"""
    )


def refresh_annotations_source():
    source = Path(__file__).resolve().parents[2] / "src/observatory"
    sources = {name: (source / (name + ".py")).read_text() for name in ("orbit_context", "overlay")}
    return (
        """import hashlib,sys,uuid
from observatory.runtime import Runtime
from observatory.common import atomic_json,utc
r=Runtime.active_instance
if r.playing or r.physics.future or r.encounter.busy or r.capture_hold or r.recorder.busy or r.transition:raise RuntimeError('annotation refresh requires paused and settled physical state, camera and recorder')
sources="""
        + repr(sources)
        + """
out=r.root/'logs'/r.session/'refreshes'/uuid.uuid4().hex;out.mkdir(parents=True)
saved={name:dict(sys.modules['observatory.'+name].__dict__) for name in sources}
previous_class=r.overlay.__class__;previous_state=dict(r.overlay.__dict__)
for key in ('labels','leaders','lines'):previous_state[key]=list(getattr(r.overlay,key))
previous_state['coordinate_cache']=dict(r.overlay.coordinate_cache)
missing=object();previous_identity=getattr(r,'live_annotations_refresh',missing)
physical=r.snapshot;packet=r.encounter.packet;worker=r.physics;service=r.encounter.service;camera=r.camera_op.Get()
record={'utc':utc(),'status':'pending','session':r.session,'pid':r.identity()['pid'],'stage':r.stage_path,'sources':{name:hashlib.sha256(code.encode()).hexdigest() for name,code in sources.items()}}
try:
    for name,code in sources.items():
        path=out/(name+'.py');path.write_text(code)
        module=sys.modules['observatory.'+name];module.__file__=str(path);exec(compile(code,str(path),'exec'),module.__dict__)
    r.overlay.__class__=sys.modules['observatory.overlay'].Overlay
    r.overlay.initialize_contexts();r.overlay.last=0.;r.overlay.update()
    if r.snapshot is not physical or r.encounter.packet is not packet or r.physics is not worker or r.encounter.service is not service or r.camera_op.Get()!=camera:raise RuntimeError('annotation refresh changed physical owners, state or camera')
    record.update(status='adopted',physical_packet_preserved=True,camera_preserved=True,scene_reopened=False,state=r.overlay.state(),qualification='annotation history retains available accepted packets; full prior solver receipts remain separate')
    atomic_json(out/'result.json',record);r.live_annotations_refresh={'receipt':str(out/'result.json'),'sha256':hashlib.sha256((out/'result.json').read_bytes()).hexdigest(),'sources':record['sources']}
    r.activity.emit('runtime.annotations_refreshed',**r.live_annotations_refresh);print(record)
except BaseException as exc:
    cleanup_errors=[]
    additions=[transform for transform,label in r.overlay.labels[len(previous_state['labels']):]]+r.overlay.leaders[len(previous_state['leaders']):]+r.overlay.lines[len(previous_state['lines']):]
    for widget in additions:
        try:widget.visible=False
        except Exception as cleanup_error:cleanup_errors.append(f'{type(cleanup_error).__name__}: {cleanup_error}')
    for name,values in saved.items():module=sys.modules['observatory.'+name];module.__dict__.clear();module.__dict__.update(values)
    r.overlay.__class__=previous_class;r.overlay.__dict__.clear();r.overlay.__dict__.update(previous_state)
    if previous_identity is missing:r.__dict__.pop('live_annotations_refresh',None)
    else:r.live_annotations_refresh=previous_identity
    try:r.overlay.last=0.;r.overlay.last_projection=None;r.overlay.update()
    except Exception as cleanup_error:cleanup_errors.append(f'{type(cleanup_error).__name__}: {cleanup_error}')
    record.update(status='rolled_back',failure={'type':type(exc).__name__,'message':str(exc)},rollback_errors=cleanup_errors)
    try:atomic_json(out/'result.json',record)
    except Exception as cleanup_error:cleanup_errors.append(f'rollback receipt: {type(cleanup_error).__name__}: {cleanup_error}')
    for message in cleanup_errors:exc.add_note(f'annotation rollback: {message}')
    raise
"""
    )


def refresh_integrity_source():
    source = Path(__file__).resolve().parents[2] / "src/observatory"
    methods = {
        "runtime": (
            "Runtime",
            (
                "play",
                "step",
                "navigation_tool",
                "inspector_geometry",
                "repair_camera_calibration",
                "operator_model_ready",
                "write_camera",
                "state",
                "refresh_activity_display",
                "identity",
            ),
        ),
        "encounter_runtime": ("EncounterRuntime", ("_compose", "verify_geometry", "restore_geometry")),
        "recorder": ("ScientificRecorder", ("bind_camera", "capture")),
        "transport": ("KitTimeline", ("sync",)),
    }
    fragments = {}
    for name, (class_name, names) in methods.items():
        tree = ast.parse((source / (name + ".py")).read_text())
        node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == class_name)
        node.body = [item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in names]
        if {item.name for item in node.body} != set(names):
            raise ValueError(f"incomplete integrity refresh: {name}")
        fragments[name] = ast.unparse(ast.Module(body=[node], type_ignores=[]))
    sources = {name: (source / (name + ".py")).read_text() for name in ("capture_status", "capture_contract", "semantic_lifecycle", "veritas_asset", "presentation", "director")}
    return (
        """import copy,hashlib,inspect,sys,types,uuid
from observatory.runtime import Runtime
from observatory.common import atomic_json,utc
r=Runtime.active_instance
if r.playing or r.physics.future or r.encounter.busy or r.capture_hold or r.recorder.busy or r.recording.active:raise RuntimeError('integrity refresh requires paused and settled world, inspector and recorder')
recorder_module=sys.modules['observatory.recorder']
required_recorder_fields=('output_workers','output_pool','semantic_refresh')
if any(not hasattr(r.recorder,name) for name in required_recorder_fields):raise RuntimeError('integrity refresh requires a fresh native session: the retained recorder predates the GPU capture lifecycle')
try:inspect.signature(recorder_module.persist).bind(None,None,None,None,None)
except (TypeError,ValueError) as exc:raise RuntimeError('integrity refresh requires a fresh native session: the retained persistence signature predates the GPU capture lifecycle') from exc
methods="""
        + repr(methods)
        + """
fragments="""
        + repr(fragments)
        + """
sources="""
        + repr(sources)
        + """
out=r.root/'logs'/r.session/'refreshes'/uuid.uuid4().hex;out.mkdir(parents=True)
package=sys.modules['observatory'];missing=object()
saved_modules={name:(sys.modules.get('observatory.'+name),dict(sys.modules['observatory.'+name].__dict__) if 'observatory.'+name in sys.modules else None) for name in sources}
saved_package={name:getattr(package,name,missing) for name in sources}
previous_checks=r.__dict__.get('mounted_camera_checks',missing);check_values=copy.deepcopy(previous_checks) if previous_checks is not missing else None
subscription=getattr(r,'sub',missing);timeline=getattr(r,'timeline',missing);transport=getattr(r,'transport',missing)
saved_methods={};saved_actions=dict(r.actions);physical=r.snapshot;packet=r.encounter.packet;worker=r.physics;service=r.encounter.service;camera=r.camera_op.Get()
recorder_owner=r.recorder;recorder_state=dict(recorder_owner.__dict__)
recorder_owners={name:getattr(recorder_owner,name,None) for name in ('writer','product','pool','output_pool','output_workers','semantic_refresh','attached','busy')}
capture_imports=('camera_sample','configuration','require_same','validate_payload_camera','validate_payload_labels')
capture_consumers={'recorder':capture_imports,'recording_sequence':('accepted_inspector','camera_sample','configuration','require_same')}
saved_imports={name:(sys.modules['observatory.'+name],{key:sys.modules['observatory.'+name].__dict__.get(key) for key in keys}) for name,keys in capture_consumers.items() if 'observatory.'+name in sys.modules}
saved_refresh_labels=recorder_module.__dict__.get('refresh_labels',missing)
previous_identity=getattr(r,'live_integrity_refresh',None)
record={'utc':utc(),'status':'pending','session':r.session,'pid':r.identity()['pid'],'stage':r.stage_path}
try:
    for name,code in sources.items():
        path=out/(name+'.py');path.write_text(code)
        key='observatory.'+name;module=sys.modules.get(key)
        if module is None:module=types.ModuleType(key);sys.modules[key]=module
        module.__package__='observatory';module.__file__=str(path);setattr(package,name,module)
        exec(compile(code,str(path),'exec'),module.__dict__)
    for module,values in saved_imports.values():
        for name in values:setattr(module,name,getattr(sys.modules['observatory.capture_contract'],name))
    recorder_module.refresh_labels=sys.modules['observatory.semantic_lifecycle'].refresh_labels
    initialized_fields=[]
    if not hasattr(recorder_owner,'camera_calibration_preparation'):recorder_owner.camera_calibration_preparation=None;initialized_fields.append('camera_calibration_preparation')
    for name,(class_name,names) in methods.items():
        module=sys.modules['observatory.'+name];owner=getattr(module,class_name);saved_methods[name]=(owner,{key:getattr(owner,key,None) for key in names})
        path=out/(name+'.py');path.write_text(fragments[name]);namespace=dict(module.__dict__);namespace['__file__']=str(path)
        exec(compile(fragments[name],str(path),'exec'),namespace);candidate=namespace[class_name];namespace[class_name]=owner
        for key in names:setattr(owner,key,getattr(candidate,key))
    r.actions.update(play=r.play,step=r.step,navigation_tool=r.navigation_tool,inspector_geometry=r.inspector_geometry,camera_calibration=r.repair_camera_calibration)
    r.make_ui()
    r.refresh_activity_display()
    if r.snapshot is not physical or r.encounter.packet is not packet or r.physics is not worker or r.encounter.service is not service or r.camera_op.Get()!=camera:raise RuntimeError('integrity refresh changed physical owners, state or camera')
    if r.recorder is not recorder_owner or any(getattr(recorder_owner,name,None) is not value for name,value in recorder_owners.items()):raise RuntimeError('integrity refresh changed the persistent recorder, writer, product, pool or ownership state')
    if any(getattr(r,name,missing) is not value for name,value in (('sub',subscription),('timeline',timeline),('transport',transport))):raise RuntimeError('integrity refresh changed transport or the bound update subscription')
    if r.__dict__.get('mounted_camera_checks',missing) is not previous_checks or (previous_checks is not missing and previous_checks!=check_values):raise RuntimeError('integrity refresh changed retained camera checks')
    record.update(status='adopted',sources={name:hashlib.sha256(code.encode()).hexdigest() for name,code in {**sources,**fragments}.items()},methods=methods,capture_contract_imports=list(capture_imports),capture_contract_consumers={name:list(values) for name,(module,values) in saved_imports.items()},initialized_recorder_fields=initialized_fields,physical_packet_preserved=True,camera_preserved=True,recorder_preserved=True,render_product_preserved=True,writer_preserved=True,writer_pool_preserved=True,camera_calibration_repaired=False,camera_checks_preserved=True,update_subscription_preserved=True,scene_reopened=False)
    atomic_json(out/'result.json',record);r.live_integrity_refresh={'receipt':str(out/'result.json'),'sha256':hashlib.sha256((out/'result.json').read_bytes()).hexdigest(),'sources':record['sources'],'methods':methods}
    r.activity.emit('runtime.integrity_refreshed',**r.live_integrity_refresh);print(record)
except BaseException as exc:
    for name,(module,values) in saved_modules.items():
        key='observatory.'+name
        if module is None:sys.modules.pop(key,None)
        else:sys.modules[key]=module;module.__dict__.clear();module.__dict__.update(values)
        if saved_package[name] is missing:package.__dict__.pop(name,None)
        else:setattr(package,name,saved_package[name])
    for owner,values in saved_methods.values():
        for key,value in values.items():
            if value is None:delattr(owner,key)
            else:setattr(owner,key,value)
    for module,values in saved_imports.values():
        for name,value in values.items():
            if value is None:module.__dict__.pop(name,None)
            else:setattr(module,name,value)
    if saved_refresh_labels is missing:recorder_module.__dict__.pop('refresh_labels',None)
    else:recorder_module.refresh_labels=saved_refresh_labels
    r.recorder=recorder_owner;recorder_owner.__dict__.clear();recorder_owner.__dict__.update(recorder_state)
    if previous_checks is missing:r.__dict__.pop('mounted_camera_checks',None)
    else:previous_checks.clear();previous_checks.update(check_values);r.mounted_camera_checks=previous_checks
    for name,value in (('sub',subscription),('timeline',timeline),('transport',transport)):
        if value is missing:r.__dict__.pop(name,None)
        else:setattr(r,name,value)
    r.actions=saved_actions;r.live_integrity_refresh=previous_identity
    record.update(status='rolled_back',failure={'type':type(exc).__name__,'message':str(exc)})
    try:atomic_json(out/'result.json',record)
    except Exception as cleanup:exc.add_note(f'integrity rollback receipt: {type(cleanup).__name__}: {cleanup}')
    try:r.make_ui()
    except Exception as cleanup:exc.add_note(f'integrity rollback UI: {type(cleanup).__name__}: {cleanup}')
    if hasattr(r,'refresh_activity_display'):
        try:r.refresh_activity_display()
        except Exception as cleanup:exc.add_note(f'integrity rollback telemetry: {type(cleanup).__name__}: {cleanup}')
    raise
"""
    )


def refresh_controls_source():
    source = Path(__file__).resolve().parents[2] / "src/observatory"
    names = ("set_encounter", "identity")
    tree = ast.parse((source / "runtime.py").read_text())
    runtime = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
    methods = [node for node in runtime.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in methods} != set(names):
        raise RuntimeError("control refresh source methods are incomplete")
    fragment = ast.unparse(ast.Module(body=[ast.ClassDef(name="Runtime", bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[]))
    encounter_names = ("initialize_missing_fields", "_restore_selection", "_validated_selection", "_save_selection", "initialize", "state")
    encounter_tree = ast.parse((source / "encounter_runtime.py").read_text())
    encounter_class = next(node for node in encounter_tree.body if isinstance(node, ast.ClassDef) and node.name == "EncounterRuntime")
    encounter_methods = [node for node in encounter_class.body if isinstance(node, ast.FunctionDef) and node.name in encounter_names]
    if {node.name for node in encounter_methods} != set(encounter_names):
        raise RuntimeError("encounter control refresh source methods are incomplete")
    encounter_fragment = ast.unparse(
        ast.Module(body=[ast.ClassDef(name="EncounterRuntime", bases=[], keywords=[], body=encounter_methods, decorator_list=[])], type_ignores=[])
    )
    director = (source / "director.py").read_text()
    presentation = (source / "presentation.py").read_text()
    compile(director, str(source / "director.py"), "exec")
    compile(presentation, str(source / "presentation.py"), "exec")
    return (
        """import hashlib,sys
from observatory.runtime import Runtime
from observatory.common import atomic_json,utc
r=Runtime.active_instance
if r.playing or r.physics.future or r.encounter.busy or r.capture_hold:raise RuntimeError('control refresh requires paused playback and the current capture and encounter operations to settle')
fragment="""
        + repr(fragment)
        + """
encounter_fragment="""
        + repr(encounter_fragment)
        + """
encounter_names="""
        + repr(encounter_names)
        + """
director="""
        + repr(director)
        + """
presentation="""
        + repr(presentation)
        + """
names="""
        + repr(names)
        + """
directory="""
        + repr(str(source))
        + """
module=sys.modules['observatory.director'];saved_module=dict(module.__dict__)
presentation_module=sys.modules['observatory.presentation'];saved_presentation=dict(presentation_module.__dict__)
saved_methods={name:getattr(Runtime,name) for name in names};saved_action=r.actions['encounter'];saved_identity=getattr(r,'live_controls_refresh',None)
encounter=r.encounter;EncounterRuntime=type(encounter)
saved_encounter_methods={name:EncounterRuntime.__dict__.get(name) for name in encounter_names}
selection_fields=('selection','selection_error','selection_record');saved_selection={name:getattr(encounter,name) for name in selection_fields if hasattr(encounter,name)}
physical=r.snapshot;packet=encounter.packet;service=encounter.service;pool=encounter.pool;worker=r.physics;camera=r.eye.copy();target=r.target.copy();state_before=r.state()
try:
    namespace=dict(sys.modules['observatory.runtime'].__dict__)
    exec(compile(fragment,directory+'/runtime.py','exec'),namespace)
    candidate=namespace['Runtime'];namespace['Runtime']=Runtime
    encounter_namespace=dict(sys.modules['observatory.encounter_runtime'].__dict__)
    exec(compile(encounter_fragment,directory+'/encounter_runtime.py','exec'),encounter_namespace)
    encounter_candidate=encounter_namespace['EncounterRuntime'];encounter_namespace['EncounterRuntime']=EncounterRuntime
    exec(compile(presentation,directory+'/presentation.py','exec'),presentation_module.__dict__)
    exec(compile(director,directory+'/director.py','exec'),module.__dict__)
    for name in names:setattr(Runtime,name,getattr(candidate,name))
    for name in encounter_names:setattr(EncounterRuntime,name,encounter_candidate.__dict__[name])
    encounter.initialize_missing_fields()
    r.actions['encounter']=r.set_encounter;r.director_last_context=None;r.make_ui()
    if r.snapshot is not physical or r.encounter is not encounter or encounter.packet is not packet or encounter.service is not service or encounter.pool is not pool or r.physics is not worker or not (r.eye==camera).all() or not (r.target==target).all():raise RuntimeError('control refresh changed physical state or navigation')
    record={'utc':utc(),'session':r.session,'pid':r.identity()['pid'],'stage':r.stage_path,'modules':{'director':hashlib.sha256(director.encode()).hexdigest(),'presentation':hashlib.sha256(presentation.encode()).hexdigest()},'runtime_methods':list(names),'runtime_fragment_sha256':hashlib.sha256(fragment.encode()).hexdigest(),'encounter_methods':list(encounter_names),'encounter_fragment_sha256':hashlib.sha256(encounter_fragment.encode()).hexdigest(),'before':state_before,'after':r.state(),'physical_packet_preserved':True,'camera_preserved':True,'scene_reopened':False}
    path=r.root/'logs'/r.session/'refreshes'/(hashlib.sha256(str(record).encode()).hexdigest()+'.json');atomic_json(path,record)
    r.live_controls_refresh={'receipt':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'modules':record['modules'],'runtime_methods':list(names),'runtime_fragment_sha256':record['runtime_fragment_sha256'],'encounter_methods':list(encounter_names),'encounter_fragment_sha256':record['encounter_fragment_sha256']}
    r.activity.emit('runtime.controls_refreshed',**r.live_controls_refresh);print(r.live_controls_refresh)
except BaseException:
    module.__dict__.clear();module.__dict__.update(saved_module)
    presentation_module.__dict__.clear();presentation_module.__dict__.update(saved_presentation)
    for name,method in saved_methods.items():setattr(Runtime,name,method)
    for name,method in saved_encounter_methods.items():
        if method is None and name in EncounterRuntime.__dict__:delattr(EncounterRuntime,name)
        elif method is not None:setattr(EncounterRuntime,name,method)
    for name in selection_fields:
        if name in saved_selection:setattr(encounter,name,saved_selection[name])
        elif hasattr(encounter,name):delattr(encounter,name)
    r.actions['encounter']=saved_action;r.live_controls_refresh=saved_identity;r.director_last_context=None;r.make_ui()
    raise
"""
    )


def refresh_live_views_source():
    source = Path(__file__).resolve().parents[2] / "src/observatory"
    names = ("set_preset", "apply_snapshot")
    tree = ast.parse((source / "runtime.py").read_text())
    runtime = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
    methods = [node for node in runtime.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in methods} != set(names):
        raise RuntimeError("live view refresh source methods are incomplete")
    fragment = ast.unparse(ast.Module(body=[ast.ClassDef(name="Runtime", bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[]))
    sources = {name: (source / (name + ".py")).read_text() for name in ("telescope_views", "director", "tour")}
    for name, code in sources.items():
        compile(code, str(source / (name + ".py")), "exec")
    return (
        """import hashlib,sys,uuid
import numpy as np
from observatory.runtime import Runtime
from observatory.common import atomic_json,utc
r=Runtime.active_instance
if r.runtime_error or r.sub is None:raise RuntimeError('live view refresh requires healthy runtime updates')
if r.transition or r.flyover or r.tour or r.capture_hold or r.recorder.busy or r.recording.active:raise RuntimeError('live view refresh requires idle navigation and recording')
if any(getattr(r,name,None) is not None and not getattr(r,name).done() for name in ('calendar_task','provider_transition','reset_task','encounter_recovery_task')):raise RuntimeError('live view refresh requires settled lifecycle operations')
r.camera_adapter.export_state()
sources="""
        + repr(sources)
        + """
fragment="""
        + repr(fragment)
        + """
names="""
        + repr(names)
        + """
source_directory="""
        + repr(str(source))
        + """
saved_modules={name:dict(sys.modules['observatory.'+name].__dict__) for name in sources if 'observatory.'+name in sys.modules}
if not {'telescope_views','director'}<=set(saved_modules):raise RuntimeError('live view refresh requires initialized telescope views and Director')
saved_methods={name:getattr(Runtime,name) for name in names};saved_actions=dict(r.actions)
missing=object();previous_refresh=r.__dict__.get('live_navigation_refresh',missing)
owners={name:getattr(r,name) for name in ('physics','snapshot','encounter','recorder','recording','terrain','camera_adapter','timeline','transport','sub')}
packet=r.encounter.packet;service=r.encounter.service;pool=r.encounter.pool;future=r.physics.future
camera=r.camera_op.Get();eye=r.eye.copy();target=r.target.copy();rotation=r.rotation.copy();playing=r.playing;rate=r.rate
view_state={name:getattr(r,name) for name in ('focus','preset','frame','camera_owned','follow_enabled')}
layers=(r.stage.GetRootLayer(),r.stage.GetSessionLayer());layer_hashes=[hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in layers]
out=r.root/'logs'/r.session/'refreshes'/uuid.uuid4().hex;out.mkdir(parents=True)
for name,code in sources.items():(out/(name+'.py')).write_text(code)
(out/'runtime_fragment.py').write_text(fragment)
record={'utc':utc(),'status':'pending','session':r.session,'pid':r.identity()['pid'],'stage':r.stage_path,'mode':'live telescope views','sources':{name:hashlib.sha256(code.encode()).hexdigest() for name,code in sources.items()},'loaded_modules':list(saved_modules),'runtime_methods':list(names),'runtime_fragment_sha256':hashlib.sha256(fragment.encode()).hexdigest(),'source_directory':source_directory,'playing_before':playing,'rate_before':rate,'stage_layer_sha256_before':layer_hashes,'window_actions':[]}
atomic_json(out/'result.json',record)
try:
    namespace=dict(sys.modules['observatory.runtime'].__dict__)
    exec(compile(fragment,str(out/'runtime_fragment.py'),'exec'),namespace)
    candidate=namespace['Runtime'];namespace['Runtime']=Runtime
    for name in saved_modules:exec(compile(sources[name],str(out/(name+'.py')),'exec'),sys.modules['observatory.'+name].__dict__)
    for name in names:setattr(Runtime,name,getattr(candidate,name))
    r.actions['preset']=r.set_preset;r.make_ui()
    if any(getattr(r,name) is not value for name,value in owners.items()) or r.encounter.packet is not packet or r.encounter.service is not service or r.encounter.pool is not pool or r.physics.future is not future:raise RuntimeError('live view refresh changed a physical or recording owner or packet')
    if r.playing!=playing or r.rate!=rate:raise RuntimeError('live view refresh changed playback')
    if any(getattr(r,name)!=value for name,value in view_state.items()) or r.camera_op.Get()!=camera or not all(np.array_equal(a,b) for a,b in ((r.eye,eye),(r.target,target),(r.rotation,rotation))):raise RuntimeError('live view refresh changed camera pose or ownership')
    record['stage_layer_sha256_after']=[hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in layers]
    if record['stage_layer_sha256_after']!=layer_hashes:raise RuntimeError('live view refresh authored the scene')
    record.update(status='adopted',physical_packet_preserved=True,playback_preserved=True,camera_preserved=True,solver_replaced=False,scene_reopened=False)
    atomic_json(out/'result.json',record)
    r.live_navigation_refresh={'receipt':str(out/'result.json'),'sha256':hashlib.sha256((out/'result.json').read_bytes()).hexdigest(),'modules':record['sources'],'runtime_methods':list(names),'runtime_fragment_sha256':record['runtime_fragment_sha256']}
    r.activity.emit('runtime.navigation_refreshed',**r.live_navigation_refresh,playback_preserved=True,solver_replaced=False,scene_reopened=False)
    print(r.live_navigation_refresh)
except BaseException as exc:
    for name,values in saved_modules.items():module=sys.modules['observatory.'+name];module.__dict__.clear();module.__dict__.update(values)
    for name,method in saved_methods.items():setattr(Runtime,name,method)
    r.actions.clear();r.actions.update(saved_actions)
    if previous_refresh is missing:r.__dict__.pop('live_navigation_refresh',None)
    else:r.live_navigation_refresh=previous_refresh
    r.make_ui();record.update(status='rolled_back',error={'type':type(exc).__name__,'message':str(exc)});atomic_json(out/'result.json',record)
    raise
"""
    )


def refresh_navigation_source(preserve_playback=False):
    if preserve_playback:
        return refresh_live_views_source()
    source = Path(__file__).resolve().parents[2] / "src/observatory"
    names = (
        "zoom",
        "surface_zoom",
        "constrain_native_zoom",
        "ensure_camera_adapter",
        "identity",
        "camera_presets",
        "encounter_camera_pose",
        "set_preset",
        "apply_snapshot",
        "orbit",
        "pan",
    )
    tree = ast.parse((source / "runtime.py").read_text())
    runtime = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
    methods = [node for node in runtime.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in methods} != set(names):
        raise RuntimeError("navigation refresh source methods are incomplete")
    fragment = ast.unparse(ast.Module(body=[ast.ClassDef(name="Runtime", bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[]))
    payload = {name: (source / (name + ".py")).read_text() for name in ("camera_guard", "camera_adapter", "telescope_views")}
    return (
        """import copy,hashlib,sys
from observatory.runtime import Runtime
from observatory.common import atomic_json,utc
r=Runtime.active_instance
if r.playing or r.capture_hold or r.physics.future or r.transition or r.tour or r.flyover or r.recording.active or any(not task.done() for task in r.capture_tasks):raise RuntimeError('navigation refresh requires settled camera and rendering work')
previous=r.camera_adapter;handoff=previous.export_state()
sources="""
        + repr(payload)
        + """
fragment="""
        + repr(fragment)
        + """
names="""
        + repr(names)
        + """
directory="""
        + repr(str(source))
        + """
saved_modules={name:dict(sys.modules['observatory.'+name].__dict__) for name in sources}
saved_methods={name:getattr(Runtime,name,None) for name in names};saved_actions=dict(r.actions);saved_identity=getattr(r,'live_navigation_refresh',None)
state_before=r.state();physical=r.snapshot;encounter_packet=r.encounter.packet;worker=r.physics
try:
    namespace=dict(sys.modules['observatory.runtime'].__dict__)
    exec(compile(fragment,directory+'/runtime.py','exec'),namespace)
    candidate=namespace['Runtime'];namespace['Runtime']=Runtime
    for name,code in sources.items():exec(compile(code,directory+'/'+name+'.py','exec'),sys.modules['observatory.'+name].__dict__)
    for name in names:setattr(Runtime,name,getattr(candidate,name))
    previous.close();r.camera_adapter=None;r.ensure_camera_adapter();r.camera_adapter.adopt_state(handoff)
    r.actions.update(zoom=r.zoom,orbit=r.orbit,pan=r.pan,preset=r.set_preset)
    r.make_ui()
    if r.snapshot is not physical or r.encounter.packet is not encounter_packet or r.physics is not worker:raise RuntimeError('navigation refresh changed a physical owner or packet')
    record={'utc':utc(),'session':r.session,'pid':r.identity()['pid'],'stage':r.stage_path,'modules':{name:hashlib.sha256(code.encode()).hexdigest() for name,code in sources.items()},'runtime_methods':list(names),'runtime_fragment_sha256':hashlib.sha256(fragment.encode()).hexdigest(),'before':state_before,'after':r.state(),'solver_replaced':False,'scene_reopened':False,'physical_packet_preserved':True}
    path=r.root/'logs'/r.session/'refreshes'/(hashlib.sha256(str(record).encode()).hexdigest()+'.json');atomic_json(path,record)
    r.live_navigation_refresh={'receipt':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'modules':record['modules'],'runtime_methods':list(names),'runtime_fragment_sha256':record['runtime_fragment_sha256']}
    r.activity.emit('runtime.navigation_refreshed',**r.live_navigation_refresh,solver_replaced=False,scene_reopened=False)
    print(r.live_navigation_refresh)
except BaseException:
    if r.camera_adapter is not None and r.camera_adapter is not previous:r.camera_adapter.close()
    for name,values in saved_modules.items():module=sys.modules['observatory.'+name];module.__dict__.clear();module.__dict__.update(values)
    for name,method in saved_methods.items():
        if method is None:delattr(Runtime,name)
        else:setattr(Runtime,name,method)
    r.actions=saved_actions;r.camera_adapter=previous;r.make_ui()
    if not previous.installed:previous.install();previous.adopt_state(handoff)
    r.live_navigation_refresh=saved_identity
    raise
"""
    )


def pending_terrain_preparations(terrain):
    """Identify owned workers and material operations that must settle before reload."""
    futures = {name: getattr(terrain, name, None) for name in ("future", "coastal_future", "ocean_init", "ocean_future")}
    request = getattr(terrain, "ocean_request", None)
    if request is not None:
        futures["ocean_request"] = request["future"]
    futures.update({f"route_preparation[{index}]": future for index, future in enumerate(tuple(getattr(terrain, "route_preparation_futures", ())))})
    return [name for name, future in futures.items() if future is not None and not future.done()]


def refresh_ocean_source():
    source = Path(__file__).resolve().parents[2] / "src/observatory"
    sources = {name: (source / (name + ".py")).read_text() for name in ("ocean_wind", "ocean_material", "ocean_selection", "terrain_runtime", "director")}
    tree = ast.parse((source / "runtime.py").read_text())
    runtime = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
    runtime.body = [node for node in runtime.body if isinstance(node, ast.FunctionDef) and node.name == "identity"]
    if len(runtime.body) != 1:
        raise ValueError("ocean refresh requires the runtime identity method")
    identity_fragment = ast.unparse(ast.Module(body=[runtime], type_ignores=[]))
    for name, code in sources.items():
        compile(code, str(source / (name + ".py")), "exec")
    return (
        inspect.getsource(pending_terrain_preparations)
        + """\nimport hashlib,sys,types,uuid
from pathlib import Path
from observatory.runtime import Runtime
from observatory.common import atomic_json,utc
r=Runtime.active_instance
if r.playing or r.physics.future or r.encounter.busy or r.capture_hold or r.recorder.busy or r.recording.active or r.transition or r.tour or r.flyover:raise RuntimeError('ocean refresh requires paused and settled physics, navigation and recorder')
if any(not task.done() for task in getattr(r,'capture_tasks',())):raise RuntimeError('ocean refresh requires asynchronous diagnostics to finish')
terrain=r.terrain
if terrain.closed or not terrain.ready or not hasattr(terrain,'ocean_init'):raise RuntimeError('ocean refresh requires initialized open terrain')
pending=pending_terrain_preparations(terrain)
if pending or terrain.ocean_request is not None or terrain.ocean_future is not None or terrain.ocean_apply_queue or terrain.pending_key is not None or terrain.ocean_hold is not None:raise RuntimeError(f'ocean refresh requires owned terrain, tile and material work to settle: {pending}')
sources="""
        + repr(sources)
        + """
identity_fragment="""
        + repr(identity_fragment)
        + """
source_directory="""
        + repr(str(source))
        + """
package=sys.modules['observatory'];missing=object()
saved_modules={name:(sys.modules.get('observatory.'+name),dict(sys.modules['observatory.'+name].__dict__) if 'observatory.'+name in sys.modules else None) for name in sources}
saved_package={name:getattr(package,name,missing) for name in sources}
terrain_class=type(terrain);terrain_state=dict(terrain.__dict__)
service=terrain.ocean_service;service_class=type(service) if service is not None else None;service_state=dict(service.__dict__) if service is not None else None
wind=service.wind if service is not None else None;wind_class=type(wind) if wind is not None else None;wind_state=dict(wind.__dict__) if wind is not None else None
physical=r.snapshot;worker=r.physics;encounter=r.encounter;packet=encounter.packet;inspector=encounter.service;encounter_pool=encounter.pool;camera=r.camera_op.Get()
recorder=r.recorder;recorder_state=dict(recorder.__dict__);actions=r.actions;timeline=r.timeline;transport=r.transport;subscription=r.sub
layers=(r.stage.GetRootLayer(),r.stage.GetSessionLayer());layer_hashes=[hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in layers]
selection_file=r.root/'outputs/ocean/material/selection.json';selection_bytes=selection_file.read_bytes() if selection_file.exists() else None
previous_refresh=r.__dict__.get('live_ocean_refresh',missing);previous_director_context=r.__dict__.get('director_last_context',missing)
previous_identity=Runtime.identity
out=r.root/'logs'/r.session/'refreshes'/uuid.uuid4().hex;out.mkdir(parents=True)
record={'utc':utc(),'session':r.session,'pid':r.identity()['pid'],'stage':r.stage_path,'status':'pending','sources':{name:hashlib.sha256(code.encode()).hexdigest() for name,code in sources.items()},'source_directory':source_directory,'source_files':{name:str(Path(source_directory)/(name+'.py')) for name in sources},'retained_sources':{name:str(out/(name+'.py')) for name in sources},'runtime_identity_fragment_sha256':hashlib.sha256(identity_fragment.encode()).hexdigest()}
for name,code in sources.items():(out/(name+'.py')).write_text(code)
(out/'runtime_identity.py').write_text(identity_fragment)
atomic_json(out/'result.json',record)
try:
    for name,code in sources.items():
        key='observatory.'+name;module=sys.modules.get(key)
        if module is None:module=types.ModuleType(key);sys.modules[key]=module
        module.__package__='observatory';module.__file__=str(Path(source_directory)/(name+'.py'));setattr(package,name,module)
        exec(compile(code,str(out/(name+'.py')),'exec'),module.__dict__)
    terrain.__class__=sys.modules['observatory.terrain_runtime'].TerrainRuntime
    if service is not None:
        service.__class__=sys.modules['observatory.ocean_material'].OceanMaterial
        wind.__class__=sys.modules['observatory.ocean_wind'].OceanWind
    terrain.initialize_ocean();initialized_fields=sorted(set(terrain.__dict__)-set(terrain_state))
    if any(terrain.__dict__.get(name,missing) is not value for name,value in terrain_state.items()):raise RuntimeError('ocean refresh changed existing terrain, material, service or worker state')
    if service is not None and (set(service.__dict__)!=set(service_state) or any(service.__dict__[name] is not value for name,value in service_state.items())):raise RuntimeError('ocean refresh changed persistent material state')
    if wind is not None and (set(wind.__dict__)!=set(wind_state) or any(wind.__dict__[name] is not value for name,value in wind_state.items())):raise RuntimeError('ocean refresh changed persistent wind cache state')
    if set(initialized_fields)-{'ocean_selection','ocean_selection_error','ocean_init_resolved'}:raise RuntimeError(f'ocean refresh initialized unexpected fields: {initialized_fields}')
    namespace=dict(sys.modules['observatory.runtime'].__dict__);exec(compile(identity_fragment,str(out/'runtime_identity.py'),'exec'),namespace)
    candidate=namespace['Runtime'];namespace['Runtime']=Runtime;Runtime.identity=candidate.identity
    r.director_last_context=None;r.make_ui()
    if r.snapshot is not physical or r.physics is not worker or r.encounter is not encounter or encounter.packet is not packet or encounter.service is not inspector or encounter.pool is not encounter_pool or r.camera_op.Get()!=camera:raise RuntimeError('ocean refresh changed physical owners, state or camera')
    if r.recorder is not recorder or set(recorder.__dict__)!=set(recorder_state) or any(recorder.__dict__[name] is not value for name,value in recorder_state.items()):raise RuntimeError('ocean refresh changed persistent recorder, product, writer or state')
    if r.terrain is not terrain or r.actions is not actions or r.timeline is not timeline or r.transport is not transport or r.sub is not subscription:raise RuntimeError('ocean refresh changed a runtime owner or dispatch subscription')
    if layer_hashes!=[hashlib.sha256(layer.ExportToString().encode()).hexdigest() for layer in layers]:raise RuntimeError('ocean refresh modified scene or material authoring')
    if selection_bytes!=(selection_file.read_bytes() if selection_file.exists() else None):raise RuntimeError('ocean refresh changed the durable observation selection')
    record.update(status='adopted',initialized_terrain_fields=initialized_fields,physical_packet_preserved=True,camera_preserved=True,recorder_preserved=True,terrain_pool_preserved=True,ocean_service_preserved=True,wind_cache_preserved=True,scene_reopened=False,material_reapplied=False,selection_saved=False,stage_layer_sha256=layer_hashes)
    record['material_configuration']=sys.modules['observatory.ocean_selection'].configuration()
    atomic_json(out/'result.json',record)
    r.live_ocean_refresh={'receipt':str(out/'result.json'),'sha256':hashlib.sha256((out/'result.json').read_bytes()).hexdigest(),'sources':record['sources']}
    r.activity.emit('runtime.ocean_refreshed',**r.live_ocean_refresh);print(record)
except BaseException as exc:
    Runtime.identity=previous_identity
    for name,(module,values) in saved_modules.items():
        key='observatory.'+name
        if module is None:sys.modules.pop(key,None)
        else:sys.modules[key]=module;module.__dict__.clear();module.__dict__.update(values)
        if saved_package[name] is missing:package.__dict__.pop(name,None)
        else:setattr(package,name,saved_package[name])
    r.terrain=terrain;terrain.__class__=terrain_class;terrain.__dict__.clear();terrain.__dict__.update(terrain_state)
    if service is not None:service.__class__=service_class;service.__dict__.clear();service.__dict__.update(service_state)
    if wind is not None:wind.__class__=wind_class;wind.__dict__.clear();wind.__dict__.update(wind_state)
    if previous_refresh is missing:r.__dict__.pop('live_ocean_refresh',None)
    else:r.live_ocean_refresh=previous_refresh
    if previous_director_context is missing:r.__dict__.pop('director_last_context',None)
    else:r.director_last_context=previous_director_context
    record.update(status='rolled_back',failure=f'{type(exc).__name__}: {exc}')
    atomic_json(out/'result.json',record)
    r.make_ui();raise
"""
    )


def refresh_source(recover_terrain=False, trajectory_manifest=None):
    source = Path(__file__).resolve().parents[2] / "src/observatory"
    names = (
        "common",
        "veritas_asset",
        "build",
        "frames",
        "camera_guard",
        "camera_adapter",
        "flyover",
        "presentation",
        "inspectors",
        "native_ui_validation",
        "ocean_color",
        "ocean_texture",
        "ocean_material",
        "terrain_tiles",
        "terrain_planner",
        "terrain_runtime",
        "state_provider",
        "provider_runtime",
        "encounter",
        "encounter_service",
        "encounter_runtime",
        "transport",
        "capture_status",
        "capture_contract",
        "sky",
        "recorder",
        "recording_sequence",
        "telescope_views",
        "tour",
        "director",
        "force_panel",
        "runtime",
    )
    trajectory = None
    if trajectory_manifest is not None:
        trajectory = json.loads(Path(trajectory_manifest).read_text())
        if trajectory.get("schema") != "observatory-reference-paths-v2":
            raise ValueError("refresh requires a verified v2 trajectory manifest")
        names = (*names[:-1], "orbit_context", "paths", "overlay", names[-1])
    payload = {name: (source / (name + ".py")).read_text() for name in names}
    for name, code in payload.items():
        compile(code, str(source / (name + ".py")), "exec")
    extension = source.parents[1] / "src/exts/dt.solar.observatory/dt_solar_observatory/entrypoint.py"
    extension_code = extension.read_text()
    compile(extension_code, str(extension), "exec")
    return (
        inspect.getsource(pending_terrain_preparations)
        + """\nimport hashlib,inspect,sys,types
from observatory.runtime import Runtime
from observatory.common import atomic_json,sha256,utc
import omni.kit.app
r=Runtime.active_instance
if r.playing or r.capture_hold or r.recording.active or r.physics.future or r.transition or r.tour or r.flyover or getattr(r,'profiling_active',False):raise RuntimeError('Refresh requires settled navigation, propagation and recording; preserve the live session until these finish')
if any(not task.done() for task in r.capture_tasks):raise RuntimeError('Refresh requires active diagnostics and asynchronous actions to finish')
required_recorder_fields=('output_workers','output_pool','semantic_refresh')
if any(not hasattr(r.recorder,name) for name in required_recorder_fields):raise RuntimeError('Refresh requires a fresh native session: the retained recorder predates the GPU capture lifecycle')
try:inspect.signature(sys.modules['observatory.recorder'].persist).bind(None,None,None,None,None)
except (TypeError,ValueError) as exc:raise RuntimeError('Refresh requires a fresh native session: the retained persistence signature predates the GPU capture lifecycle') from exc
last_capture=getattr(r.recorder,'last',None)
if last_capture is not None and (not isinstance(last_capture,dict) or not isinstance(last_capture.get('persistence'),dict) or 'output_workers_effective' not in last_capture['persistence'] or 'manifest' not in last_capture):raise RuntimeError('Refresh requires a fresh native session: the retained capture lacks independent writer evidence')
previous_encounter=getattr(r,'encounter',None)
if previous_encounter and (previous_encounter.active or previous_encounter.busy):raise RuntimeError('Refresh requires the local encounter to stop and drain; preserve its solver and evidence')
previous_encounter_class=previous_encounter.__class__ if previous_encounter else None
previous_encounter_state=dict(previous_encounter.__dict__) if previous_encounter else None
recover_terrain="""
        + repr(recover_terrain)
        + """
if r.terrain.closed:raise RuntimeError('Refresh requires an open terrain service; shutdown must finish')
pending_preparations=pending_terrain_preparations(r.terrain)
if pending_preparations:raise RuntimeError(f'Refresh requires owned terrain preparation and material operations to finish: {pending_preparations}; preserve their workers')
if r.terrain.failure and not recover_terrain:raise RuntimeError('Retained terrain failure requires an explicit --recover-terrain after repairing its cause')
if recover_terrain and not r.terrain.failure:raise RuntimeError('There is no retained terrain failure to recover')
trajectory_manifest="""
        + repr(trajectory)
        + """
if trajectory_manifest is not None and trajectory_manifest['year']!=r.year:raise RuntimeError('pause and select the manifest calendar before refreshing trajectory annotations')
extension_source="""
        + repr(extension_code)
        + """
sources="""
        + repr(payload)
        + """
source_directory="""
        + repr(str(source))
        + """
previous_overlay_class=r.overlay.__class__
previous_overlay_state=dict(r.overlay.__dict__)
for key in ('labels','leaders'):previous_overlay_state[key]=list(getattr(r.overlay,key))
previous_overlay_state['coordinate_cache']=dict(r.overlay.coordinate_cache)
previous_calendar_verification=r.__dict__.get('calendar_worker_source_verified')
previous_class=r.__class__
previous_physics=r.physics
previous_physics_class=r.physics.__class__
previous_provider=getattr(r.physics,'provider',None)
previous_provider_class=previous_provider.__class__ if previous_provider else None
previous_transport=getattr(r,'transport',None)
previous_transport_class=previous_transport.__class__ if previous_transport else None
previous_timeline=getattr(r,'timeline',None)
previous_rate=r.rate
previous_recording_class=r.recording.__class__
entry_module=sys.modules.get('dt_solar_observatory.entrypoint')
connector=getattr(r,'connector_extension',None)
if connector is not None and getattr(connector,'runtime',None) is not r:raise RuntimeError('retained connector belongs to another native runtime')
if connector is None and entry_module:
    import gc
    candidates=[item for item in gc.get_objects() if type(item) is entry_module.ObservatoryExtension and getattr(item,'runtime',None) is r]
    if len(candidates)!=1:raise RuntimeError('refresh cannot identify exactly one connector owning this runtime')
    connector=candidates[0]
previous_handler=connector._server._command_handler if connector else None
previous_entry_methods={name:getattr(entry_module.ObservatoryExtension,name,None) for name in ('bind_transport','_execute_command')} if entry_module else {}
previous_registry=dict(connector._registry) if connector else None
range_layer=r.stage.GetEditTarget().GetLayer()
previous_range={'start':(range_layer.HasStartTimeCode(),range_layer.startTimeCode),'end':(range_layer.HasEndTimeCode(),range_layer.endTimeCode)}
previous_terrain_class=r.terrain.__class__
previous_terrain_state=dict(r.terrain.__dict__)
previous_factory_class=r.terrain.factory.__class__ if r.terrain.factory else None
previous_planner_class=r.terrain.planner.__class__ if hasattr(r.terrain,'planner') else None
previous_runtime_error=r.runtime_error
previous_refresh_present='live_source_refresh' in r.__dict__
previous_refresh=r.__dict__.get('live_source_refresh')
previous_activity_class=r.activity.__class__
previous_recorder_class=r.recorder.__class__
previous_sky_class=r.sky.__class__
previous_force_panel=getattr(r,'force_panel',None)
previous_force_panel_class=previous_force_panel.__class__ if previous_force_panel else None
previous_force_panel_state=dict(previous_force_panel.__dict__) if previous_force_panel else None
previous_adapter=getattr(r,'camera_adapter',None)
if previous_adapter and not previous_adapter.can_rebase():raise RuntimeError('Refresh requires the pending native camera pick to complete')
previous_adapter_hash=getattr(r,'live_source_refresh',{}).get('modules',{}).get('camera_adapter')
reuse_adapter=previous_adapter is not None and previous_adapter_hash==hashlib.sha256(sources['camera_adapter'].encode()).hexdigest()
previous_modules={name:dict(sys.modules['observatory.'+name].__dict__) if 'observatory.'+name in sys.modules else None for name in sources}
previous_actions={name:method.__name__ for name,method in r.actions.items()}
before=r.state()
r.sub=None
try:
    for name,code in sources.items():
        key='observatory.'+name
        module=sys.modules.get(key) or types.ModuleType(key)
        module.__package__='observatory';module.__file__=source_directory+'/'+name+'.py'
        sys.modules[key]=module
        exec(compile(code,module.__file__,'exec'),module.__dict__)
        if name=='common':module.PendingAction=previous_modules['common']['PendingAction']
    Runtime=sys.modules['observatory.runtime'].Runtime
    r.__class__=Runtime;Runtime.active_instance=r
    r.activity.__class__=sys.modules['observatory.common'].Activity
    r.recorder.__class__=sys.modules['observatory.recorder'].ScientificRecorder
    r.sky.__class__=sys.modules['observatory.sky'].AstronomicalSky
    if previous_force_panel:
        r.force_panel.__class__=sys.modules['observatory.force_panel'].ForcePanel
        r.force_panel.signature=None;r.force_panel.budget=None
    r.recording.__class__=sys.modules['observatory.recording_sequence'].RecordingSequence
    provider_module=sys.modules['observatory.provider_runtime']
    if previous_provider:
        r.physics.__class__=provider_module.NativePhysics
        r.physics.provider.__class__=provider_module.ProviderRuntime
    else:
        r.physics=provider_module.NativePhysics.adopt(r.ref.names,r.ref.epoch,r.builtin_provider_identity(),previous_physics,r.snapshot,r.provider_provenance(),r.activity.emit,all_work_settled=True)
    if previous_timeline:previous_timeline.close()
    r.initialize_transport()
    r.initialize_encounter()
    if trajectory_manifest is not None:
        r.overlay.__class__=sys.modules['observatory.overlay'].Overlay
        r.overlay.initialize_contexts();r.overlay.load_paths(trajectory_manifest);r.overlay.observe_snapshot(r.snapshot)
        r.calendar_worker_source_verified=getattr(r,'calendar_worker_source_sha256',None)==hashlib.sha256(sources['paths'].encode()).hexdigest()
    if entry_module:
        entry_namespace=dict(entry_module.__dict__);exec(compile(extension_source,entry_module.__file__,'exec'),entry_namespace)
        for name in previous_entry_methods:setattr(entry_module.ObservatoryExtension,name,getattr(entry_namespace['ObservatoryExtension'],name))
    if connector:
        connector.bind_transport();connector._server._command_handler=connector._execute_command
    adapter_state=sys.modules['observatory.camera_adapter'].CameraFrameAdapter.state_from_adapter(previous_adapter,source_sha256=previous_adapter_hash) if previous_adapter and not reuse_adapter else None
    if previous_adapter and not reuse_adapter:previous_adapter.close();r.camera_adapter=None
    r.follow_enabled=getattr(r,'follow_enabled',r.camera_owned)
    r.runtime_error=None
    r.terrain.__class__=sys.modules['observatory.terrain_runtime'].TerrainRuntime
    if r.terrain.factory:r.terrain.factory.__class__=sys.modules['observatory.terrain_tiles'].TileFactory
    if hasattr(r.terrain,'planner'):r.terrain.planner.__class__=sys.modules['observatory.terrain_planner'].TerrainPlanner
    r.terrain.initialize_ocean()
    r.actions={name:getattr(r,method) for name,method in previous_actions.items()}
    r.actions.update(encounter=r.set_encounter,encounter_abort=r.abort_encounter,encounter_recover=r.recover_encounter,reset=r.reset,orbit=r.orbit,pan=r.pan,follow=r.set_follow,ocean=r.set_ocean,load_targets=r.set_targets,camera_calibration=r.repair_camera_calibration)
    r.make_ui()
    r.ensure_camera_adapter()
    if adapter_state is not None:r.camera_adapter.adopt_state(adapter_state)
    r.camera_adapter.emit=r.activity.emit
    terrain_recovery=r.terrain.retry_after_repair() if recover_terrain else None
    r.sub=omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(r.update,name='observatory runtime')
    record={'utc':utc(),'session':r.session,'pid':r.identity()['pid'],'stage':r.stage_path,'modules':{name:hashlib.sha256(code.encode()).hexdigest() for name,code in sources.items()},'assets':{str(path):sha256(path) for path in (__import__('pathlib').Path(source_directory).parents[1]/'assets/materials/observatory').glob('*.mdl')},'before':before,'after':r.state(),'terrain_recovery':terrain_recovery,'solver_replaced':False,'scene_reopened':False,'trajectory_manifest':trajectory_manifest}
    r.live_source_refresh=record
    path=r.root/'logs'/r.session/'refreshes'/(hashlib.sha256(str(record).encode()).hexdigest()+'.json')
    atomic_json(path,record)
    r.activity.emit('runtime.refreshed',path=str(path),modules=record['modules'],solver_replaced=False,scene_reopened=False)
except Exception:
    candidate_encounter=getattr(r,'encounter',None)
    if candidate_encounter is not None and candidate_encounter is not previous_encounter:
        candidate_encounter.pool.shutdown(wait=False)
    if previous_encounter is None:r.__dict__.pop('encounter',None)
    else:
        r.encounter=previous_encounter;r.encounter.__class__=previous_encounter_class
        r.encounter.__dict__.clear();r.encounter.__dict__.update(previous_encounter_state)
    if previous_range['start'][0]:range_layer.startTimeCode=previous_range['start'][1]
    else:range_layer.ClearStartTimeCode()
    if previous_range['end'][0]:range_layer.endTimeCode=previous_range['end'][1]
    else:range_layer.ClearEndTimeCode()
    candidate_timeline=getattr(r,'timeline',None)
    if candidate_timeline is not None and candidate_timeline is not previous_timeline:candidate_timeline.close()
    if r.physics is not previous_physics:
        r.physics.provider.boundary.release(r.physics.provider.lease)
        r.physics.provider.worker=None
    if previous_refresh_present:r.live_source_refresh=previous_refresh
    else:r.__dict__.pop('live_source_refresh',None)
    current_adapter=getattr(r,'camera_adapter',None)
    if current_adapter and current_adapter is not previous_adapter:current_adapter.close()
    for name,previous in previous_modules.items():
        key='observatory.'+name
        if previous is None:sys.modules.pop(key,None)
        else:sys.modules[key].__dict__.clear();sys.modules[key].__dict__.update(previous)
    for transform,label in r.overlay.labels[len(previous_overlay_state['labels']):]:transform.visible=False
    for leader in r.overlay.leaders[len(previous_overlay_state['leaders']):]:leader.visible=False
    r.overlay.__class__=previous_overlay_class;r.overlay.__dict__.clear();r.overlay.__dict__.update(previous_overlay_state)
    if previous_calendar_verification is None:r.__dict__.pop('calendar_worker_source_verified',None)
    else:r.calendar_worker_source_verified=previous_calendar_verification
    r.__class__=previous_class
    r.physics=previous_physics;r.physics.__class__=previous_physics_class
    if previous_provider:r.physics.provider.__class__=previous_provider_class
    r.rate=previous_rate
    if previous_transport:
        r.transport=previous_transport;r.transport.__class__=previous_transport_class
    else:r.__dict__.pop('transport',None)
    if previous_timeline:
        r.timeline=previous_timeline.__class__(r)
        r.timeline.previous_auto_update=previous_timeline.previous_auto_update
    else:r.__dict__.pop('timeline',None)
    r.recording.__class__=previous_recording_class
    for name,method in previous_entry_methods.items():
        if method is None:
            if hasattr(entry_module.ObservatoryExtension,name):delattr(entry_module.ObservatoryExtension,name)
        else:setattr(entry_module.ObservatoryExtension,name,method)
    if previous_registry is not None:
        connector._registry.clear();connector._registry.update(previous_registry)
        connector._server._command_handler=previous_handler
    r.terrain.__class__=previous_terrain_class
    r.terrain.__dict__.clear();r.terrain.__dict__.update(previous_terrain_state)
    if previous_factory_class:r.terrain.factory.__class__=previous_factory_class
    if previous_planner_class:r.terrain.planner.__class__=previous_planner_class
    r.runtime_error=previous_runtime_error
    r.activity.__class__=previous_activity_class
    r.recorder.__class__=previous_recorder_class
    r.sky.__class__=previous_sky_class
    if previous_force_panel:
        r.force_panel.__class__=previous_force_panel_class
        r.force_panel.__dict__.clear();r.force_panel.__dict__.update(previous_force_panel_state)
    r.camera_adapter=previous_adapter
    if previous_adapter and not previous_adapter.installed:previous_adapter.install()
    r.actions={name:getattr(r,method) for name,method in previous_actions.items()}
    r.make_ui()
    r.sub=None if previous_runtime_error else omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(r.update,name='observatory runtime')
    raise
"""
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--connection", type=Path)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--close-on-completion", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("script", type=Path, nargs="?")
    parser.add_argument(
        "--trajectory-manifest", type=Path, help="Adopt a verified v2 trajectory artifact for the current paused year during the same-session refresh"
    )
    parser.add_argument("--refresh-navigation", action="store_true", help="Refresh camera navigation only, preserving the active inspector and orbital workers")
    parser.add_argument(
        "--preserve-playback",
        action="store_true",
        help="With --refresh-navigation, update only telescope views and controls while preserving ongoing physics and the camera adapter",
    )
    parser.add_argument(
        "--refresh-presentation",
        action="store_true",
        help="Refresh only palette, Director labels/help and viewport annotations without replacing any physics or camera owner",
    )
    parser.add_argument(
        "--refresh-controls",
        action="store_true",
        help="Refresh Director prerequisites and encounter action routing without replacing the physical workers or camera",
    )
    parser.add_argument(
        "--refresh-integrity", action="store_true", help="Refresh source-geometry checks and capture guards while retaining physical workers and camera"
    )
    parser.add_argument(
        "--refresh-annotations", action="store_true", help="Refresh viewport-only trajectory annotations while preserving physics, camera and scene"
    )
    parser.add_argument(
        "--refresh-ocean", action="store_true", help="Refresh ocean selection and controls while preserving the physical, terrain and recorder owners"
    )
    parser.add_argument(
        "--refresh-route-reporting",
        action="store_true",
        help="Refresh route progress/error reporting after route workers settle, preserving active physics and camera",
    )
    parser.add_argument(
        "--refresh-inspectors",
        action="store_true",
        help="Refresh inspection-tool helpers while paused, without opening windows or replacing UI, physics or recorder owners",
    )
    parser.add_argument(
        "--refresh-visibility", action="store_true", help="Repair only verified own-prim visibility methods while paused; preserve workers, scene and UI"
    )
    parser.add_argument(
        "--refresh-tour",
        action="store_true",
        help="Replace idle tour chapter modules against retained predecessor source; preserve scene, UI and physical owners",
    )
    parser.add_argument("--tour-predecessor", type=Path, help="Directory containing the exact retained tour.py and calibration_state.py predecessor sources")
    parser.add_argument(
        "--tour-control-predecessor", type=Path, help="Also update verified camera-tour prerequisites from retained runtime.py and director.py sources"
    )
    parser.add_argument("--recover-terrain", action="store_true", help="Retry a retained terrain failure after applying repaired source in the same session")
    parser.add_argument(
        "--positive-only", action="store_true", help="Ask native validation scripts to omit deliberate error-injection cases and label that limitation"
    )
    parser.add_argument("--prepare-headless", type=Path)
    parser.add_argument("--attempt", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--quality", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--diagnostics", default="ocean,background")
    args = parser.parse_args()
    if args.refresh_tour and any(
        (
            args.refresh_visibility,
            args.refresh_inspectors,
            args.refresh_route_reporting,
            args.refresh_ocean,
            args.refresh_annotations,
            args.refresh_integrity,
            args.refresh_controls,
            args.refresh_navigation,
            args.refresh,
            args.script,
            args.prefix,
            args.close_on_completion,
            args.prepare_headless,
            args.positive_only,
            args.trajectory_manifest,
            args.recover_terrain,
        )
    ):
        parser.error("--refresh-tour is an independent same-session module refresh")
    if bool(args.tour_predecessor) != bool(args.refresh_tour):
        parser.error("--refresh-tour and --tour-predecessor are required together")
    if args.tour_control_predecessor and not args.refresh_tour:
        parser.error("--tour-control-predecessor requires --refresh-tour")
    if args.refresh_visibility and any(
        (
            args.refresh_inspectors,
            args.refresh_route_reporting,
            args.refresh_ocean,
            args.refresh_annotations,
            args.refresh_integrity,
            args.refresh_controls,
            args.refresh_navigation,
            args.refresh,
            args.script,
            args.prefix,
            args.close_on_completion,
            args.prepare_headless,
            args.positive_only,
        )
    ):
        parser.error("--refresh-visibility is an independent same-session method-only refresh")
    if args.preserve_playback and not args.refresh_navigation:
        parser.error("--preserve-playback requires --refresh-navigation")
    if args.refresh_inspectors and any(
        (
            args.refresh_route_reporting,
            args.refresh_ocean,
            args.refresh_annotations,
            args.refresh_integrity,
            args.refresh_controls,
            args.refresh_navigation,
            args.refresh,
            args.script,
            args.prefix,
            args.close_on_completion,
            args.prepare_headless,
            args.positive_only,
        )
    ):
        parser.error("--refresh-inspectors is an independent same-session tool helper refresh")
    if args.refresh_route_reporting and any(
        (
            args.refresh_ocean,
            args.refresh_annotations,
            args.refresh_integrity,
            args.refresh_controls,
            args.refresh_navigation,
            args.refresh,
            args.script,
            args.prefix,
            args.close_on_completion,
            args.prepare_headless,
            args.positive_only,
        )
    ):
        parser.error("--refresh-route-reporting is an independent same-session route reporting refresh")
    if args.refresh_ocean and any(
        (
            args.refresh_annotations,
            args.refresh_integrity,
            args.refresh_controls,
            args.refresh_navigation,
            args.refresh,
            args.script,
            args.prefix,
            args.close_on_completion,
            args.prepare_headless,
            args.positive_only,
        )
    ):
        parser.error("--refresh-ocean is an independent same-session material control refresh")
    if args.refresh_annotations and any(
        (
            args.refresh_integrity,
            args.refresh_controls,
            args.refresh_navigation,
            args.refresh,
            args.script,
            args.prefix,
            args.close_on_completion,
            args.prepare_headless,
            args.positive_only,
        )
    ):
        parser.error("--refresh-annotations is an independent same-session viewport refresh")
    if args.refresh_integrity and any(
        (
            args.refresh_controls,
            args.refresh_navigation,
            args.refresh,
            args.script,
            args.prefix,
            args.close_on_completion,
            args.prepare_headless,
            args.positive_only,
        )
    ):
        parser.error("--refresh-integrity is an independent same-session integrity refresh")
    if args.refresh_controls and any(
        (args.refresh_navigation, args.refresh, args.script, args.prefix, args.close_on_completion, args.prepare_headless, args.positive_only)
    ):
        parser.error("--refresh-controls is an independent same-session control refresh")
    if args.refresh_navigation and any((args.refresh, args.script, args.prefix, args.close_on_completion, args.prepare_headless, args.positive_only)):
        parser.error("--refresh-navigation is an independent same-session camera refresh")
    if args.trajectory_manifest and not args.refresh:
        parser.error("--trajectory-manifest requires --refresh")
    if args.recover_terrain and not args.refresh:
        parser.error("--recover-terrain requires --refresh")
    if args.positive_only and (args.refresh or not args.script):
        parser.error("--positive-only requires a native validation script")
    if args.prepare_headless:
        if args.connection or args.script or args.prefix or args.refresh or args.close_on_completion:
            parser.error("headless preparation is independent of the native connector")
        if not all((args.attempt, args.state, args.quality, args.inputs)):
            parser.error("headless preparation requires --attempt, --state, --quality and --inputs")
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from observatory.calibration import prepare_headless

        specification = prepare_headless(args.attempt, args.state, args.quality, args.inputs, args.prepare_headless, tuple(args.diagnostics.split(",")))
        print(
            json.dumps(
                {
                    "status": "prepared; no GPU process submitted",
                    "specification": str(specification),
                    "launch_plan": str(specification.parent / "launch_plan.json"),
                },
                indent=2,
            )
        )
        raise SystemExit(0)
    if args.connection is None:
        parser.error("native execution requires --connection")
    if any((args.attempt, args.state, args.quality, args.inputs)):
        parser.error("preparation inputs require --prepare-headless")
    if args.refresh and (args.script or args.prefix or args.close_on_completion):
        parser.error("--refresh preserves the live session and cannot be combined with a script, prefix or close-on-completion")
    if not any(
        (
            args.refresh_presentation,
            args.refresh,
            args.refresh_navigation,
            args.refresh_controls,
            args.refresh_integrity,
            args.refresh_annotations,
            args.refresh_ocean,
            args.refresh_route_reporting,
            args.refresh_inspectors,
            args.refresh_visibility,
            args.refresh_tour,
            args.script,
        )
    ):
        parser.error("provide a native script or refresh mode")
    if args.refresh_presentation and any(
        (
            args.refresh,
            args.refresh_navigation,
            args.refresh_controls,
            args.refresh_integrity,
            args.refresh_annotations,
            args.refresh_ocean,
            args.refresh_route_reporting,
            args.refresh_inspectors,
            args.refresh_visibility,
            args.refresh_tour,
            args.script,
            args.prefix,
            args.close_on_completion,
        )
    ):
        parser.error("--refresh-presentation is an independent visual-only refresh")
    if args.refresh_presentation:
        code = refresh_presentation_source()
    elif args.refresh_tour:
        code = refresh_tour_source(args.tour_predecessor, control_predecessor=args.tour_control_predecessor)
    elif args.refresh_visibility:
        code = refresh_visibility_source()
    elif args.refresh_inspectors:
        code = refresh_inspectors_source()
    elif args.refresh_route_reporting:
        code = refresh_route_reporting_source()
    else:
        code = (
            refresh_ocean_source()
            if args.refresh_ocean
            else (
                refresh_annotations_source()
                if args.refresh_annotations
                else (
                    refresh_integrity_source()
                    if args.refresh_integrity
                    else (
                        refresh_controls_source()
                        if args.refresh_controls
                        else (
                            refresh_navigation_source(preserve_playback=args.preserve_playback)
                            if args.refresh_navigation
                            else (
                                refresh_source(recover_terrain=args.recover_terrain, trajectory_manifest=args.trajectory_manifest)
                                if args.refresh
                                else validation_script_source(args.script)
                            )
                        )
                    )
                )
            )
        )
    if args.positive_only:
        code = "observatory_validation_positive_only=True\n" + code
    readiness = call(args.connection, "observatory.bootstrap_status", {})
    if readiness.get("initializing") or readiness.get("failure") or not readiness.get("runtime_created"):
        raise RuntimeError(f"native script requires completed initialization: {readiness}")
    if args.prefix:
        code = args.prefix.read_text() + "\n" + code
    if args.close_on_completion:
        closure = (Path(__file__).resolve().parents[2] / "src/observatory/native/native_finish.py").read_text()
        code += '\nimport asyncio\nif not isinstance(validation_task,asyncio.Future):raise TypeError("native validation script must expose validation_task")\n'
        code += (
            "async def close_after_validation():\n    try:\n        await validation_task\n    finally:\n        exec("
            + repr(closure)
            + ",globals())\nasyncio.ensure_future(close_after_validation())\n"
        )
    response = call(args.connection, "simulation.execute_script", {"code": code})
    print(json.dumps(response, indent=2))
    if response.get("status") != "success" or response.get("result", {}).get("status") == "error":
        raise SystemExit(1)
