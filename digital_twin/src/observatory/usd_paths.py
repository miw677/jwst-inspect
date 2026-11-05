"""Scan and rewrite every path a USD layer carries: asset paths, string values, time samples, customData and layer metadata; run under an interpreter that carries pxr.

Usage: python usd_paths.py scan|rewrite|reanchor|dependencies|wrap < request.json; the result is the last line of stdout as JSON.
"""

import json
import os
import re
import sys

from pxr import Sdf, UsdUtils, Vt

DICTIONARY_FIELDS = ("customData", "assetInfo")
TEXT_FIELDS = ("documentation", "comment")
STRING_TYPES = {"string", "string[]", "dictionary"}


def replacer(substitutions):
    """One pass over every occurrence of a source prefix that ends at a path boundary; longer prefixes win."""
    ordered = sorted((pair for pair in substitutions if pair[0]), key=lambda pair: -len(pair[0]))
    if not ordered:
        return lambda value: value
    targets = dict(ordered)
    pattern = re.compile("|".join(re.escape(source) for source, _ in ordered) + r"(?=/|$|[^A-Za-z0-9_.\-])")
    return lambda value: pattern.sub(lambda match: targets[match.group(0)], value)


def mapped(value, fn):
    """Apply fn to every string, and to every asset path, inside a USD value, returning the value unchanged when nothing moved."""
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, Sdf.AssetPath):
        path = fn(value.path)
        return Sdf.AssetPath(path) if path != value.path else value
    if isinstance(value, dict):
        result = {key: mapped(item, fn) for key, item in value.items()}
        return result if any(result[key] is not value[key] and result[key] != value[key] for key in value) else value
    if isinstance(value, (list, tuple)):
        result = [mapped(item, fn) for item in value]
        return result if result != list(value) else value
    if isinstance(value, Vt.StringArray):
        result = [fn(item) for item in value]
        return Vt.StringArray(result) if result != list(value) else value
    return value


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, Sdf.AssetPath):
        yield value.path
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, (list, tuple, Vt.StringArray)):
        for item in value:
            yield from strings(item)


def visit_layer(layer, fn):
    """Call fn(location, value) for every string-bearing value of the layer and store what it returns; the count of changed values is returned."""
    changed = [0]

    def store(location, value, setter):
        result = fn(location, value)
        if result is not value and result != value:
            setter(result)
            changed[0] += 1

    for name in ("customLayerData",):
        store(f"layer.{name}", getattr(layer, name), lambda value, name=name: setattr(layer, name, value))
    for name in TEXT_FIELDS:
        store(f"layer.{name}", getattr(layer, name), lambda value, name=name: setattr(layer, name, value))

    def visit(path):
        spec = layer.GetObjectAtPath(path)
        if spec is None or path == Sdf.Path.absoluteRootPath:
            return
        for name in DICTIONARY_FIELDS + TEXT_FIELDS:
            if spec.HasInfo(name):
                store(f"{path}.{name}", spec.GetInfo(name), lambda value, spec=spec, name=name: spec.SetInfo(name, value))
        # only string-typed values can carry a path; mesh and texture arrays are never read into Python
        if isinstance(spec, Sdf.AttributeSpec) and str(spec.typeName) in STRING_TYPES:
            if spec.HasDefaultValue():
                store(f"{path}.default", spec.default, lambda value, spec=spec: setattr(spec, "default", value))
            for time in layer.ListTimeSamplesForPath(path):
                store(f"{path}.timeSamples[{time}]", layer.QueryTimeSample(path, time), lambda value, path=path, time=time: layer.SetTimeSample(path, time, value))

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return changed[0]


def asset_paths(layer, fn=None):
    """Every asset path the layer composes or holds (sublayers, references, payloads, asset-typed values); fn rewrites them when given."""
    seen = []

    def collect(asset):
        seen.append(asset)
        return fn(asset) if fn else asset

    UsdUtils.ModifyAssetPaths(layer, collect)
    return seen


def scan(request):
    """Every asset path and every string value of each layer, so the caller decides which ones name private folders or payload files."""
    result = {}
    for path in request["layers"]:
        layer = Sdf.Layer.FindOrOpen(path)
        if layer is None:
            raise SystemExit(f"unreadable layer {path}")
        values = []
        visit_layer(layer, lambda location, value: values.extend((location, text) for text in strings(value)) or value)
        result[path] = {"asset_paths": sorted(set(asset_paths(layer))), "strings": values}
    return result


def within(published, staged, layer_path):
    """An asset path under the package's own published root, written relative to the layer's published location, so the composition resolves inside its version before and after it lands."""

    def relative(value):
        if not value.startswith(published + "/"):
            return value
        location = os.path.join(published, os.path.relpath(layer_path, staged))
        moved = os.path.relpath(value, os.path.dirname(location))
        return moved if moved.startswith("../") else "./" + moved

    return relative


def rewrite(request):
    """Rewrite source prefixes in asset paths and string values, saving only layers that changed; with `within`, asset paths into the package itself become layer-relative."""
    fn = replacer(request["substitutions"])
    inside = request.get("within")
    result = {}
    for path in request["layers"]:
        layer = Sdf.Layer.FindOrOpen(path)
        if layer is None:
            raise SystemExit(f"unreadable layer {path}")
        moved = [0]
        local = within(inside["published"], inside["staged"], path) if inside else (lambda value: value)

        def asset(value):
            out = local(fn(value))
            moved[0] += out != value
            return out

        asset_paths(layer, asset)
        count = visit_layer(layer, lambda location, value: mapped(value, fn))
        if moved[0] or count:
            layer.Save()
        result[path] = {"asset_paths": moved[0], "strings": count}
    return result


def reanchor(request):
    """A layer copied to another folder: its relative asset paths are rewritten from the folder it was authored in to the folder it now sits in."""
    layer = Sdf.Layer.FindOrOpen(request["layer"])
    if layer is None:
        raise SystemExit(f"unreadable layer {request['layer']}")
    here = os.path.dirname(request["layer"])
    moved = [0]

    def asset(value):
        if not value.startswith(("./", "../")):
            return value
        out = os.path.relpath(os.path.normpath(os.path.join(request["origin"], value)), here)
        out = out if out.startswith("../") else "./" + out
        moved[0] += out != value
        return out

    asset_paths(layer, asset)
    if moved[0]:
        layer.Save()
    return {"layer": request["layer"], "asset_paths": moved[0]}


def dependencies(request):
    """The composed stage's layers, assets and unresolved references as the USD resolver reports them."""
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(request["stage"])
    return {"layers": sorted({layer.realPath for layer in layers if layer.realPath}), "assets": sorted(set(assets)), "unresolved": sorted(set(unresolved))}


def wrap(request):
    """A small root layer that sublayers the payload stage, carrying its stage metadata, so the package opens directly in USD Composer."""
    root = Sdf.Layer.FindOrOpen(request["source"])
    if root is None:
        raise SystemExit(f"unreadable layer {request['source']}")
    layer = Sdf.Layer.CreateNew(request["out"])
    layer.subLayerPaths.append(request["sublayer"])
    for key in ("defaultPrim", "upAxis", "metersPerUnit", "startTimeCode", "endTimeCode", "timeCodesPerSecond"):
        if root.pseudoRoot.HasInfo(key):
            layer.pseudoRoot.SetInfo(key, root.pseudoRoot.GetInfo(key))
    layer.documentation = request.get("documentation", "")
    layer.Save()
    return {"out": request["out"], "sublayer": request["sublayer"], "default_prim": layer.defaultPrim}


if __name__ == "__main__":
    mode = sys.argv[1]
    handler = {"scan": scan, "rewrite": rewrite, "reanchor": reanchor, "dependencies": dependencies, "wrap": wrap}[mode]
    print(json.dumps(handler(json.loads(sys.stdin.read()))))
