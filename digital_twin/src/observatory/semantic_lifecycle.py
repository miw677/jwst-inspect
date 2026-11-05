"""Refresh renderer semantic mappings without changing the authored label contract."""

import hashlib
import json
import time


async def refresh_labels(stage, render_step):
    """Reannounce current LabelsAPI instances across held render updates and restore session opinions."""
    from pxr import Sdf, Usd, UsdSemantics

    started = time.perf_counter()
    layer = stage.GetSessionLayer()
    rows = []
    created_paths = set()
    labels = {}
    for prim in stage.Traverse():
        taxonomies = [schema.split(":", 1)[1] for schema in prim.GetAppliedSchemas() if schema.startswith("SemanticsLabelsAPI:")]
        if not taxonomies:
            continue
        path = prim.GetPath()
        spec = layer.GetPrimAtPath(path)
        authored = bool(spec and spec.HasInfo("apiSchemas"))
        rows.append((prim, taxonomies, authored, spec.GetInfo("apiSchemas") if authored else None))
        for prefix in path.GetPrefixes():
            if not layer.GetPrimAtPath(prefix):
                created_paths.add(str(prefix))
        labels[str(path)] = {name: list(UsdSemantics.LabelsAPI(prim, name).GetLabelsAttr().Get() or []) for name in taxonomies}
    if not rows:
        raise RuntimeError("semantic refresh requires authored LabelsAPI instances")
    print(f"Semantic mapping refresh starts prims={len(rows)} taxonomies={sum(len(row[1]) for row in rows)} layer={layer.identifier}", flush=True)
    try:
        with Usd.EditContext(stage, layer), Sdf.ChangeBlock():
            for prim, taxonomies, _, _ in rows:
                for taxonomy in taxonomies:
                    if not prim.RemoveAPI(UsdSemantics.LabelsAPI, taxonomy):
                        raise RuntimeError(f"cannot temporarily remove semantic schema: {prim.GetPath()} {taxonomy}")
        await render_step("refreshing semantic mapping without LabelsAPI")
        with Usd.EditContext(stage, layer):
            for prim, taxonomies, _, _ in rows:
                for taxonomy in taxonomies:
                    if not UsdSemantics.LabelsAPI.Apply(prim, taxonomy):
                        raise RuntimeError(f"cannot restore semantic schema: {prim.GetPath()} {taxonomy}")
    finally:
        failures = []
        with Usd.EditContext(stage, layer), Sdf.ChangeBlock():
            for prim, _, authored, original in rows:
                try:
                    spec = layer.GetPrimAtPath(prim.GetPath())
                    if spec:
                        if authored:
                            spec.SetInfo("apiSchemas", original)
                        else:
                            spec.ClearInfo("apiSchemas")
                except Exception as exc:
                    failures.append(exc)
            for path in sorted(created_paths, key=lambda value: value.count("/"), reverse=True):
                try:
                    spec = layer.GetPrimAtPath(path)
                    if spec:
                        layer.ScheduleRemoveIfInert(spec)
                except Exception as exc:
                    failures.append(exc)
        if failures:
            raise ExceptionGroup("semantic refresh could not restore session opinions", failures)
        for prim, taxonomies, _, _ in rows:
            for taxonomy in taxonomies:
                if not prim.HasAPI(UsdSemantics.LabelsAPI, taxonomy):
                    raise RuntimeError(f"semantic schema was not restored: {prim.GetPath()} {taxonomy}")
                actual = list(UsdSemantics.LabelsAPI(prim, taxonomy).GetLabelsAttr().Get() or [])
                if actual != labels[str(prim.GetPath())][taxonomy]:
                    raise RuntimeError(f"semantic values changed during refresh: {prim.GetPath()} {taxonomy}")
        await render_step("refreshing semantic mapping with restored LabelsAPI")
    receipt = {
        "schema": "observatory-semantic-refresh-v1",
        "prims": len(rows),
        "taxonomies": sum(len(row[1]) for row in rows),
        "labels_sha256": hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest(),
        "elapsed_s": time.perf_counter() - started,
        "method": "LabelsAPI removal and restoration across held render updates; original session opinions restored",
        "qualification": "schema lifecycle completed; capture label acceptance is checked separately",
    }
    print(f"Semantic mapping refresh completed prims={receipt['prims']} elapsed_s={receipt['elapsed_s']:.6f} labels_sha256={receipt['labels_sha256']}", flush=True)
    return receipt
