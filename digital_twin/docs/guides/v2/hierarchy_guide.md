# Hierarchy Guide

How a released target stage is built, so a reader can find any component, label or zone without opening the authoring code.

## Contents

- [1. The Release Root](#1-the-release-root)
- [2. Component Subtrees And Labels](#2-component-subtrees-and-labels)
- [3. Zones And Frames](#3-zones-and-frames)
- [4. Limits](#4-limits)

## 1. The Release Root

A release is one root layer that sublayers the authored layers in strength order: composition, physics, materials and lighting, labels and zones, and the measured fixes. The root names only paths inside its own version folder, so the folder moves as one unit.

```python
from pathlib import Path
from pxr import Sdf, Usd, UsdGeom

root = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda")
layer = Sdf.Layer.FindOrOpen(str(root))
print(f"root={root.name} sublayers={len(layer.subLayerPaths)}")
for path in layer.subLayerPaths:
    print(f"  {path} exists={(root.parent / path).is_file()}")
stage = Usd.Stage.Open(str(root), Usd.Stage.LoadNone)
print(f"up_axis={UsdGeom.GetStageUpAxis(stage)} meters_per_unit={UsdGeom.GetStageMetersPerUnit(stage)} default_prim={stage.GetDefaultPrim().GetName()}")
```

## 2. Component Subtrees And Labels

Every rebuilt component sits under the default prim, and every mesh carries one semantic class from the release's frozen label list. A consumer filters by class, never by prim name.

```python
import json
from collections import Counter
from pathlib import Path
from pxr import Usd, UsdGeom

release = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2")
labels = json.loads((release / "semantic_labels_v1.json").read_text(encoding="utf-8"))
print(f"label schema={labels['schema_version']} attribute={labels['label_attribute']} classes={len(labels['classes'])}")
stage = Usd.Stage.Open(str(release / "jwst_inspect_scene_v2.usda"), Usd.Stage.LoadNone)
classes = Counter()
for prim in stage.Traverse():
    if prim.IsA(UsdGeom.Mesh):
        value = prim.GetAttribute(labels["label_attribute"]).Get() if prim.HasAttribute(labels["label_attribute"]) else None
        classes[value or "none"] += 1
print(f"top-level components={[c.GetName() for c in stage.GetDefaultPrim().GetChildren()][:16]}")
print(f"meshes per class={dict(classes.most_common())}")
```

## 3. Zones And Frames

The safety and survey zones are authored in `layers/semantics_and_zones.usda`, with radii derived from the measured envelope. The stage convention and the measured target centre are written in the release's `coordinate_frames.md`, which the release gate's `mission_frames` check compares with the stage itself.

```python
from pathlib import Path

frames = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/coordinate_frames.md").read_text(encoding="utf-8")
for line in frames.splitlines():
    if line.startswith("- **") and ("axis" in line or "meters" in line or "default" in line or "centre" in line or "envelope" in line):
        print(line)
```

## 4. Limits

- **Geometry:** the rebuilt components follow the delivered source export; where the export departs from published dimensions, `coordinate_frames.md` names the deviation and the gate scores the model against its own measurement.
- **Labels:** the label list is frozen per release; a new class is appended in a later version, never renumbered.
