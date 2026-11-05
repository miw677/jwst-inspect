# Mission Scene Guide

The scene the Benchmark and Autonomous Inspection groups load: one root that selects the target, the damage scenario and the lighting, with the inspector already on the standoff shell. The last section runs one small experiment on it from parameters to an acceptance verdict.

## Contents

- [1. The Mission Root](#1-the-mission-root)
- [2. Selecting Variants](#2-selecting-variants)
- [3. A Worked Experiment](#3-a-worked-experiment)
- [4. Limits](#4-limits)

## 1. The Mission Root

`mission_scene` v3 references the pinned target releases inside a `target` variant set and the drawn damage scenes inside a `scenario` set under JWST, and places `inspector_microsat` v2 at `/World/Inspector`. Consumer paths are the target release's own: `/World/Target`, `/World/Environment` and `/World/Zones`. `docs/findings/mission_scene_v3_finding.md` records its run of record and checks.

```python
from pathlib import Path
from pxr import Usd, UsdGeom

root = Path("/data/shared/assets/digital_twin/mission_scene/versions/v3/mission_scene_v3.usda")
stage = Usd.Stage.Open(str(root), Usd.Stage.LoadNone)
world = stage.GetPrimAtPath("/World")
print(f"root={root.name} default_prim={stage.GetDefaultPrim().GetName()} up_axis={UsdGeom.GetStageUpAxis(stage)} meters_per_unit={UsdGeom.GetStageMetersPerUnit(stage)}")
for name in world.GetVariantSets().GetNames():
    variant_set = world.GetVariantSets().GetVariantSet(name)
    print(f"  {name}: default={variant_set.GetVariantSelection()} options={variant_set.GetVariantNames()}")
```

## 2. Selecting Variants

Select variants on the session layer, so the published root is never edited. Lighting is each release's own `lighting` set on `/World/Environment`. USD reads `metersPerUnit`, `upAxis` and the default prim from the root layer only, so a consumer that composes the root under a layer of its own restates them there; without that, Kit opened the scene at a 0.01 m fallback (`docs/findings/mission_scene_v2_finding.md` section 6).

```python
from pathlib import Path
from pxr import Usd, UsdGeom

stage = Usd.Stage.Open("/data/shared/assets/digital_twin/mission_scene/versions/v3/mission_scene_v3.usda", Usd.Stage.LoadNone)
world = stage.GetPrimAtPath("/World")
with Usd.EditContext(stage, stage.GetSessionLayer()):
    world.GetVariantSets().GetVariantSet("target").SetVariantSelection("roman")
    stage.GetPrimAtPath("/World/Environment").GetVariantSets().GetVariantSet("lighting").SetVariantSelection("sunshield_backlit")
release = sorted(Path(layer.realPath).name for layer in stage.GetUsedLayers() if layer.realPath and layer.realPath.endswith(".usda") and "_inspect_scene_v" in layer.realPath)
mirrors = [str(p.GetPath()) for p in stage.Traverse() if p.GetName() == "PrimaryMirror"]
print(f"release_roots={release} primary_mirrors={mirrors} meters_per_unit={UsdGeom.GetStageMetersPerUnit(stage)}")
```

## 3. A Worked Experiment

The question: for a chosen target and scenario, does the mission scene compose the release the frozen mission contract names, with the inspector on that release's standoff shell and outside its keep-out shell, and which drawn damages does the scenario carry? The two parameters are at the top; change them and rerun. The experiment needs no GPU: it reads the contract, opens the stage unloaded and measures transforms.

```python
import math
from pathlib import Path
import pandas as pd
from pxr import Gf, Usd, UsdGeom
from dtlib import mission_contract as mc

TARGET = "jwst"  # "jwst" or "roman"
SCENARIO = "combined_full"  # a JWST scenario variant, or "healthy"
PACKAGE = Path("/data/shared/assets/digital_twin/mission_scene/versions/v3")
CONTRACT = Path("interface/v2/mission_contract_v1_3.yaml")
print(f"parameters: target={TARGET} scenario={SCENARIO if TARGET == 'jwst' else '-'} package={PACKAGE.name} contract={CONTRACT.name}")

contract_release = Path(mc.load(CONTRACT)["mission"]["targets"][TARGET]["release"])
stage = Usd.Stage.Open(str(PACKAGE / "mission_scene_v3.usda"), Usd.Stage.LoadNone)
world = stage.GetPrimAtPath("/World")
with Usd.EditContext(stage, stage.GetSessionLayer()):
    world.GetVariantSets().GetVariantSet("target").SetVariantSelection(TARGET)
    if TARGET == "jwst":
        world.GetVariantSets().GetVariantSet("scenario").SetVariantSelection(SCENARIO)
composed = {Path(layer.realPath) for layer in stage.GetUsedLayers() if layer.realPath}


def position(path: str) -> Gf.Vec3d:
    """World position of a prim's origin."""
    return Gf.Vec3d(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())


standoff = float(stage.GetPrimAtPath("/World/Zones/StandoffShell").GetAttribute("radius").Get())
keep_out = float(stage.GetPrimAtPath("/World/Zones/KeepOutShell").GetAttribute("radius").Get())
inspector_range = (position("/World/Inspector") - position("/World/Zones/StandoffShell")).GetLength()
print(f"outputs: contract_release={contract_release.parents[2].name}/{contract_release.parent.name} composed={contract_release in composed} inspector_range_m={inspector_range:.3f} standoff_m={standoff:.3f} keep_out_m={keep_out:.3f} margin_m={inspector_range - keep_out:.3f}")

damages = pd.DataFrame()
if TARGET == "jwst" and SCENARIO != "healthy":
    scene = pd.read_csv(PACKAGE / "SCENARIOS.csv").set_index("variant").loc[SCENARIO, "scene"]
    labels = pd.read_csv("/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v2/labels/damage_labels.csv")
    damages = labels[(labels["scene"] == scene) & labels["drawn"].astype(bool)]
    print(f"outputs: scenario scene={scene} drawn_damages={len(damages)} families={damages.groupby('family_class').size().to_dict()}")

criteria = {
    "composes the release the contract names": contract_release in composed,
    "inspector on the standoff shell (1 ppm)": math.isclose(inspector_range, standoff, rel_tol=1e-6),
    "inspector outside the keep-out shell": inspector_range > keep_out,
    "scenario carries drawn damage": TARGET != "jwst" or SCENARIO == "healthy" or len(damages) > 0,
}
for name, passed in criteria.items():
    print(f"  {'PASS' if passed else 'FAIL'} {name}")
print(f"acceptance: {'ACCEPTED' if all(criteria.values()) else 'REFUSED'} {sum(criteria.values())}/{len(criteria)}")
```

The same block pointed at `mission_scene` v2 is refused for Roman on its first criterion: v2 composes `roman_inspect_scene` v3, and contract v1.3 names v4 (D-apmc5-604), which is why v3 was published.

## 4. Limits

- **Scenarios on JWST only:** Roman publishes no anomaly set, so its target variant carries no `scenario` set.
- **Placement:** the inspector sits on the line from the shell centre to the primary mirror's bound centre, which on Roman v4 lies 0.973 m from the shell centre (`CHECKS.json` of the package); a consumer that needs a view along the optical axis derives it from the release's own frames, not from the inspector's placement.
- **Rendering:** opening the stage unloaded is CPU work; rendering it goes through Slurm, as the consumer pilot `mission_scene_consumer_v1` does.
