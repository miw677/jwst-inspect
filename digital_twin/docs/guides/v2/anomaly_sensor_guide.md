# Anomalies And Sensors Guide

The damaged JWST scenes, what each label means for a detector, the fault pack built from them, and the inspector cameras that observe them.

## Contents

- [1. The Anomaly Scenes](#1-the-anomaly-scenes)
- [2. Visibility States](#2-visibility-states)
- [3. The Fault Pack](#3-the-fault-pack)
- [4. The Inspector Cameras](#4-the-inspector-cameras)
- [5. Limits](#5-limits)

## 1. The Anomaly Scenes

`jwst_anomaly_scenes` holds single-damage scenes and the combined flagship, each with its truth document, masks and a labels table. A damage's `label_id` carries to the row describing the same damage in a later release or is retired, never reused for another damage: 67 of v1's 70 ids carry to v2 and 3 are retired (`docs/findings/jwst_anomaly_scenes_v2_finding.md`).

```python
import pandas as pd

labels = pd.read_csv("/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v2/labels/damage_labels.csv")
print(f"damages={len(labels)} drawn={int(labels['drawn'].sum())} scenes={labels['scene'].nunique()}")
print(labels.groupby("family_class").size().to_dict())
```

## 2. Visibility States

Each matched healthy and damaged capture gets one state: `visible`, `marginal`, `unresolved`, `below_resolution`, `occluded` or `out_of_frame`. Only `visible` is an image-only positive. `marginal` marks a damage whose verdict flips across repeated renders or whose contrast sits within the repeat spread of the threshold, and it is neither a positive nor a negative. An RGB difference outside the opening is not a label: on the tears it comes from the film's detail normal map on the cut mesh (`research/studies/semantics_zones_anomalies/protocols/tear_shading_probe_v1.md`).

```python
from dtlib import fault_pack as fp

for status in fp.VISUAL_STATES:
    label = fp.visual_label({"id": "example", "purpose": "closeup", "detectability": {"status": status, "projected_footprint_px": 40.0, "resolvable_threshold_px": 2.0, "contrast_pixels": 10, "damage_pixels": 40}})
    print(f"{status}: observable_positive={label['observable_positive']} image_only_eligible={label['image_only_eligible']}")
```

## 3. The Fault Pack

`fault_pack` v3 holds the families, gates, masks and healthy and damaged pairs, built from the sealed records of the v2 scenes and their sealed render buffers. A gate row marked non-gating is reported and decides nothing; the three gating rows that fail are the named gaps `docs/findings/fault_pack_v3_finding.md` section 4 lists (D-apmc5-372, D-apmc5-379).

```python
import json
from pathlib import Path
import pandas as pd

pack = Path("/data/shared/assets/digital_twin/fault_pack/versions/v3")
gates = pd.read_csv(pack / "tables/validation_gates.csv")
gating = gates[gates["gating"].astype(bool)]
print(f"families={len(pd.read_csv(pack / 'tables/fault_families.csv'))} gating_passed={int(gating['pass'].sum())}/{len(gating)} non_gating={len(gates) - len(gating)} masks={len(pd.read_csv(pack / 'tables/spatial_masks.csv'))} pairs={len(pd.read_csv(pack / 'tables/pairs.csv'))}")
print(f"gating rows that fail: {gating.loc[~gating['pass'].astype(bool), 'gate'].tolist()}")
print(f"built at {json.loads((pack / 'REPRODUCE.json').read_text(encoding='utf-8'))['commit'][:12]}")
```

## 4. The Inspector Cameras

`interface/v2/inspector_spec_v1_1.yaml` is the frozen G1-23 sheet: the visible navigation cameras, the LWIR thermal camera and the star tracker, each with its source. `interface/v2/pixel_footprint_v1_1.csv` gives the footprint per range.

```python
from pathlib import Path
import pandas as pd
from dtlib import inspector_spec as spec_lib

spec = spec_lib.load(Path("interface/v2/inspector_spec_v1_1.yaml"))
print(f"status={spec['status']} sensors={sorted(spec['sensors'])}")
print(pd.read_csv("interface/v2/pixel_footprint_v1_1.csv")[["range_m", "footprint_m", "thermal_footprint_m"]].to_string(index=False))
```

## 5. Limits

- **UV:** not modelled; the specification defines no UV camera.
- **Tears:** the cut film shades differently from the healthy film under its detail normal map; the masks mark the opening only.
- **Path tracing:** renders are not bit-reproducible, so a label at the threshold carries render-noise uncertainty, which the `marginal` state names.
