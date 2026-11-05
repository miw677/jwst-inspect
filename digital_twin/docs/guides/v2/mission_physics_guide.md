# Mission Physics Guide

What the mission contract, the frame reference, the inspector's dynamics fixtures and the thermal model establish, and what each leaves out.

## Contents

- [1. The Mission Contract](#1-the-mission-contract)
- [2. Frames And Time](#2-frames-and-time)
- [3. Inspector Dynamics](#3-inspector-dynamics)
- [4. Thermal Model](#4-thermal-model)
- [5. What Is Not Claimed](#5-what-is-not-claimed)

## 1. The Mission Contract

`interface/v2/mission_contract_v1_3.yaml` is the frozen G1-21 contract; v1.3 names `roman_inspect_scene` v4 and excludes v3 from transfer (D-apmc5-604). Every quantity cites the file and key it is read from, and `dtlib.mission_contract` refuses a value that differs from its source.

```python
from pathlib import Path
from dtlib import mission_contract as mc

contract = mc.load(Path("interface/v2/mission_contract_v1_3.yaml"))
report = mc.validate(contract, Path("."))
print(f"version={contract['version']} status={contract['status']} frozen_on={contract['frozen_on']}")
print(f"problems={len(report['problems'])} scenarios={report['verdict']['scenarios']} instantiable={report['verdict']['instantiable']}")
print(f"targets={ {k: v.get('release') for k, v in contract['mission']['targets'].items()} }")
```

## 2. Frames And Time

The published frame reference carries the frame graph every group places assets with; each target's release frame hangs from it through a calibration in `data/calibration/`.

```python
import json
from pathlib import Path

graph = json.loads(Path("/data/shared/assets/digital_twin/frame_reference/versions/v1/interface/frame_graph.json").read_text(encoding="utf-8"))
frames = graph.get("frames", [])
print(f"frames={len(frames)}")
for frame in frames[:12]:
    print(f"  {frame['name']} parent={frame.get('parent')}")
```

## 3. Inspector Dynamics

The inspector's physics fixtures compare PhysX against closed-form answers for zero gravity, constant force and constant torque, and the step ladder shows how momentum drift grows with the physics rate. The finding recommends stepping PhysX at 60 Hz.

```python
from pathlib import Path

finding = Path("research/studies/inspector_physics/findings/force_attitude_dynamics_v1.md").read_text(encoding="utf-8")
for line in finding.splitlines():
    if line.startswith("- **") and ("bar" in line.lower() or "momentum" in line.lower() or "60 hz" in line.lower()):
        print(line[:300])
```

## 4. Thermal Model

The published lumped thermal model gives each sunshield layer's temperature under the selected boundary case; its package carries the sources and a reproduction recipe.

```python
import json
from pathlib import Path

package = Path("/data/shared/assets/digital_twin/thermal_model/versions/v1")
reproduce = json.loads((package / "REPRODUCE.json").read_text(encoding="utf-8"))
print(f"thermal_model commit={reproduce['commit'][:12]} run_record={reproduce['run_record']}")
print(f"files={sorted(p.name for p in package.iterdir())[:12]}")
```

## 5. What Is Not Claimed

- **Transfer:** the VERITAS transfer is a replay of archived trajectories, not a navigation solution; the contract's exclusions say so.
- **Hardware:** the inspector's geometry is image-derived and its mass is lumped budgets; no fixture certifies flight hardware.
- **Plumes:** the plume exclusion cone is a design assumption without CFD or contamination validation.
