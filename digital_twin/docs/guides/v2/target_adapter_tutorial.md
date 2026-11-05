# Target Adapter Tutorial

How a target is declared, how the frozen schema checks it, and what changes when the target is Roman instead of JWST.

## Contents

- [1. The Layer](#1-the-layer)
- [2. Checking A Target](#2-checking-a-target)
- [3. Swapping To Roman](#3-swapping-to-roman)
- [4. Adding A Target](#4-adding-a-target)
- [5. Evaluation Configurations](#5-evaluation-configurations)
- [6. Discrepancy Disclosures](#6-discrepancy-disclosures)

## 1. The Layer

A target is `config/targets/<target>/target.yaml`: a `layer: target` file of knobs, each overridable at runtime as `DT_<NAME>`, plus the files it names. `interface/v2/target_adapter_schema_v1_2.yaml` says which keys every target declares and which are target-specific.

```python
from pathlib import Path
import yaml

schema = yaml.safe_load(Path("interface/v2/target_adapter_schema_v1_2.yaml").read_text(encoding="utf-8"))
for target in ("jwst", "roman"):
    layer = yaml.safe_load(Path(f"config/targets/{target}/target.yaml").read_text(encoding="utf-8"))
    required = [key for section in schema["sections"].values() for key in section.get("required", [])]
    missing = [key for key in required if key not in layer["knobs"]]
    print(f"{target}: knobs={len(layer['knobs'])} required={len(required)} missing={missing}")
```

## 2. Checking A Target

The release gate's `target_adapter` check judges a target's layer against the schema and the release's own scene contract, whose component counts the layer's shape bars must match, row by row, each with its expected value, measurement and threshold.

```python
from pathlib import Path
from programs import target_adapter_check

release = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2")
result = target_adapter_check.check_target("jwst", root=Path("."), contract=next(release.glob("scene_contract*.yaml")))
print(f"passed={result['passed']} rows={len(result['rows'])}")
for row in result["rows"]:
    print(f"  {row['check']} {row['status']} measured={str(row['measured'])[:120]}")
```

## 3. Swapping To Roman

The same chain and the same checks run on Roman by changing `DT_TARGET`; nothing in shared code names a telescope's counts. The block below runs the `target_adapter` check on the published Roman v4 release and prints which rows, if any, fail. Roman v4's release gate run passed it with the other judged checks (sealed record `records/runs/reuse_reproduction/target_build_v1__20261011T012911Z__apmc5__9b9b89`, `reports/named_checks.json` of run `20261011T132658Z_release_gate_v1_full`).

```python
from pathlib import Path
from programs import target_adapter_check

release = Path("/data/shared/assets/digital_twin/roman_inspect_scene/versions/v4")
result = target_adapter_check.check_target("roman", root=Path("."), contract=next(release.glob("scene_contract*.yaml")))
print(f"roman passed={result['passed']} failing={[r['check'] for r in result['rows'] if r['status'] == 'FAIL']}")
```

## 4. Adding A Target

- **Layer:** copy `config/targets/roman/target.yaml`, set every required key from the schema, and keep target-specific counts in the layer.
- **Sources:** download and record the raw inputs with their sha256 and retrieved-at time before any build.
- **Build:** run `sbatch/run_pipeline.sbatch` with `DT_TARGET=<target>` per `docs/guides/run_pipeline.md`, then the release gate.

## 5. Evaluation Configurations

Task card G1-25 hands Groups 2 and 3 two Roman transfer configurations; they own the training and test isolation and every learned-model result.

- **Untouched:** `config/targets/roman/eval_untouched.yaml`, models and policies trained and selected on JWST run on Roman exactly as frozen, reading only the contract's policy-observable and sensor-estimated fields.
- **Limited adaptation:** `config/targets/roman/eval_limited_adaptation.yaml`, the same environment with consumer-owned parameters updated on a declared Roman adaptation pool; the budget is the consumer's, and Group 1 sets none.
- **One environment:** both files carry the same `environment` block and `environment_sha256`: the contract's `transfer` scenario, the pinned release, the inspector and camera of the nominal scenario, the encounter quantities, the zone shells against the contract's clearance floor, the dynamics, trajectory and attitude basis, the shape bars and the taxonomy crosswalk.
- **Regenerate, never edit:** `tools/build_transfer_configs.py` writes both from `config/targets/roman/transfer_evaluation.yaml` and their sources, and `tests/test_transfer_configs.py` fails when a committed file no longer equals its regeneration.

```bash
python tools/build_transfer_configs.py --check
```

The run of record and what the derivation found are in `docs/findings/g1_25_roman_transfer_validation.md`.

## 6. Discrepancy Disclosures

Read `docs/findings/roman_source_discrepancy_card.md` before using the Roman asset. Each recorded deviation from a published figure is scored against the model's own measured extent and reported beside the published value, never rescaled away (D-164); the configs carry the same rows under `environment.caveats.recorded_deviations`.
