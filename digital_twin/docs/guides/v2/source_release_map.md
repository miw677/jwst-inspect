# Sources And Releases Map

Where every current Group 1 deliverable and every raw source lives, how to pin them, how to regenerate a release, how the release gate's named checks judge it, and what a rebuild costs.

## Contents

- [1. Current Deliverables](#1-current-deliverables)
- [2. Pinning](#2-pinning)
- [3. Raw Sources](#3-raw-sources)
- [4. Regenerating](#4-regenerating)
- [5. Named Checks](#5-named-checks)
- [6. Reading A Failed Check](#6-reading-a-failed-check)
- [7. Compute And Storage](#7-compute-and-storage)

## 1. Current Deliverables

`/data/shared/assets/CURRENT.csv` names the current version of every deliverable, with whether its commit is on canonical main.

```python
import pandas as pd

current = pd.read_csv("/data/shared/assets/CURRENT.csv")
mine = current[current["group"] == "digital_twin"][["deliverable", "current_version", "pin_path"]]
print(mine.to_string(index=False))
```

## 2. Pinning

A run record cites the pinned version path and the digest of its `PUBLICATION_MANIFEST.csv`, never `current/`. The block checks that each version the guides pin is the current one.

```python
import hashlib
from pathlib import Path
import pandas as pd

current = pd.read_csv("/data/shared/assets/CURRENT.csv").set_index("deliverable")["current_version"]
for deliverable, version in (("jwst_inspect_scene", "v2"), ("roman_inspect_scene", "v4"), ("inspector_microsat", "v2"), ("mission_scene", "v3")):
    root = Path(f"/data/shared/assets/digital_twin/{deliverable}/versions/{version}")
    digest = hashlib.sha256((root / "PUBLICATION_MANIFEST.csv").read_bytes()).hexdigest()
    print(f"{root} manifest_sha256={digest[:16]} current={current[deliverable] == version}")
```

## 3. Raw Sources

Every external input a target is built from lives under `/data/shared/raw`, listed in `/data/shared/raw/manifest.csv` with its size, sha256, source URL and retrieval time. A target layer names its raw inputs as knobs whose values sit under `/data/shared/raw`, so changing a source is a configuration change, never a code change.

- **New sources:** a fetch tool reads its source list as data and writes a private intake with each file's digest; for Roman's commissioning model that is `tools/fetch_roman_commissioning_sources.py` reading `config/targets/roman/commissioning_sources.yaml`. The administrator installs an intake under `/data/shared/raw` with `tools/install_raw_intake.py`.
- **Citations and licences:** `data/sources/` and each source list record where a file came from and under what licence.
- **A substitution to know:** Roman's `EPHEMERIS_DIR` still names `/data/shared/raw/jwst_ephemeris`, a stand-in its knob note records from before Roman's own Horizons tables were staged under `/data/shared/raw/roman_ephemeris`.

The block lists each target's raw inputs and checks that every one is in the raw manifest with the size the manifest records.

```python
from pathlib import Path
import pandas as pd
import yaml

manifest = pd.read_csv("/data/shared/raw/manifest.csv")
print(f"raw files={len(manifest)} datasets={manifest['dataset'].nunique()} bytes={int(manifest['bytes'].sum()):,}")
listed = {f"/data/shared/raw/{rel}": int(size) for rel, size in zip(manifest["relpath"], manifest["bytes"])}
for target in ("jwst", "roman"):
    knobs = yaml.safe_load(Path(f"config/targets/{target}/target.yaml").read_text(encoding="utf-8"))["knobs"]
    raw = {name: str(knob["value"]) for name, knob in knobs.items() if str(knob.get("value", "")).startswith("/data/shared/raw/")}
    files = {name: value for name, value in raw.items() if Path(value).is_file()}
    unlisted = [name for name, value in files.items() if listed.get(value) != Path(value).stat().st_size]
    print(f"{target}: raw knobs={len(raw)} files={len(files)} folders={len(raw) - len(files)} not_in_manifest_or_size_differs={unlisted}")
```

## 4. Regenerating

Each version's `REPRODUCE.json` names the canonical commit, the entry point a clean clone runs, the environment, its inputs and the run record.

```python
import json
from pathlib import Path

reproduce = json.loads(Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/REPRODUCE.json").read_text(encoding="utf-8"))
print(f"commit={reproduce['commit'][:12]} environment={str(reproduce['environment'])[:80]}")
print(f"entry_point={reproduce['entry_point'][:240]}")
```

`docs/guides/reproduce_shared_assets.md` gives the steps, and `tools/compare_rebuilt_package.py` compares a rebuild with the published version file by file.

## 5. Named Checks

The release gate's named checks judge a release: target adapter, telemetry schema, fault truth, mission frames and provenance. On the published releases JWST v2 passes 5 of 5 and Roman v4 passes 4 of 4 judged checks, fault truth not being judged because Roman publishes no anomaly set. Each verdict is retained in its release gate run's `reports/named_checks.json`:

- **JWST v2:** sealed record `records/runs/reuse_reproduction/target_build_v1__20261011T024340Z__apmc5__b9880e`, run `20261011T092321Z_release_gate_v1_full`, with the rebuilt root byte identical to the published one (`docs/findings/gate09_proof_finding.md`).
- **Roman v4:** sealed record `records/runs/reuse_reproduction/target_build_v1__20261011T012911Z__apmc5__9b9b89`, run `20261011T132658Z_release_gate_v1_full`, the staged copy that became `roman_inspect_scene/versions/v4` (request 197).

The block below runs `mission_frames` on JWST v2, and the target adapter tutorial runs `target_adapter` on JWST v2 and Roman v4.

```python
from pathlib import Path
from programs import mission_frames_check

assets = Path("/data/shared/assets/digital_twin")
result = mission_frames_check.check_release("jwst", root=Path("."), release_root=assets / "jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda", frame_graph=assets / "frame_reference/versions/v1/interface/frame_graph.json")
print(f"mission_frames passed={result['passed']} contract={result['contract']}")
for row in result["rows"]:
    print(f"  {row['check']} {row['status']}")
```

## 6. Reading A Failed Check

Every row a named check prints has the same fields, from `dtlib.gaterows`: the row's `check` name, what was `expected`, what was `measured`, the `threshold` it was judged against, its `status`, and a `detail` list of the individual items behind a failure.

- **PASS:** the row was judged and met its threshold.
- **FAIL:** the row was judged and missed it. Compare `measured` with `expected`, then read `detail` for the items that differ.
- **BLOCKED:** the row could not be judged because an input it needs was unusable, such as a missing file. It stops the check exactly as a FAIL does, so fix the input first and rerun.
- **REPORTED:** the row records a value without judging it, such as a directory count. It never decides the check.

A check passes only when it judged at least one row and every judged row passed. The `passed` value in the result is that verdict, and the check's command-line entry point exits non-zero when it is false, unless `--allow-fail` is given for a dry run. In the combined report of `programs.named_checks`, a check whose every row is REPORTED is `NOT_JUDGED`, as fault truth is on Roman; the release is green when every judged check passes.

To act on a failure:

1. Find the rows whose status is not PASS or REPORTED.
2. Read each row's `measured` and `detail` against its `expected`, and decide whether the release or the contract is wrong.
3. Fix the source and republish as a new version. A published version is never edited.
4. Rerun the check against the new version.

## 7. Compute And Storage

- **Target build:** the eight-stage chain's green stages took 4,691 s for JWST v2 on September 28 (record `target_build_v1__20260928T192814Z__apmc5__26d016`) and 28,044 s for the GATE-09 rebuild of JWST v2 on October 11 (record `target_build_v1__20261011T024340Z__apmc5__b9880e`), while the power governor held the admin card at 150 to 174 W (`docs/findings/gate09_proof_finding.md` section 6). Roman v4's took 15,562 s (record `target_build_v1__20261011T012911Z__apmc5__9b9b89`). Each figure is the sum of `elapsed_s` over the green rows of the record's `attempt/outputs/runs/ledger.csv`, and validation renders are the largest stage in all three.
- **Peak memory:** the release gate stage peaked at 35,900 MiB device-wide on the September 28 JWST run (`compute_samples.parquet` of its `release_gate_v1` run), which sets a 13-slice allocation.
- **Storage:** a sealed target build holds 19.6 GB for JWST v2 on September 28, 36.3 GB for the October 11 rebuild, whose notebook exports re-rendered captures, and 19.8 GB for Roman v4 (the byte totals of each record's `manifest.csv`). An attempt is larger than its sealed record, which leaves bulk buffers out; size the scratch root before a build.
