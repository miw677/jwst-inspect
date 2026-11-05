#!/usr/bin/env python3
"""Assemble the relocatable inspector_microsat_v2 package for Group 3 from an accepted candidate and its retained evidence, verify it from a relocated copy, and write the manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import yaml
from pxr import Usd, UsdGeom, UsdShade, UsdUtils

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))

from dtlib import scratch  # noqa: E402
from observatory.common import knob  # noqa: E402
from observatory.inspector_fixtures import run_fixtures, write_frame_graph  # noqa: E402

SCHEMA = "inspector-microsat-v2-package-v1"
STAGE_NAME = "inspector_microsat_v2.usd"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_tree(source: Path, destination: Path, *, suffixes: tuple[str, ...] | None = None) -> int:
    count = 0
    for path in sorted(source.rglob("*")):
        if not path.is_file() or (suffixes and path.suffix not in suffixes):
            continue
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        count += 1
    return count


def inspector_spec(engineering: dict) -> dict:
    """The G1-23 sensor and actuator sheet derived from the engineering record, every value with its basis."""
    camera = engineering["camera"]
    propulsion = engineering["propulsion"]
    return {
        "schema": "inspector-spec-v1",
        "qualification": engineering["qualification"],
        "frame": engineering["frame"],
        "mass": {"dry_kg": engineering["dry"]["mass_kg"], "initial_wet_kg": engineering["initial_wet"]["mass_kg"], "center_of_mass_wet_body_m": engineering["initial_wet"]["center_of_mass_body_m"], "inertia_wet_com_body_kg_m2": engineering["initial_wet"]["inertia_com_body_kg_m2"], "basis": "hollow-shell envelopes and lumped budgets; simulation assumption, not a measured spacecraft mass distribution"},
        "camera": {"reference_hardware": camera["reference_hardware"], "resolution_pixels": camera["resolution_pixels"], "pixel_pitch_m": camera["pixel_pitch_m"], "focal_length_m": camera["focal_length_m"], "maximum_rate_hz": camera["maximum_rate_hz"], "resolved": camera["resolved"], "intrinsics_pixels": camera["intrinsics_pixels"], "horizontal_fov_rad": camera["horizontal_fov_rad"], "vertical_fov_rad": camera["vertical_fov_rad"], "mounts": camera["mounts"], "unmodeled": camera["unmodeled"], "other_visible_sensors": camera.get("other_visible_sensors")},
        "actuators": {"cold_gas": {k: v for k, v in propulsion.items() if k not in ("thrusters", "wrench_matrix_about_initial_com")}, "thrusters": propulsion["thrusters"], "wrench_rank": propulsion["rank"], "transfer_engine": engineering.get("transfer_propulsion", {}).get("engine") if engineering.get("transfer_propulsion") else None},
        "stores": engineering["stores"],
        "exclusions": {"plume_half_angle_deg": propulsion["plume_half_angle_deg"], "safety": engineering["safety"]},
        "radiation_pressure": engineering.get("radiation_pressure"),
        "observable_fields": ["camera rgb at the declared mounts", "range from the declared lidar surrogate windows (geometry only, no certified channel)", "inertial attitude and rate estimates supplied by the consumer's estimator"],
        "truth_only_fields": ["exact relative state", "depth and segmentation buffers", "target telemetry"],
    }


def semantic_labels(design: dict) -> dict:
    return {"schema": "inspector-semantic-labels-v1", "label_attribute": "semantic:class", "labels_api_instance": "class", "group2_attribute": "semanticClass", "root_label": "inspector", "classes": sorted(design["semantic_classes"]), "groups": design["semantic_classes"]}


def relocated_check(stage_path: Path) -> dict:
    """Copy the stage and its textures into a temporary directory and prove it opens with only native MDL modules unresolved."""
    with tempfile.TemporaryDirectory(prefix="inspector_reloc_") as tmp:
        target = Path(tmp) / "pkg"
        shutil.copytree(stage_path.parent, target)
        copied = target / stage_path.name
        stage = Usd.Stage.Open(str(copied))
        if stage is None or stage.GetCompositionErrors():
            raise RuntimeError(f"relocated stage failed to open cleanly: {copied}")
        _, dependencies, unresolved = UsdUtils.ComputeAllDependencies(str(copied))
        external = [str(u) for u in unresolved if not (str(u).endswith(".mdl") and Path(str(u)).name.startswith(("OmniPBR", "OmniSurface")))]
        if external:
            raise RuntimeError(f"relocated stage has external dependencies: {external}")
        root = stage.GetPrimAtPath("/World/VeritasH")
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(root).ComputeAlignedRange()
        return {"opened": True, "meshes": sum(p.IsA(UsdGeom.Mesh) for p in stage.Traverse()), "materials": sum(p.IsA(UsdShade.Material) for p in stage.Traverse()), "resolved_dependencies": len(dependencies), "unresolved_native_mdl": sorted(str(u) for u in unresolved), "bounds_m": [[float(v) for v in box.GetMin()], [float(v) for v in box.GetMax()]], "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage), "up_axis": str(UsdGeom.GetStageUpAxis(stage))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True, help="accepted candidate directory (manifest.json inside)")
    parser.add_argument("--renders", type=Path, required=True, help="outputs/renders directory holding the baseline, candidate and judgement sets")
    parser.add_argument("--judgement", type=Path, default=None, help="appearance judgement directory (judgement.json and sheets); defaults to <renders>/judgement")
    parser.add_argument("--candidate-label", required=True)
    parser.add_argument("--baseline-label", required=True)
    parser.add_argument("--fixtures", type=Path, required=True, help="physics fixture receipt directory (result.json, frame_graph.*)")
    parser.add_argument("--inputs", type=Path, required=True, help="attempt inputs/supplied directory with manifest.csv")
    parser.add_argument("--measurements", type=Path, required=True, help="reference_measurements.csv")
    parser.add_argument("--out", type=Path, required=True, help="package directory under the account's session root or private scratch (/data/scratch2/<user>/ or /data/scratch/<user>/)")
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--notebook-set", type=Path, default=None, help="executed notebook directory (ipynb, html, pdf) to include")
    parser.add_argument("--agent-log", type=Path, default=None)
    parser.add_argument("--receiving-load", type=Path, default=None, help="Group 3 receiving-load receipt to file under provenance/")
    parser.add_argument("--buffers-for", default=os.environ.get("INSPECTOR_PACKAGE_BUFFER_SETS", "candidate/mission"), help="comma-separated render sets whose raw buffers ship in the package; the others ship png, sidecars and a digest record of the buffers retained in the attempt")
    args = parser.parse_args()
    buffer_sets = {s.strip() for s in args.buffers_for.split(",") if s.strip()}
    started = time.perf_counter()
    out = args.out.resolve()
    sessions = Path(str(knob("OBS_LAUNCH_EXECUTIONS", f"/data/shared/ov-cache/observatory-sessions/{os.environ.get('USER', '')}"))).resolve()
    if not any(out.is_relative_to(allowed) for allowed in (sessions, *scratch.private_scratches(os.environ.get("USER", "")))):
        raise SystemExit(f"package root must sit under the account's session root {sessions} or private scratch tree: {out}")
    if out.exists():
        raise SystemExit(f"use a fresh package directory: {out}")
    out.mkdir(parents=True)
    candidate = args.candidate.resolve()
    manifest = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in ((manifest["stage"], manifest["stage_sha256"]), (manifest["engineering"], manifest["engineering_sha256"])):
        if sha256(candidate / name) != digest:
            raise SystemExit(f"candidate file changed since its manifest: {name}")
    judgement_dir = args.judgement or args.renders / "judgement"
    judgement = json.loads((judgement_dir / "judgement.json").read_text(encoding="utf-8"))
    if judgement["status"] != "PASSED":
        raise SystemExit("appearance judgement did not pass; the package is not assembled from an unaccepted candidate")
    for set_dir in (args.renders / args.candidate_label / "mission", args.renders / args.candidate_label / "alternate", args.renders / args.baseline_label / "mission"):
        verdict = json.loads((set_dir / "capture_verdict.json").read_text(encoding="utf-8"))
        if verdict["status"] != "PASSED":
            raise SystemExit(f"capture verdict not passed: {set_dir}")
    print(f"[PACKAGE start] candidate={candidate.name} out={out}", flush=True)
    # stage and textures
    shutil.copy2(candidate / manifest["stage"], out / STAGE_NAME)
    textures = copy_tree(candidate / "textures", out / "textures")
    # engineering, spec, frames, labels
    engineering = json.loads((candidate / "engineering.json").read_text(encoding="utf-8"))
    shutil.copy2(candidate / "engineering.json", out / "engineering.json")
    shutil.copy2(candidate / "engineering_v4_comparison.json", out / "engineering_v4_comparison.json")
    (out / "inspector_spec.yaml").write_text(yaml.safe_dump(inspector_spec(engineering), sort_keys=False), encoding="utf-8")
    design = json.loads((candidate / "design.json").read_text(encoding="utf-8"))
    (out / "semantic_labels.json").write_text(json.dumps(semantic_labels(design), indent=2) + "\n", encoding="utf-8")
    write_frame_graph(out / "engineering.json", out)
    fixtures = run_fixtures(out / "engineering.json", out / "physics" / "fixtures.json")
    if not fixtures["passed"]:
        raise SystemExit("physics fixtures failed on the packaged engineering record")
    # design and materials
    (out / "design").mkdir()
    shutil.copy2(candidate / "design.json", out / "design" / "inspector_design_v2.json")
    shutil.copy2(candidate / "materials.json", out / "design" / "inspector_materials_v2.json")
    shutil.copy2(candidate / "materials_summary.json", out / "design" / "materials_summary.json")
    shutil.copy2(candidate / "geometry.json", out / "design" / "geometry.json")
    shutil.copy2(args.measurements, out / "design" / "reference_measurements.csv")
    if args.measurements.with_suffix(".json").is_file():
        shutil.copy2(args.measurements.with_suffix(".json"), out / "design" / "reference_measurements.json")
    # validation renders: png, sidecars, labels, reports, verdicts, npy buffers
    render_files = 0
    for label, sets in ((args.candidate_label, ("mission", "alternate")), (args.baseline_label, ("mission",))):
        for set_name in sets:
            source = args.renders / label / set_name
            role = "candidate" if label == args.candidate_label else "baseline"
            target = out / "validation_renders" / role / set_name
            with_buffers = f"{role}/{set_name}" in buffer_sets
            render_files += copy_tree(source, target, suffixes=(".png", ".json", ".npy") if with_buffers else (".png", ".json"))
            if not with_buffers:
                retained = [{"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in sorted(source.glob("*.npy"))]
                (target / "buffers_retained.json").write_text(json.dumps({"schema": "inspector-buffers-retained-v1", "set": f"{role}/{set_name}", "note": "raw annotator buffers retained in the attempt root, not shipped; png and sidecars describe them", "buffers": retained}, indent=2) + "\n", encoding="utf-8")
                print(f"[PACKAGE buffers] set={role}/{set_name} retained_in_attempt={len(retained)} bytes={sum(r['bytes'] for r in retained)}", flush=True)
    render_files += copy_tree(judgement_dir, out / "validation_renders" / "judgement")
    # provenance
    (out / "provenance").mkdir()
    shutil.copy2(args.inputs / "manifest.csv", out / "provenance" / "supplied_inputs.csv")
    for name in ("reference_front.jpg", "reference_oblique.jpg"):
        shutil.copy2(args.inputs / name, out / "provenance" / name)
    shutil.copy2(args.attempt / "attempt.json", out / "provenance" / "attempt.json")
    if args.agent_log and args.agent_log.is_file():
        shutil.copy2(args.agent_log, out / "provenance" / args.agent_log.name)
    if args.receiving_load and args.receiving_load.is_file():
        shutil.copy2(args.receiving_load, out / "provenance" / "group3_receiving_load.json")
    if args.notebook_set and args.notebook_set.is_dir():
        copy_tree(args.notebook_set, out / "notebook", suffixes=(".ipynb", ".html", ".pdf", ".json"))
    relocation = relocated_check(out / STAGE_NAME)
    readme = f"""# Inspector Microsat v2

Standalone inspector microsatellite asset for the JWST-Inspect benchmark (G1-08), rebuilt from the supplied VERITAS H reconstruction on a preserved engineering skeleton. Metres, Z up, +Y optical front. Vehicle root `/World/VeritasH`; the stage's default prim is `/World`.

## Contents

- **`{STAGE_NAME}`:** flattened relocatable stage; textures resolve from `./textures/`; the only unresolved dependencies are the renderer's native `OmniPBR`, `OmniPBR_ClearCoat` and `OmniSurface` MDL modules.
- **`engineering.json`:** mass, inertia, stores, thrusters, transfer engine, camera mounts and body bounds in the shared derived schema, re-derived from the rebuilt stage (`geometry_provenance.derivation` {engineering['geometry_provenance']['derivation']}: the rear arrays, the floodlights with their photometry, thermal budget and electrical power model, and the axial thrusters embedded in the arm ends with their side exhausts); `engineering_v4_comparison.json` records every numerical equality with the record of the unchanged source.
- **`inspector_spec.yaml`:** G1-23 sensor and actuator sheet derived from the engineering record, with observable and truth-only fields named.
- **`frame_graph.json`, `frame_graph.md`:** body frame, pivots, camera mounts and thruster heads.
- **`semantic_labels.json`:** the label attribute, labels API instance and class list authored on component groups.
- **`physics/fixtures.json`:** zero-gravity, constant-force and constant-torque fixtures with convergence, inertia admissibility and six-axis wrench authority.
- **`validation_renders/`:** path-traced sets at 1920x1080 and 128 spp for the candidate (mission and changed-light suns) and the unchanged baseline, with `capture_sidecar_v2` sidecars, capture reports, verdicts and the appearance judgement with contact sheets. Raw annotator buffers ship for the candidate mission set; the other sets carry png, sidecars and `buffers_retained.json` naming the buffers kept in the attempt root with their digests.
- **`design/`:** the design specification with a basis for every dimension, the material families, the geometry record and the reference measurements.
- **`provenance/`:** supplied inputs with hashes, the two reference renders, the attempt record, the Group 3 receiving-load receipt from their Isaac Sim container, and the agent log.

## Load

```python
from pxr import Usd
stage = Usd.Stage.Open("{STAGE_NAME}")
vehicle = stage.GetPrimAtPath("/World/VeritasH")
```

Reference the stage under your own parent prim and scale with your stage's metres per unit. The observatory demo composes it through `observatory.veritas_asset.compose_veritas(stage, parent_path, manifest)` with the retained candidate manifest.

## Limitations

- The exterior is an image-derived design: dimensions carry `source_envelope`, `reference_ratio` or `design_assumption` bases in `design/inspector_design_v2.json`; none is measured hardware.
- Mass and inertia are hollow-shell envelopes plus lumped budgets, a simulation assumption.
- Lens, lidar and display surfaces are opaque reflective surrogates; no transmission, spectral response or emission is modelled.
- Metal blanket colours come from the published measured optical-constant tables; every other material is an appearance assumption and says so on its prim.
- Camera mounts are the two navigation heads on the +Y face; the multispectral and rear navigation housings are geometry only.
- The transfer engine, its tank and the propellant load are declared budgets for the recorded mission, not sized for this vehicle; transfer propulsion is outside this package's scope (D-apmc5-029).
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    files = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            files.append({"path": str(path.relative_to(out)), "bytes": path.stat().st_size, "sha256": sha256(path)})
    package = {
        "schema": SCHEMA,
        "name": "inspector_microsat_v2",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": STAGE_NAME,
        "vehicle_path": "/World/VeritasH",
        "candidate": {"directory": str(candidate), "cache_key": manifest["cache_key"], "stage_sha256": manifest["stage_sha256"], "engineering_sha256": manifest["engineering_sha256"], "mesh_count": manifest["mesh_count"], "material_count": manifest["material_count"], "triangle_count": manifest["triangle_count"]},
        "attempt": str(args.attempt),
        "judgement_status": judgement["status"],
        "fixtures_passed": fixtures["passed"],
        "relocated_check": relocation,
        "textures": textures,
        "render_files": render_files,
        "buffer_sets_shipped": sorted(buffer_sets),
        "files": files,
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    (out / "manifest.json").write_text(json.dumps(package, indent=2) + "\n", encoding="utf-8")
    print(f"[PACKAGE done] out={out} files={len(files)} textures={textures} render_files={render_files} relocated_meshes={relocation['meshes']} elapsed_s={package['elapsed_s']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
