import argparse
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

study = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dtlib import scratch
from observatory.build import build_paths, build_stage
from observatory.common import atomic_json, knob, sha256, utc
from observatory.ephemeris import Reference
from observatory.launching import digest, manifest_closure, publish_scene_selection, revalidate_scene_reference_paths, scene_dependencies

CANDIDATE_SCHEMA = "observatory-scene-adapter-validation-v1"
# the retained source outputs a scene build reads and must leave untouched: the original stage, its configuration and camera, the reference-path archive, the verified target assets and every terrain artifact
FIXITY_ROOTS = (
    "solar_system_observatory.usdc",
    "config.json",
    "camera.json",
    "scene_manifest.json",
    "reference_paths.npz",
    "reference_paths.json",
    "assets",
    "terrain",
)


def fixity(root):
    rows = []
    outputs = Path(root) / "outputs"
    for name in FIXITY_ROOTS:
        path = outputs / name
        if path.is_file():
            files = [path]
        elif path.is_dir():
            files = sorted(p for p in path.rglob("*") if p.is_file())
        else:
            continue
        for file in files:
            stat = file.stat()
            rows.append({"path": str(file), "sha256": sha256(file), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    return rows


def run(command, log, cwd, environment=None):
    print(f"Scene candidate running {' '.join(str(part) for part in command)}", flush=True)
    with Path(log).open("w") as stream:
        result = subprocess.run(
            [str(part) for part in command], cwd=str(cwd), env={**os.environ, **(environment or {})}, stdout=stream, stderr=subprocess.STDOUT
        )
    return result.returncode




def candidate(args):
    """Build, test and select a scene candidate under the scene adapter protocol: fixity of the retained source outputs before and after the build, the scene source tests against the candidate, then selection with retained native target-composition evidence."""
    root = Path(args.attempt).resolve()
    interpreter = args.interpreter or root / "venv/bin/python"
    candidate = root / "outputs/validation/scene_adapter" / uuid.uuid4().hex
    scene = candidate / "scene"
    scene.mkdir(parents=True)
    print(f"Scene candidate {candidate} reason={args.reason}", flush=True)
    before = fixity(root)
    atomic_json(candidate / "source_fixity_before.json", before)
    build = [
        interpreter,
        study / "tools/observatory/build_scene.py",
        "--attempt",
        root,
        "--assets-directory",
        Path(args.assets_directory).resolve(),
        "--output-directory",
        scene,
        "--stage-only",
    ]
    build_rc = run(build, candidate / "build.log", study)
    after = fixity(root)
    atomic_json(candidate / "source_fixity_after.json", after)
    unchanged = sum(1 for a, b in zip(before, after, strict=False) if a == b)
    if build_rc or len(before) != len(after) or unchanged != len(before):
        atomic_json(
            candidate / "result.json",
            {
                "schema": CANDIDATE_SCHEMA,
                "status": "failed",
                "build_returncode": build_rc,
                "retained_source_files_unchanged": unchanged,
                "retained_source_files": len(before),
            },
        )
        raise SystemExit(f"scene candidate build failed rc={build_rc} unchanged={unchanged}/{len(before)}; see {candidate / 'build.log'}")
    manifest = json.loads((scene / "scene_manifest.json").read_text())
    tests = [interpreter, "-m", "unittest", "discover", "-s", "tests/observatory", "-p", "test_scene_sources.py", "-v"]
    environment = {"OBS_SCENE_VALIDATION_ROOT": str(candidate), "PYTHONPATH": str(study / "src")}
    tests_rc = run(tests, candidate / "tests.log", study, environment)
    log_text = (candidate / "tests.log").read_text()
    atomic_json(
        candidate / "commands.json",
        {"build": [str(p) for p in build], "tests": [str(p) for p in tests], "test_environment": environment, "working_directory": str(study)},
    )
    if tests_rc:
        atomic_json(candidate / "result.json", {"schema": CANDIDATE_SCHEMA, "status": "failed", "tests_returncode": tests_rc, "tests_log": str(candidate / "tests.log")})
        raise SystemExit(f"scene candidate tests failed; see {candidate / 'tests.log'}")
    configuration = root / "outputs/config.json"
    candidate_configuration = scene / "config.json"
    configuration_note = "unchanged"
    if sha256(configuration) != sha256(candidate_configuration):
        if not args.adopt_configuration:
            raise SystemExit(
                "the candidate configuration differs from outputs/config.json; rerun with --adopt-configuration to replace it (the previous file is kept beside the receipt)"
            )
        kept = candidate / "config.previous.json"
        kept.write_bytes(configuration.read_bytes())
        configuration.write_bytes(candidate_configuration.read_bytes())
        configuration_note = f"replaced; previous kept at {kept}"
        print(f"Scene candidate adopted configuration {candidate_configuration} over {configuration}; previous kept at {kept}", flush=True)
    select = [
        interpreter,
        study / "tools/observatory/build_scene.py",
        "--attempt",
        root,
        "--select-scene-manifest",
        scene / "scene_manifest.json",
        "--native-evidence",
        args.native_evidence.resolve(),
    ]
    select_rc = run(select, candidate / "select.log", study)
    if select_rc:
        raise SystemExit(f"scene selection failed; see {candidate / 'select.log'}")
    selection = json.loads((root / "outputs/scene_current.json").read_text())
    result = {
        "schema": CANDIDATE_SCHEMA,
        "status": "passed offline; native visual and consumer acceptance pending",
        "reason": args.reason,
        "utc": utc(),
        "stage": manifest["stage"],
        "stage_sha256": manifest["sha256"],
        "body_count": len(json.loads(candidate_configuration.read_text())["bodies"]),
        "root_terrain_tiles_retained": len(manifest.get("terrain_reuse", {}).get("tiles", [])),
        "retained_source_files_unchanged": unchanged,
        "test_count": log_text.count("... ok"),
        "tests_log": str(candidate / "tests.log"),
        "build_log": str(candidate / "build.log"),
        "commands": str(candidate / "commands.json"),
        "commands_sha256": sha256(candidate / "commands.json"),
        "scene_manifest": str(scene / "scene_manifest.json"),
        "scene_manifest_sha256": sha256(scene / "scene_manifest.json"),
        "source_fixity_before": str(candidate / "source_fixity_before.json"),
        "source_fixity_after": str(candidate / "source_fixity_after.json"),
        "configuration": configuration_note,
        "native_evidence": {"path": str(args.native_evidence.resolve()), "sha256": sha256(args.native_evidence)},
        "selection": selection,
        "runtime_opened": False,
        "original_scene_replaced": False,
    }
    atomic_json(candidate / "result.json", result)
    print(
        f"Scene candidate selected stage={manifest['stage']} tests={result['test_count']} unchanged={unchanged}/{len(before)} result={candidate / 'result.json'}",
        flush=True,
    )



def select_scene(root, manifest_path, evidence_path):
    manifest_path = Path(manifest_path).resolve()
    evidence_path = Path(evidence_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    evidence = json.loads(evidence_path.read_text())
    if evidence.get("status") not in ("composed; native visual acceptance pending", "passed"):
        raise ValueError("native evidence does not establish successful target composition")
    if evidence.get("result") != evidence.get("identity", {}).get("live_asset_overrides"):
        raise ValueError("native result differs from its recorded live target identity")
    from pxr import Usd, UsdGeom, UsdShade

    from observatory.build import verified_assets

    configuration = json.loads(Path(manifest["configuration"]).read_text())
    _, assets = verified_assets(Path(manifest["asset_manifest"]["path"]).parent, configuration)
    if assets != manifest["asset_manifest"] or assets != evidence["result"]["manifest"]:
        raise ValueError("candidate target assets differ from native composition evidence")
    stage = Usd.Stage.Open(manifest["stage"])
    if stage.GetCompositionErrors():
        raise ValueError("candidate stage has composition errors")
    for name in assets["targets"]:
        target = stage.GetPrimAtPath(f"/World/Bodies/{name}/MetersToStage/GeometryAlignment")
        if not target:
            raise ValueError(f"candidate has no target root: {name}")
        prims = list(Usd.PrimRange(target))
        observed = {
            "prims": len(prims),
            "meshes": sum(prim.IsA(UsdGeom.Mesh) for prim in prims),
            "materials": sum(prim.IsA(UsdShade.Material) for prim in prims),
        }
        if any(evidence["result"]["composition"][name].get(key) != value for key, value in observed.items()):
            raise ValueError(f"candidate composition differs from native evidence: {name} {observed}")
    closure, _ = scene_dependencies(root, manifest["stage"])
    files = manifest_closure([manifest_path, Path(manifest["configuration"]), Path(manifest["stage"])]) | {Path(path).resolve() for path in closure["files"]}
    dependencies = {str(path): sha256(path) for path in sorted(files)}
    receipt = {
        "schema": "observatory-scene-validation-v1",
        "status": "passed",
        "gate": "native_target_composition",
        "utc": utc(),
        "stage": manifest["stage"],
        "stage_sha256": manifest["sha256"],
        "scene_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
        "configuration_sha256": manifest["configuration_sha256"],
        "dependencies": dependencies,
        "image_bound_mdl_modules": closure["runtime_modules"],
        "dependencies_sha256": digest({"files": dependencies, "runtime_modules": closure["runtime_modules"]}),
        "native_identity": evidence["identity"],
        "evidence": [{"path": str(evidence_path), "sha256": sha256(evidence_path)}],
        "limitations": "Target composition only; body appearance, physical dynamics and full-demo acceptance remain open.",
    }
    path = root / "outputs/validation/scene_selection" / uuid.uuid4().hex / "result.json"
    atomic_json(path, receipt)
    selected = publish_scene_selection(root, path)
    print(f"[scene selected] stage={selected['stage']} validation={path} scope={selected['acceptance_scope']}", flush=True)
    return selected


def main():
    p = argparse.ArgumentParser(description="Build the observatory from verified target assets and attempt inputs.")
    p.add_argument("--attempt", required=True)
    p.add_argument("--assets-directory", help="Verified reconstructed target directory; defaults to attempt outputs/assets.")
    p.add_argument("--output-directory", help="Empty candidate directory inside attempt outputs; defaults to attempt outputs.")
    p.add_argument(
        "--inspector-manifest", type=Path, help="Verified VERITAS adapter; composes the vehicle and physical cameras, hidden until encounter initialization."
    )
    p.add_argument(
        "--paths-only", action="store_true", help="Prepare and select frame-aware reference trajectories without changing the stage or configuration."
    )
    p.add_argument(
        "--select-paths-manifest", type=Path, help="Validate and select an existing v2 trajectory cache without rebuilding assets or changing configuration."
    )
    p.add_argument("--stage-only", action="store_true", help="Build the stage without generating or copying the independent reference-path archive.")
    p.add_argument("--select-scene-manifest", type=Path, help="Select an existing candidate for subsequent launches after verifying native target composition.")
    p.add_argument("--native-evidence", type=Path, help="Retained native target-composition result for scene selection.")
    p.add_argument(
        "--revalidate-scene-reference-selection",
        type=Path,
        help="Derive a successor selection for one committed reference archive replacement; inherit unchanged native target evidence only.",
    )
    p.add_argument(
        "--candidate",
        action="store_true",
        help="Build, test and select a scene candidate under the scene adapter protocol (stage-only build with source fixity, the scene source tests, then selection with --native-evidence); requires --assets-directory, --native-evidence and --reason.",
    )
    p.add_argument("--reason", help="Why a new candidate is built; kept in the candidate receipt.")
    p.add_argument("--interpreter", type=Path, help="Python with the pinned USD libraries for the candidate build and tests; defaults to the attempt venv.")
    p.add_argument(
        "--adopt-configuration",
        action="store_true",
        help="With --candidate, replace outputs/config.json with the candidate's configuration when the two differ, keeping the previous one beside the receipt.",
    )
    a = p.parse_args()
    root = Path(a.attempt).resolve()
    # the same account roots the launcher allocates attempts under: the shared session cache for current-publication sessions, private scratch for development
    sessions = Path(str(knob("OBS_LAUNCH_EXECUTIONS", f"/data/shared/ov-cache/observatory-sessions/{os.environ['USER']}"))).resolve()
    if not any(root.is_relative_to(allowed) for allowed in (sessions, *scratch.private_scratches(os.environ["USER"]))):
        p.error(f"attempt must be inside the account's session root {sessions} or private scratch tree")
    if a.candidate:
        if not (a.assets_directory and a.native_evidence and a.reason):
            p.error("--candidate requires --assets-directory, --native-evidence and --reason")
        if a.output_directory or a.stage_only or a.select_scene_manifest or a.paths_only or a.select_paths_manifest or a.inspector_manifest:
            p.error("--candidate owns the build and selection steps; do not combine it with other build or selection options")
        candidate(a)
        return
    if a.revalidate_scene_reference_selection:
        if any(
            (
                a.paths_only,
                a.select_paths_manifest,
                a.stage_only,
                a.assets_directory,
                a.output_directory,
                a.inspector_manifest,
                a.select_scene_manifest,
                a.native_evidence,
            )
        ):
            p.error("reference scene revalidation cannot be combined with build or selection options")
        revalidate_scene_reference_paths(root, a.revalidate_scene_reference_selection)
        return
    if a.paths_only or a.select_paths_manifest:
        if a.stage_only or a.assets_directory or a.inspector_manifest or a.select_scene_manifest or a.native_evidence:
            p.error("path-only preparation cannot be combined with stage or scene selection options")
        cfg = json.loads((root / "outputs/config.json").read_text())
        if a.select_paths_manifest:
            from observatory.paths import select_reference_paths

            select_reference_paths(root, a.select_paths_manifest, int(cfg["year"]), cfg, output_directory=a.output_directory)
        else:
            build_paths(root, cfg, Reference(root, cfg), output_directory=a.output_directory)
        return
    if a.select_scene_manifest is not None or a.native_evidence is not None:
        if not (a.select_scene_manifest and a.native_evidence) or a.assets_directory or a.output_directory or a.stage_only or a.inspector_manifest:
            p.error("scene selection requires its manifest and native evidence, without build options")
        select_scene(root, a.select_scene_manifest, a.native_evidence)
        return
    cfg = json.loads((study / "config/observatory/observatory.json").read_text())
    print(
        f"[scene start] attempt={root} assets={a.assets_directory or root / 'outputs/assets'} output={a.output_directory or root / 'outputs'} stage_only={a.stage_only}",
        flush=True,
    )
    ref = Reference(root, cfg)
    build_stage(root, cfg, ref, assets_directory=a.assets_directory, output_directory=a.output_directory, inspector_manifest=a.inspector_manifest)
    if not a.stage_only:
        build_paths(root, cfg, ref, output_directory=a.output_directory)


if __name__ == "__main__":
    main()
