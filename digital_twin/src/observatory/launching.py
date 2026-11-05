"""Record first-launch preparation and bind runtime measurements to their inputs."""

import fcntl
import hashlib
import json
import math
import os
import shlex
import subprocess
import time
import uuid
from pathlib import Path

from .common import atomic_json, kernel_directory, knob, sha256, utc
from .layout import SUBTREES, config_dir, package_root, subtree_roots


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def capture_render_settings():
    return dict.fromkeys(
        ("/exts/isaacsim.core.throttling/enable_async", "/app/asyncRendering", "/app/asyncRenderingLowLatency", "/omni/replicator/asyncRendering"), False
    )


def require_capture_render_policy(settings):
    observed = {name: settings.get(name) for name in capture_render_settings()}
    unexpected = {name: value for name, value in observed.items() if value is not False}
    if unexpected:
        raise RuntimeError(
            f"scientific capture requires explicit synchronous startup settings; observed={unexpected}; use the synchronous launcher policy before capture; this guard never changes live settings"
        )
    return {
        "policy": "synchronous",
        "settings": observed,
        "requested_policy": os.environ.get("OBS_CAPTURE_RENDER_POLICY"),
        "requested_policy_source": "process environment; absence means unrecorded",
    }


def render_launch_policy():
    policy = knob("OBS_CAPTURE_RENDER_POLICY", "synchronous")
    if policy not in ("synchronous", "application_default", "asynchronous"):
        raise ValueError("OBS_CAPTURE_RENDER_POLICY must be synchronous, application_default or asynchronous")
    settings = capture_render_settings() if policy == "synchronous" else {}
    if policy == "asynchronous":
        # asynchronous display work cannot collect synchronized scientific frames
        settings = {"/app/asyncRendering": True, "/app/asyncRenderingLowLatency": True}
    return {
        "schema": "observatory-render-launch-policy-v1",
        "policy": policy,
        "environment_knob": "OBS_CAPTURE_RENDER_POLICY",
        "settings": settings,
        "arguments": [f"--{name}={str(value).lower()}" for name, value in settings.items()],
        "capture_compatible": policy == "synchronous",
        "acceptance": "startup configuration only; effective values and native capture require runtime verification",
        "source": "https://docs.isaacsim.omniverse.nvidia.com/6.1.0/reference_material/sim_performance_optimization_handbook.html#asynchronous-rendering",
    }


def maneuver_reconstruction_preflight(root):
    """Exercise the real mission loader without propagation or a native context."""
    from .ephemeris import Reference
    from .mission import MissionForces, reconstruction_identity

    root = Path(root).resolve()
    base = Path(__file__).resolve().parent
    source_root = package_root()
    configuration = root / "outputs/config.json"
    artifact = root / "outputs/mission/maneuver_reconstruction.json"
    pinned = {
        str(path): sha256(path)
        for path in (
            configuration,
            artifact,
            *(base / name for name in ("dynamics.py", "ephemeris.py", "harmonics.py", "mission.py")),
            config_dir() / "mission_sources.json",
        )
    }
    config = json.loads(configuration.read_text())
    reference = Reference(root, config)
    mission = MissionForces(reference, root)
    if not mission.reconstruction:
        raise ValueError("maneuver reconstruction is absent")
    if any(sha256(path) != checksum for path, checksum in pinned.items()):
        raise ValueError("maneuver inputs changed during startup validation")
    return {
        "schema": "observatory-maneuver-startup-preflight-v2",
        "status": "passed",
        "utc": utc(),
        "source_root": str(source_root),
        "configuration": {"path": str(configuration), "sha256": pinned[str(configuration)]},
        "reconstruction": {"path": str(artifact), "sha256": pinned[str(artifact)]},
        "force_identity": reconstruction_identity(reference, root),
        "input_hashes": mission.reconstruction["input_hashes"],
        "source_files": {path: checksum for path, checksum in pinned.items() if Path(path).is_relative_to(source_root)},
        "reported_events": len(mission.reported_events),
        "applied_burns": len(mission.burns),
        "qualification": "Strict CPU MissionForces load only; native readiness and independent trajectory acceptance remain pending.",
    }


def prepare_launch_photometry(root, source_root, logdir):
    """The solar photometry the ocean material and the scene sunlight read from outputs/solar/photometry: a current-publication attempt lacks it, so the frozen source prepares it from the shared reference spectrum on the CPU before any GPU process; an existing product is verified by its digest."""
    root, source_root, logdir = Path(root).resolve(), Path(source_root).resolve(), Path(logdir).resolve()
    index = root / "outputs/solar/photometry/latest.json"
    if index.is_file():
        pointer = json.loads(index.read_text())
        if Path(pointer["path"]).is_file() and sha256(Path(pointer["path"])) == pointer["sha256"]:
            record = {"status": "present", **pointer}
            atomic_json(logdir / "solar_photometry.json", record)
            print(f"Solar photometry present {pointer['path']}", flush=True)
            return record
    interpreter = root / "venv/bin/python"
    command = [str(interpreter), str(source_root / "src/observatory/cli/data/prepare_solar_photometry.py"), "--attempt", str(root)]
    env = {key: value for key, value in os.environ.items() if key not in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "VIRTUAL_ENV")}
    env["OBS_PACKAGE_ROOT"] = str(source_root)
    env["PYTHONPATH"] = str(source_root / "src")
    print(f"Preparing solar photometry with frozen source={source_root} interpreter={interpreter}; CPU only", flush=True)
    process = subprocess.run(command, cwd=source_root, env=env, text=True, capture_output=True)
    (logdir / "solar_photometry.stdout.log").write_text(process.stdout)
    (logdir / "solar_photometry.stderr.log").write_text(process.stderr)
    if process.returncode:
        raise RuntimeError(f"solar photometry preparation returned {process.returncode}: {process.stderr.strip()[-400:]}")
    pointer = json.loads(index.read_text())
    record = {"status": "prepared", "command": command, **pointer}
    atomic_json(logdir / "solar_photometry.json", record)
    print(f"Solar photometry prepared {pointer['path']} receipt={logdir / 'solar_photometry.json'}", flush=True)
    return record


def validate_launch_maneuvers(root, source_root, logdir):
    """Run the frozen source loader before submitting any native GPU process."""
    root = Path(root).resolve()
    source_root = Path(source_root).resolve()
    logdir = Path(logdir).resolve()
    interpreter = root / "venv/bin/python"
    rebuild = [str(interpreter), str(source_root / SUBTREES["tools"] / "reconstruct_maneuvers.py"), "--attempt", str(root)]
    code = "import json,sys;sys.path.insert(0,sys.argv[1]);from observatory.launching import maneuver_reconstruction_preflight;print(json.dumps(maneuver_reconstruction_preflight(sys.argv[2])))"
    command = [str(interpreter), "-c", code, str(source_root / "src"), str(root)]
    record = {
        "schema": "observatory-maneuver-launch-preflight-v2",
        "status": "checking",
        "utc": utc(),
        "source_root": str(source_root),
        "command": command,
        "rebuild_command": rebuild,
    }
    atomic_json(logdir / "maneuver_preflight.json", record)
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "VIRTUAL_ENV")
    }
    env["OBS_PACKAGE_ROOT"] = str(source_root)
    print(f"Verifying maneuver reconstruction with frozen source={source_root} interpreter={interpreter}; no propagation or GPU context", flush=True)
    try:
        process = subprocess.run(command, cwd=source_root, env=env, text=True, capture_output=True)
        (logdir / "maneuver_preflight.stdout.log").write_text(process.stdout)
        (logdir / "maneuver_preflight.stderr.log").write_text(process.stderr)
        if process.returncode:
            raise RuntimeError(f"mission loader returned {process.returncode}: {process.stderr.strip()}")
        result = json.loads(process.stdout)
        if result.get("status") != "passed" or result.get("source_root") != str(source_root):
            raise ValueError("maneuver preflight did not validate the selected frozen source")
        record.update(status="passed", completed_utc=utc(), result=result)
        atomic_json(logdir / "maneuver_preflight.json", record)
        print(f"Maneuver reconstruction verified source={source_root} receipt={logdir / 'maneuver_preflight.json'}", flush=True)
        return record
    except Exception as exc:
        record.update(status="failed", completed_utc=utc(), error=f"{type(exc).__name__}: {exc}")
        atomic_json(logdir / "maneuver_preflight.json", record)
        raise RuntimeError(
            f"maneuver reconstruction preflight failed before GPU allocation: {exc}; rebuild explicitly on CPU with {shlex.join(rebuild)}; retained diagnostics={logdir / 'maneuver_preflight.json'}"
        ) from exc


def mcp_result(response):
    if response.get("status") != "success":
        raise RuntimeError(f"MCP request failed: {response}")
    result = response.get("result", response)
    if not isinstance(result, dict) or result.get("status") == "error":
        raise RuntimeError(f"MCP operation failed: {result}")
    return result


def duration_seconds(value):
    days, separator, rest = str(value).partition("-")
    parts = (rest if separator else days).split(":")
    if len(parts) > 3 or any(not x.isdigit() for x in parts):
        raise ValueError("scheduler duration must be minutes, MM:SS, HH:MM:SS or D-HH:MM:SS")
    numbers = list(map(int, parts))
    seconds = numbers[0] * 60 if len(numbers) == 1 else sum(n * 60**i for i, n in enumerate(reversed(numbers)))
    if separator:
        seconds += int(days) * 86400
    if seconds <= 0:
        raise ValueError("scheduler duration must be positive")
    return seconds


def launch_mode(mode, probe, requested_time):
    if probe and mode != "auto":
        raise ValueError("--probe cannot be combined with another --mode")
    selected = "probe" if probe else mode
    limit = knob("GPU_PREFLIGHT_LONG_RUN_S", 1800)
    probe_time = knob("OBS_PROBE_JOB_TIME", "00:30:00")
    if duration_seconds(probe_time) > limit:
        raise ValueError("OBS_PROBE_JOB_TIME exceeds GPU_PREFLIGHT_LONG_RUN_S")
    if selected == "probe" and duration_seconds(requested_time) > limit:
        raise ValueError("a development probe cannot bypass long-session validation through OBS_JOB_TIME")
    return selected, min((requested_time, probe_time), key=duration_seconds)


def stat_identity(path, stat):
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns, "inode": stat.st_ino}


def file_identity(path, cache):
    path = Path(path).resolve()
    stat = path.stat()
    key = stat_identity(path, stat)
    previous = cache.get(str(path), {})
    if previous.get("identity") != key:
        print(f"Hashing launch input path={path} bytes={stat.st_size}", flush=True)
        previous = {"identity": key, "sha256": sha256(path), "verified_utc": utc()}
        cache[str(path)] = previous
    return previous["sha256"]


def hash_launch_inputs(paths, cache, cache_path):
    """Digest every launch input through the identity cache, checkpointing the cache as it fills so an interrupted launch resumes where it stopped."""
    resolved = {str(p): Path(p).resolve() for p in paths}
    identities = {str(path): stat_identity(path, path.stat()) for path in resolved.values()}
    pending = [name for name, identity in identities.items() if cache.get(name, {}).get("identity") != identity]
    total = sum(identities[name]["size"] for name in pending)
    checkpoint_s = knob("OBS_HASH_CACHE_CHECKPOINT_S", 30.0)
    print(f"Launch input hashing files={len(identities)} cached={len(identities) - len(pending)} to_hash={len(pending)} bytes_to_hash={total} checkpoint_s={checkpoint_s}", flush=True)
    started = last = time.monotonic()
    hashed = 0
    for index, name in enumerate(pending, 1):
        file_identity(name, cache)
        hashed += identities[name]["size"]
        now = time.monotonic()
        if now - last >= checkpoint_s or index == len(pending):
            atomic_json(cache_path, cache)
            last = now
            rate = hashed / max(now - started, 1e-9)
            remaining = (total - hashed) / rate if rate else 0.0
            print(f"Launch input hashing progress files={index}/{len(pending)} bytes={hashed}/{total} rate_gb_s={rate / 1e9:.2f} remaining_s={remaining:.0f} checkpoint={cache_path}", flush=True)
    return {name: file_identity(path, cache) for name, path in resolved.items()}


def manifest_closure(paths, leaves=()):
    """Every file the given files name, followed through JSON manifests; a JSON file under one of the leaves roots is included but not followed."""
    pending = list(paths)
    result = set()
    leaves = tuple(Path(item) for item in leaves)

    def references(value, base):
        if isinstance(value, dict):
            for nested in value.values():
                yield from references(nested, base)
        elif isinstance(value, list):
            for nested in value:
                yield from references(nested, base)
        elif isinstance(value, str) and len(value) < 4096 and not value.startswith(("https://", "http://")):
            candidate = Path(value) if value.startswith("/") else base / value
            try:
                if candidate.is_file():
                    yield candidate.resolve()
                elif candidate.is_dir() and candidate.name and candidate != base:
                    manifest = candidate / "manifest.json"
                    if manifest.is_file():
                        yield manifest.resolve()
                    for child in candidate.iterdir():
                        if child.is_file() and child.suffix in (".npz", ".npy", ".bin", ".tif", ".exr", ".csv"):
                            yield child.resolve()
            except OSError:
                pass

    while pending:
        path = Path(pending.pop()).resolve()
        if path in result:
            continue
        result.add(path)
        if path.suffix == ".json" and not any(path.is_relative_to(root) for root in leaves):
            pending.extend(references(json.loads(path.read_text()), path.parent))
    return result


def scene_dependencies(root, stage):
    """Resolve composed scene files with the attempt's pinned CPU USD interpreter."""
    code = 'from pxr import UsdUtils; import json,sys; layers,assets,missing=UsdUtils.ComputeAllDependencies(sys.argv[1]); print(json.dumps({"files":sorted(set([x.realPath for x in layers]+assets)),"runtime_modules":missing}))'
    process = subprocess.run([str(Path(root) / "venv/bin/python"), "-c", code, str(stage)], text=True, capture_output=True, check=True)
    closure = json.loads(process.stdout)
    if any(not item.endswith(".mdl") for item in closure["runtime_modules"]):
        raise ValueError(f"unresolved scene dependencies: {closure['runtime_modules']}")
    return closure, process.stderr


def checked_file(record):
    path = Path(record["path"])
    if not path.is_absolute() or str(path.resolve()) != str(path):
        raise ValueError(f"file identity requires a canonical absolute path: {path}")
    if sha256(path) != record["sha256"]:
        raise ValueError(f"stale file identity: {path}")
    return path


def _validate_scene_selection(root, validation, dependency_substitutions=None):
    """Verify retained native target evidence without claiming whole-demo acceptance."""
    root = Path(root).resolve()
    validation = Path(validation).resolve()
    data = json.loads(validation.read_text())
    if data.get("schema") != "observatory-scene-validation-v1" or data.get("status") != "passed" or data.get("gate") != "native_target_composition":
        raise ValueError("scene selection requires passed native_target_composition validation")
    stage = checked_file({"path": data["stage"], "sha256": data["stage_sha256"]})
    if not stage.is_relative_to(root / "outputs"):
        raise ValueError("selected scene is outside this attempt outputs")
    manifest_path = checked_file(data["scene_manifest"])
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("stage") != str(stage) or manifest.get("sha256") != data["stage_sha256"] or manifest.get("source_outputs") != str(root / "outputs"):
        raise ValueError("scene manifest identity differs from selected scene/attempt")
    configuration = checked_file({"path": manifest["configuration"], "sha256": manifest["configuration_sha256"]})
    if data.get("configuration_sha256") != manifest["configuration_sha256"] or sha256(root / "outputs/config.json") != data["configuration_sha256"]:
        raise ValueError("selected scene configuration differs from the runtime configuration")
    dependencies = data["dependencies"]
    modules = data["image_bound_mdl_modules"]
    if not isinstance(dependencies, dict) or not dependencies or data.get("dependencies_sha256") != digest({"files": dependencies, "runtime_modules": modules}):
        raise ValueError("scene dependency identity is missing or inconsistent")
    for path, checksum in dependencies.items():
        checked_file({"path": str((dependency_substitutions or {}).get(path, path)), "sha256": checksum})
    closure, _ = scene_dependencies(root, stage)
    required = manifest_closure([manifest_path, configuration, stage]) | {Path(path).resolve() for path in closure["files"]}
    if not {str(path) for path in required}.issubset(dependencies) or sorted(closure["runtime_modules"]) != sorted(modules):
        raise ValueError("scene dependency closure is incomplete or changed")
    assets = manifest.get("asset_manifest")
    if not isinstance(assets, dict) or not assets:
        raise ValueError("selected scene has no verified target asset manifest")
    checked_file(assets)
    native = data.get("native_identity", {})
    if (
        not native.get("session")
        or not native.get("pid")
        or native.get("configuration") != str(root / "outputs/config.json")
        or native.get("live_asset_overrides", {}).get("manifest") != assets
    ):
        raise ValueError("native target composition does not match the selected scene assets/configuration")
    evidence = data.get("evidence", [])
    if not evidence:
        raise ValueError("scene selection has no retained native verification evidence")
    native_evidence = False
    for item in evidence:
        path = checked_file(item)
        if path.suffix == ".json":
            observed = json.loads(path.read_text()).get("identity", {})
            native_evidence |= (
                observed.get("session") == native["session"]
                and observed.get("pid") == native["pid"]
                and observed.get("live_asset_overrides") == native["live_asset_overrides"]
            )
    if not native_evidence:
        raise ValueError("retained evidence does not bind the native target identity")
    return {
        "stage": str(stage),
        "stage_sha256": data["stage_sha256"],
        "configuration_sha256": data["configuration_sha256"],
        "dependencies_sha256": data["dependencies_sha256"],
        "validation": {"path": str(validation), "sha256": sha256(validation)},
        "acceptance_scope": data["gate"],
    }


def relocation_substitutions(map_path=None):
    """Retained dependency paths under the retired study resolve to their package locations; bytes are still checked by hash."""
    path = Path(map_path) if map_path else package_root() / "docs/handoffs/solar_system_observatory/relocation_map.csv"
    if not path.is_file():
        return {}
    import csv

    repository = package_root().parent
    substitutions = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            legacy = str((repository / row["legacy_path"]).resolve())
            substitutions[legacy] = str((repository / row["package_path"]).resolve())
    return substitutions


def validate_scene_selection(root, validation):
    """Require every selected dependency to match its retained bytes, following the package relocation for moved paths."""
    return _validate_scene_selection(root, validation, relocation_substitutions())


def revalidate_scene_reference_paths(root, selection_receipt):
    """Derive a new scene receipt only for a proven trajectory archive replacement."""
    from .paths import validate_reference_paths

    root = Path(root).resolve()
    out = root / "outputs"
    pointer = out / "scene_current.json"
    with (out / "reference_paths.selection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        pointer_sha = sha256(pointer)
        saved = json.loads(pointer.read_text())
        if saved.get("schema") != "observatory-scene-selection-v1":
            raise ValueError("unknown scene selection schema")
        predecessor = checked_file(saved["validation"])
        previous = json.loads(predecessor.read_text())
        receipt = Path(selection_receipt).resolve()
        if not receipt.is_relative_to(out / "reference_paths/selections"):
            raise ValueError("reference selection receipt is outside the attempt selection history")
        selection = json.loads(receipt.read_text())
        if (
            selection.get("schema") != "observatory-reference-path-selection-v1"
            or selection.get("status") != "committed"
            or selection.get("output_directory") != str(out)
        ):
            raise ValueError("reference selection receipt is not committed for this attempt")
        archive = out / "reference_paths.npz"
        metadata = out / "reference_paths.json"
        backups = [item for item in selection.get("previous", []) if item.get("path") == str(archive)]
        if len(backups) != 1:
            raise ValueError("reference selection lacks one predecessor archive")
        backup = checked_file({"path": backups[0]["backup"], "sha256": backups[0]["sha256"]})
        if not backup.is_relative_to(receipt.parent) or previous["dependencies"].get(str(archive)) != backups[0]["sha256"]:
            raise ValueError("reference selection predecessor differs from the scene dependency")
        original = _validate_scene_selection(root, predecessor, {str(archive): backup})
        if any(saved.get(key) != value for key, value in original.items()):
            raise ValueError("scene selection differs from its verified predecessor receipt")
        config = json.loads((out / "config.json").read_text())
        manifest = validate_reference_paths(metadata, int(config["year"]), config)
        if manifest != selection.get("manifest") or manifest["sha256"] != selection.get("selected_archive_sha256") or sha256(archive) != manifest["sha256"]:
            raise ValueError("current reference pair differs from its committed selection")
        if manifest["sha256"] == backups[0]["sha256"]:
            raise ValueError("reference archive has no change to revalidate")
        source_archive = checked_file({"path": manifest["path"], "sha256": manifest["sha256"]})
        if not source_archive.is_relative_to(out / "reference_paths"):
            raise ValueError("reference source archive is outside this attempt")
        stage_manifest = json.loads(checked_file(previous["scene_manifest"]).read_text())
        closure, _ = scene_dependencies(root, previous["stage"])
        required = manifest_closure([previous["scene_manifest"]["path"], stage_manifest["configuration"], previous["stage"]]) | {
            Path(path).resolve() for path in closure["files"]
        }
        if not {str(path) for path in required}.issubset(previous["dependencies"]) or sorted(closure["runtime_modules"]) != sorted(
            previous["image_bound_mdl_modules"]
        ):
            raise ValueError("non-reference scene dependency closure changed")
        provenance = {
            "predecessor": dict(saved["validation"]),
            "selection_receipt": {"path": str(receipt), "sha256": sha256(receipt)},
            "selected_manifest": {"path": str(metadata), "sha256": sha256(metadata)},
            "source_archive": {"path": str(source_archive), "sha256": manifest["sha256"]},
            "preserved_archive": {"path": str(backup), "sha256": backups[0]["sha256"]},
        }
        dependencies = dict(previous["dependencies"])
        dependencies[str(archive)] = manifest["sha256"]
        for item in provenance.values():
            if item["path"] in dependencies and dependencies[item["path"]] != item["sha256"]:
                raise ValueError("non-reference provenance dependency changed")
            dependencies[item["path"]] = item["sha256"]
        qualified = {
            **previous,
            "utc": utc(),
            "dependencies": dependencies,
            "dependencies_sha256": digest({"files": dependencies, "runtime_modules": previous["image_bound_mdl_modules"]}),
            "reference_revalidation": {
                "schema": "observatory-scene-reference-revalidation-v1",
                **provenance,
                "changed_dependencies": [{"path": str(archive), "before_sha256": backups[0]["sha256"], "after_sha256": manifest["sha256"]}],
                "validator_sha256": sha256(__file__),
                "native_evidence": "inherited unchanged target composition; no native command executed",
                "reference_evidence": "current v2 arrays, committed pair and preserved predecessor verified on CPU",
            },
            "limitations": "Inherited target-composition evidence only. Reference dependency revalidated on CPU; fresh native startup, rendering, physical dynamics and full-demo acceptance remain pending.",
        }
        destination = out / "validation/scene_selection" / uuid.uuid4().hex / "result.json"
        atomic_json(destination, qualified)
        if sha256(pointer) != pointer_sha:
            raise ValueError("scene selection changed during reference revalidation")
        selected = publish_scene_selection(root, destination)
    print(
        f"Scene reference dependency revalidated stage={selected['stage']} validation={destination} native_evidence=inherited fresh_native_acceptance=pending",
        flush=True,
    )
    return selected


def publish_scene_selection(root, validation):
    """Atomically select a verified scene for future launches without touching Kit."""
    selected = validate_scene_selection(root, validation)
    record = {"schema": "observatory-scene-selection-v1", **selected, "selected_utc": utc()}
    atomic_json(Path(root) / "outputs/scene_current.json", record)
    return record


def resolve_scene(root, scene=None, validation=None):
    root = Path(root).resolve()
    default = root / "outputs/solar_system_observatory.usdc"
    if validation is not None:
        selected = validate_scene_selection(root, validation)
        if scene is None or Path(scene).resolve() != Path(selected["stage"]):
            raise ValueError("--scene-validation requires its matching explicit --scene")
        return selected
    if scene is not None and Path(scene).resolve() == default:
        return {
            "stage": str(default),
            "stage_sha256": sha256(default),
            "configuration_sha256": sha256(root / "outputs/config.json"),
            "acceptance_scope": "existing default; scientific acceptance pending",
        }
    pointer = root / "outputs/scene_current.json"
    if pointer.is_file():
        saved = json.loads(pointer.read_text())
        if saved.get("schema") != "observatory-scene-selection-v1":
            raise ValueError("unknown scene selection schema")
        validation_path = checked_file(saved["validation"])
        selected = validate_scene_selection(root, validation_path)
        if any(saved.get(key) != value for key, value in selected.items()):
            raise ValueError("scene selection differs from its verified receipt")
        if scene is not None and Path(scene).resolve() != Path(selected["stage"]):
            raise ValueError("explicit scene differs from verified selection; provide --scene-validation")
        return selected
    if scene is not None:
        raise ValueError("an explicit successor scene requires --scene-validation")
    return {
        "stage": str(default),
        "stage_sha256": sha256(default),
        "configuration_sha256": sha256(root / "outputs/config.json"),
        "acceptance_scope": "existing default; scientific acceptance pending",
    }


def live_scene_record(root, connection, live, scene=None):
    """Bind reuse to its original launch instead of a newer next-launch selection."""
    root = Path(root).resolve()
    logdir = Path(connection["log_directory"]).resolve()
    if logdir.parent != root / "logs":
        raise ValueError("live log directory is outside this attempt")
    record = json.loads((logdir / "launch.json").read_text())
    if not connection.get("session") or connection["session"] != live.get("session") or record.get("session") != connection["session"]:
        raise ValueError("live session identity differs from its launch record")
    stage = checked_file({"path": record["stage"], "sha256": record["stage_sha256"]})
    if connection.get("stage") != str(stage) or live.get("stage") != str(stage):
        raise ValueError("live stage differs from its connection/launch identity")
    if connection.get("stage_sha256", record["stage_sha256"]) != record["stage_sha256"]:
        raise ValueError("connection stage hash differs from its launch record")
    if live.get("endpoint") != {"host": connection["host"], "port": connection["port"]}:
        raise ValueError("live endpoint differs from its connection identity")
    if scene is not None and Path(scene).resolve() != stage:
        raise ValueError("requested scene differs from the running session; retain it or launch after shutdown")
    return record


def startup_scene(root, environment):
    root = Path(root).resolve()
    if "OBS_STAGE" not in environment:
        return root / "outputs/solar_system_observatory.usdc"
    stage = checked_file({"path": environment["OBS_STAGE"], "sha256": environment["OBS_STAGE_SHA256"]})
    record = json.loads((root / "logs" / environment["OBS_SESSION_ID"] / "launch.json").read_text())
    if (
        record.get("session") != environment["OBS_SESSION_ID"]
        or record.get("stage") != str(stage)
        or record.get("stage_sha256") != environment["OBS_STAGE_SHA256"]
    ):
        raise ValueError("startup stage differs from its launch identity")
    if sha256(root / "outputs/config.json") != environment["OBS_CONFIGURATION_SHA256"]:
        raise ValueError("runtime configuration changed after launch preparation")
    return stage


def prepare_inputs(root, source_root, image, stage, logdir):
    cache_path = root / "runtime/input_hash_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    source_root = Path(source_root)
    # every owned subtree, keyed by package-relative path, so a snapshot and the clone digest identically
    runtime_files = {
        str(p.relative_to(source_root)): sha256(p)
        for subtree in subtree_roots(source_root).values()
        for p in sorted(subtree.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }
    closure, diagnostics = scene_dependencies(root, stage)
    (logdir / "dependency_resolver.log").write_text(diagnostics)
    files = {Path(item) for item in closure["files"]}
    from .atmosphere import pointer_files
    from .publication import POINTER_SUBTREES

    # the atmosphere keeps every prepared medium and shell; only the current pair is part of the scene, and its manifests name the MBSDF and the generated
    # MDL modules that UsdUtils.ComputeAllDependencies cannot see inside the shell and surface materials
    files.update(pointer_files(root))
    for name in (subtree for subtree in POINTER_SUBTREES if subtree != "atmosphere"):
        for p in (root / "outputs" / name).rglob("latest.json"):
            files.add(p)
            data = json.loads(p.read_text())
            if "directory" in data:
                manifest = Path(data["directory"]) / "manifest.json"
                if manifest.is_file():
                    files.add(manifest)
    files.add(root / "outputs/config.json")
    files.update(root / "outputs" / name for name in ("reference_paths.json", "reference_paths.npz"))
    # the ephemeris kernels, the gravity field and the predecessor states shape every physical epoch the session serves; they are part of the identity a launch verifies
    configuration = json.loads((root / "outputs/config.json").read_text())
    files.update(kernel_directory(root, configuration) / url.rsplit("/", 1)[-1] for url in configuration.get("kernel_urls", []))
    for folder in ("gravity", "predecessor"):
        files.update(p for p in (root / "inputs" / folder).rglob("*") if p.is_file())
    files = manifest_closure(files)
    files.update(p for p in (root / "runtime_deps").rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    print(f"Launch dependency verification files={len(files)} cache_entries={len(cache)} cache_path={cache_path}", flush=True)
    digests = hash_launch_inputs([*sorted(files), image], cache, cache_path)
    image_sha = digests[str(image)]
    dependencies = {str(p): digests[str(p)] for p in sorted(files)}
    atomic_json(cache_path, cache)
    receipt = {
        "runtime_image_sha256": image_sha,
        "source_runtime_sha256": digest(runtime_files),
        "scene_sha256": dependencies[str(stage)],
        "dependencies_sha256": digest({"files": dependencies, "runtime_modules": closure["runtime_modules"]}),
        "runtime_source_files": runtime_files,
        "dependencies": dependencies,
        "image_bound_mdl_modules": closure["runtime_modules"],
    }
    atomic_json(logdir / "workload_inputs.json", receipt)
    return receipt


def profile_protocol():
    values = {
        "min_ladder_points": ("GPU_PREFLIGHT_LADDER_POINTS", 3),
        "min_elapsed_s": ("OBS_PROFILE_MIN_ELAPSED_S", 60.0),
        "min_frame_advances": ("OBS_PROFILE_MIN_FRAME_ADVANCES", 2),
        "min_samples": ("OBS_PROFILE_MIN_SAMPLES", 3),
        "min_render_fps": ("OBS_PROFILE_MIN_RENDER_FPS", 1.0),
        "min_cpu_busy_fraction": ("OBS_PROFILE_MIN_CPU_BUSY_FRACTION", 0.9),
        "min_gpu_utilization_percent": ("GPU_PREFLIGHT_MIN_SM_MEDIAN", 80.0),
        "min_vram_headroom_fraction": ("GPU_PREFLIGHT_VRAM_HEADROOM_FRAC", 0.10),
        "min_ram_headroom_fraction": ("OBS_PROFILE_RAM_HEADROOM_FRAC", 0.10),
        "plateau_relative_gain": ("OBS_PROFILE_PLATEAU_RELATIVE_GAIN", 0.05),
        "max_sample_gap_s": ("OBS_PROFILE_MAX_SAMPLE_GAP_S", 15.0),
        "max_evidence_age_s": ("OBS_PROFILE_MAX_EVIDENCE_AGE_S", 604800.0),
    }
    return {
        key: {
            "value": knob(name, default),
            "source": "protocol",
            "evidence": f"{name}; runtime admission only; full-demo scientific and smoothness acceptance remains separate",
        }
        for key, (name, default) in values.items()
    }


def process_environment(pid):
    return dict(item.split("=", 1) for item in Path(f"/proc/{pid}/environ").read_bytes().decode().split("\0") if "=" in item)


def allocation_cpu_ids(pid, job_id, proc_root="/proc", cgroup_root="/sys/fs/cgroup"):
    """Read the scheduler CPU boundary independently of a measured process affinity."""
    lines = (Path(proc_root) / str(pid) / "cgroup").read_text().splitlines()
    unified = [line.split(":", 2)[2] for line in lines if line.startswith("0::")]
    if len(unified) != 1:
        raise RuntimeError("native process has no unique unified scheduler cgroup")
    relative = Path(unified[0])
    if not relative.is_absolute() or ".." in relative.parts or f"job_{job_id}" not in relative.parts:
        raise RuntimeError("native process cgroup does not belong to the identified scheduler job")
    boundary = Path(cgroup_root) / str(relative).lstrip("/") / "cpuset.cpus.effective"
    specification = boundary.read_text().strip()
    cpus = set()
    for field in specification.split(","):
        parts = field.split("-")
        if not 1 <= len(parts) <= 2 or any(not value.isdigit() for value in parts):
            raise RuntimeError(f"invalid scheduler effective CPU set: {boundary}")
        start = int(parts[0])
        stop = int(parts[-1])
        if stop < start:
            raise RuntimeError(f"reversed scheduler effective CPU range: {boundary}")
        cpus.update(range(start, stop + 1))
    if not cpus or not set(os.sched_getaffinity(pid)).issubset(cpus):
        raise RuntimeError("native affinity exceeds its identified scheduler CPU boundary")
    return sorted(cpus)


def runtime_workload(inputs, settings, session, resolution, shards, cpus, memory, quality, protocol):
    from .performance import workload_identity

    environment = process_environment(session["pid"])
    detected = int(environment.get("SLURM_SHARDS_ON_NODE", "0"))
    if detected != shards:
        raise RuntimeError(f"GPU allocation changed requested={shards} detected={detected}")
    if int(environment["SLURM_CPUS_PER_TASK"]) != cpus:
        raise RuntimeError("scheduler changed the requested CPU count")
    budget = float(
        subprocess.check_output(["jwst-gpu-budget", "--mib"], env={**os.environ, **{k: v for k, v in environment.items() if k.startswith("SLURM_")}}, text=True)
    )
    if budget <= 0:
        raise RuntimeError("selected native job has no measured GPU budget")
    match = __import__("re").fullmatch(r"(\d+)([KMGTP]?)", memory.upper())
    if not match:
        raise ValueError("OBS_LAUNCH_MEM must use an integral Slurm memory value")
    ram = float(match[1]) * {"K": 1 / 1024, "": 1, "M": 1, "G": 1024, "T": 1024**2, "P": 1024**3}[match[2]]
    excluded = {"OBS_SESSION_ID", "OBS_SOURCE_REVISION", "OBS_SOURCE_SHA256", "OBS_PACKAGE_ROOT", "OBS_ATTEMPT"}
    configuration = {
        key: value
        for key, value in settings.items()
        if key.startswith("OBS_")
        and key not in excluded
        and not key.startswith(("OBS_PROFILE_", "OBS_PROBE_", "OBS_JOB_", "OBS_WINDOW_", "OBS_RUNTIME_HEARTBEAT_"))
    }
    components = {key: inputs[key] for key in ("runtime_image_sha256", "source_runtime_sha256", "scene_sha256", "dependencies_sha256")}
    components.update(
        configuration_sha256=digest(configuration),
        performance_protocol_sha256=digest(protocol),
        gpu_uuid=settings["NVIDIA_VISIBLE_DEVICES"],
        shards=shards,
        allocated_cpus=cpus,
        memory_limit_mib=ram,
        gpu_budget_mib=budget,
        allowed_cpu_ids=allocation_cpu_ids(session["pid"], session["scheduler_job_id"]),
        resolution=list(resolution),
        renderer=quality["renderer"],
        render_quality=quality["quality"],
    )
    components["admission_source_sha256"] = digest(
        {name: sha256(Path(__file__).with_name(name)) for name in ("launching.py", "performance.py", "profiling.py")}
    )
    components["view_identity"] = quality["view_identity"]
    for key in ("live_source_modules", "live_source_assets", "live_asset_overrides"):
        components[key] = session.get(key, {})
    return workload_identity(components)


class LaunchJournal:
    def __init__(self, directory, session):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.session = session
        path = self.directory / "status.json"
        self.state = (
            json.loads(path.read_text()) if path.is_file() else {"session": session, "started_utc": utc(), "status": "preparing", "application_started": False}
        )
        if self.state["session"] != session:
            raise ValueError("launch journal belongs to another session")
        self.update()

    def update(self, **changes):
        import fcntl

        with (self.directory / "status.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.directory / "status.json"
            if path.is_file():
                self.state = json.loads(path.read_text())
            if self.state["session"] != self.session:
                raise ValueError("launch journal belongs to another session")
            self.state.update(changes, updated_utc=utc())
            with (self.directory / "status_events.jsonl").open("a") as stream:
                stream.write(json.dumps(self.state) + "\n")
            atomic_json(path, self.state)

    def fail(self, error):
        self.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        atomic_json(self.directory / "failure.json", self.state)


class SessionLease:
    """Release our launcher lock only after session-owned processes have ended."""

    def __init__(self, path, session, proc_root="/proc"):
        self.path = Path(path)
        self.session = session
        self.proc_root = Path(proc_root)
        self.stream = None
        self.child = None
        self.launched = False
        self.last_probe = None
        self.started_ticks = int(time.clock_gettime(time.CLOCK_BOOTTIME) * os.sysconf("SC_CLK_TCK"))
        self.poll_s = knob("OBS_LAUNCH_LOCK_POLL_S", 5.0)
        self.report_s = knob("OBS_LAUNCH_LOCK_REPORT_S", 30.0)
        if any(not math.isfinite(value) or value <= 0 for value in (self.poll_s, self.report_s)):
            raise ValueError("launcher lock polling and reporting intervals must be finite and positive")

    def acquire(self):
        import fcntl

        stream = self.path.open("a")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            stream.close()
            raise
        self.stream = stream

    def probe(self):
        blockers = []
        exclusions = []
        if self.launched:
            try:
                child_alive = self.child is not None and self.child.poll() is None
            except OSError as exc:
                child_alive = True
                blockers.append({"pid": self.child.pid, "reason": "launcher child state is unverified", "error": f"{type(exc).__name__}: {exc}"})
            if child_alive:
                if not blockers:
                    blockers.append({"pid": self.child.pid, "reason": "launcher child is alive"})
            else:
                expected = f"OBS_SESSION_ID={self.session}".encode()
                try:
                    processes = list(self.proc_root.iterdir())
                except OSError as exc:
                    processes = []
                    blockers.append({"reason": "process ownership inventory is unavailable", "error": f"{type(exc).__name__}: {exc}"})
                for process in processes:
                    if not process.name.isdigit() or int(process.name) == os.getpid():
                        continue
                    try:
                        if process.stat().st_uid != os.getuid():
                            continue
                        state = (process / "stat").read_text().rsplit(")", 1)[1].split()[0]
                        if state in ("Z", "X"):
                            continue
                        if expected in (process / "environ").read_bytes().split(b"\0"):
                            blockers.append({"pid": int(process.name), "reason": "session-owned process is alive"})
                    except (FileNotFoundError, ProcessLookupError):
                        continue
                    except (OSError, IndexError) as exc:
                        exclusion = self._unrelated_process(process)
                        if exclusion:
                            exclusions.append({"pid": int(process.name), **exclusion})
                        else:
                            blockers.append({"pid": int(process.name), "reason": "process ownership is unverified", "error": f"{type(exc).__name__}: {exc}"})
        self.last_probe = {
            "schema": "observatory-session-lock-v1",
            "session": self.session,
            "path": str(self.path),
            "checked_utc": utc(),
            "blockers": blockers,
            "excluded_unrelated_processes": exclusions,
            "release_allowed": not blockers,
        }
        return self.last_probe

    def _unrelated_process(self, process):
        """Exclude protected processes only with independent age or allocation evidence."""
        try:
            fields = (process / "stat").read_text().rsplit(")", 1)[1].split()
            if len(fields) > 19 and int(fields[19]) < self.started_ticks:
                return {"reason": "process predates this unique session", "process_start_ticks": int(fields[19]), "session_start_ticks": self.started_ticks}
            receipt = self.path.parent.parent / "session.json"
            record = json.loads(receipt.read_text())
            job = str(record.get("scheduler_job_id", ""))
            if record.get("session") != self.session or not job.isdigit():
                return None
            groups = (process / "cgroup").read_text().splitlines()
            paths = [row.split(":", 2)[2] for row in groups]
            if paths and all(path.startswith("/") and f"job_{job}" not in Path(path).parts for path in paths):
                return {"reason": "process outside the identified scheduler job", "scheduler_job_id": job, "cgroups": paths, "session_receipt": str(receipt)}
        except (OSError, ValueError, IndexError):
            return None
        return None

    def release(self):
        if self.stream is None or self.stream.closed:
            return True
        if not self.probe()["release_allowed"]:
            return False
        self.stream.close()
        self.last_probe["released_utc"] = utc()
        return True
