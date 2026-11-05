"""Collect native package and registration evidence without importing or registering optional features."""

import hashlib
import json
import os
import re
import sys
import traceback
import uuid
from pathlib import Path


def module_record(name, module):
    paths = getattr(module, "__path__", None)
    return {
        "name": name,
        "file": getattr(module, "__file__", None),
        "search_paths": list(paths) if paths is not None else [],
        "spec_origin": getattr(getattr(module, "__spec__", None), "origin", None),
    }


def mapped_libraries(text, pattern):
    records = {}
    for line in text.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) < 6 or not fields[5].startswith("/") or not pattern.search(fields[5]):
            continue
        path = fields[5]
        row = records.setdefault(path, {"path": path, "device": fields[3], "inode": fields[4], "segments": []})
        row["segments"].append({"addresses": fields[0], "permissions": fields[1], "offset": fields[2]})
    return list(records.values())


def source_record(path):
    path = Path(path)
    payload = path.read_bytes()
    return {"path": str(path), "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "text": payload.decode(errors="replace")}


def log_alerts(lines):
    alerts = []
    active = None
    header = re.compile(r"^.*?\[(?:Error|Warning|Fatal|Info|Debug|Verbose|Trace)\]|^\[\d+(?:\.\d+)?s\]|^\[observatory\]")
    warning = re.compile(r"\[(?:Error|Warning|Fatal)\]|Possible version incompatibility|^Traceback \(most recent call last\)")
    for index, line in enumerate(lines):
        if header.search(line):
            active = None
        if warning.search(line):
            active = {"line": index + 1, "text": line}
            alerts.append(active)
        elif active is not None:
            active["text"] += "\n" + line
    return alerts


def animation_version_probe(directory, modules):
    """Evaluate installed test-file selection on local metadata objects without importing or registering nodes."""
    prefix = "omni.graph.tools._impl.internal."
    definitions = modules[prefix + "node_type_definition"]
    versions = modules[prefix + "versions"]
    files = modules[prefix + "file_utils"]
    root = Path(directory) / "omni/anim/graph/core/ogn"
    paths = sorted(path for path in root.rglob("*") if path.is_file())
    grouped = {}
    built_versions = versions.GenerationVersions()
    version_sources = []
    for path in paths:
        name, kind = files.get_ogn_type_and_node(path.name)
        if kind is None:
            continue
        grouped.setdefault(name, []).append((path, kind))
        if kind in (files.FileType.PYTHON_DB, files.FileType.CPP_DB) and not built_versions.has_version():
            built_versions.set_versions_from_database(path)
            version_sources.append(source_record(path))
    rows = []
    for name, entries in sorted(grouped.items()):
        sources = [path for path, kind in entries if kind == files.FileType.OGN]
        if not sources:
            continue
        definition = definitions.NodeTypeDefinition(name, sources[0])
        definition.add_files([(path, kind) for path, kind in entries if kind != files.FileType.OGN], built_versions)
        row = {
            "name": name,
            "definition": source_record(sources[0]),
            "generated_versions": {key.value: definition.generated_versions[key] for key in versions.VersionProperties},
            "generated_files": {kind.name: str(path) for kind, (path, _) in definition.generated_files.items()},
        }
        for method in ("database_to_use", "test_to_use"):
            try:
                selected = getattr(definition, method)()
                row[method] = {"status": "returned", "path": str(selected) if selected is not None else None}
            except Exception as error:
                row[method] = {"status": "raised", "exception": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
        rows.append(row)
    return {
        "scope": "Installed file-selection methods on newly constructed metadata only; no scan worker, import, generation, registration, cache write, or scene mutation.",
        "prior_startup_traceback_recovered": False,
        "version_sources": version_sources,
        "nodes": rows,
        "source": [source_record(module.__file__) for module in (definitions, versions, files)],
        "qualification": "A reproduced metadata exception is evidence of this call path; it is distinct from the discarded startup traceback.",
    }


def native_diagnostics():
    from observatory.common import atomic_json, knob, utc
    from observatory.runtime import Runtime

    runtime = Runtime.active_instance
    if runtime is None:
        raise RuntimeError("Native diagnostics require the identified running observatory")
    root = runtime.root.resolve()
    from dtlib import scratch

    if not any(root.is_relative_to(folder) for folder in scratch.private_scratches(os.environ["USER"])):
        raise RuntimeError("Native diagnostic artifacts require the personal scratch attempt")
    output = root / "outputs/validation/native_diagnostics" / runtime.session / uuid.uuid4().hex
    output.mkdir(parents=True)
    result = {
        "schema": "observatory-native-diagnostics-v1",
        "utc": utc(),
        "identity": runtime.identity(),
        "status": "collecting",
        "read_only_native": True,
        "errors": [],
        "optional_modules_imported": False,
        "extensions_enabled": False,
        "nodes_registered": False,
        "scene_modified": False,
        "window_changed": False,
        "performance_measured": False,
    }
    atomic_json(output / "result.json", result)
    print(f"Native diagnostics started session={runtime.session} pid={os.getpid()} output={output}", flush=True)

    def collect(name, operation):
        try:
            result[name] = operation()
        except Exception as error:
            result["errors"].append({"component": name, "exception": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
        atomic_json(output / "result.json", result)

    def modules():
        pattern = re.compile(
            knob(
                "OBS_DIAGNOSTIC_MODULE_PATTERN",
                r"^(pxr(?:\.|$)|usd_convert|asset_converter_native_bindings|omni\.converter\.hoops|omni\.anim\.graph|omni\.graph\.(?:core|tools)|usdrt(?:\.|$))",
            )
        )
        return [module_record(name, module) for name, module in sorted(sys.modules.copy().items()) if module is not None and pattern.search(name)]

    collect("loaded_modules", modules)
    collect("usd_version", lambda: list(sys.modules["pxr.Usd"].GetVersion()))

    def libraries():
        maps = Path("/proc/self/maps").read_text()
        destination = output / "process_maps.txt"
        destination.write_text(maps)
        pattern = re.compile(knob("OBS_DIAGNOSTIC_LIBRARY_PATTERN", r"(?i)(usd|fabric|hoops|carb|physx|omni[._]graph|anim[._]graph|usdrt)"))
        rows = mapped_libraries(maps, pattern)
        names = {}
        for row in rows:
            names.setdefault(Path(row["path"]).name, set()).add(row["path"])
        return {
            "source": str(destination),
            "sha256": hashlib.sha256(maps.encode()).hexdigest(),
            "records": rows,
            "duplicate_basenames": {name: sorted(paths) for name, paths in names.items() if len(paths) > 1},
            "qualification": "Multiple mappings of one library are normal; duplicate basenames identify paths to investigate, not an automatic ABI-conflict verdict.",
        }

    collect("loaded_libraries", libraries)
    manager = sys.modules["omni.kit.app"].get_app().get_extension_manager()

    def extensions():
        pattern = re.compile(
            knob(
                "OBS_DIAGNOSTIC_EXTENSION_PATTERN",
                r"(anim\.graph|anim\.navigation\.schema|omni\.graph(?:\.|$)|hoops|converter|usd(?:ex)?\.|usdrt|fabric|cubric)",
            )
        )
        rows = []
        for entry in manager.get_extensions():
            if not pattern.search(entry["name"]):
                continue
            row = dict(entry)
            enabled_id = manager.get_enabled_extension_id(entry["name"])
            row["enabled_id"] = enabled_id
            row["path"] = manager.get_extension_path(entry["id"])
            config = Path(row["path"]) / "config/extension.toml"
            if config.is_file():
                row["configuration"] = source_record(config)
            rows.append(row)
        return rows

    collect("extensions", extensions)

    def graph():
        extension_id = manager.get_enabled_extension_id("omni.anim.graph.core")
        if not extension_id:
            return {"status": "not enabled", "qualification": "No registration attempt was made by this collector."}
        directory = Path(manager.get_extension_path(extension_id))
        definitions = []
        for path in sorted(directory.rglob("*.ogn")):
            record = source_record(path)
            data = json.loads(record["text"])
            record["node_types"] = [name for name in data if not name.startswith("$")]
            definitions.append(record)
        core = sys.modules.get("omni.graph.core")
        if core is None:
            raise RuntimeError("OmniGraph core is not already loaded; optional import intentionally not attempted")
        registered = sorted(core.get_registered_nodes())
        expected = sorted({name for entry in definitions for name in entry["node_types"]})
        markers = [source_record(path) for path in directory.rglob("__ogn_files_prebuilt") if path.is_file()]
        return {
            "extension_id": extension_id,
            "path": str(directory),
            "definitions": definitions,
            "expected_node_types": expected,
            "all_registered_node_types": registered,
            "registered_expected_types": sorted(set(expected) & set(registered)),
            "missing_expected_types": sorted(set(expected) - set(registered)),
            "generated_python_databases": [str(path) for path in sorted(directory.rglob("*Database.py"))],
            "prebuilt_markers": markers,
            "qualification": "Node presence establishes registration only; evaluation and behavior are not exercised.",
        }

    collect("animation_graph", graph)

    def animation_metadata():
        extension_id = manager.get_enabled_extension_id("omni.anim.graph.core")
        if not extension_id:
            return {"status": "not enabled"}
        return animation_version_probe(manager.get_extension_path(extension_id), sys.modules)

    collect("animation_test_metadata", animation_metadata)

    def registration_exception():
        module_name = "omni.graph.core._impl._registration.register_python_ogn"
        module = sys.modules.get(module_name)
        record = {
            "status": "prior exception traceback unavailable",
            "reimport_attempted": False,
            "reregistration_attempted": False,
            "reason": "The installed wrapper catches the import exception, prints its message and returns an empty map. A discarded traceback cannot be reconstructed from the warning. This collector does not rerun imports or registration.",
        }
        if module is not None and getattr(module, "__file__", None):
            record["handler_source"] = source_record(module.__file__)
        last_exception = getattr(sys, "last_exc", None) or getattr(sys, "last_value", None)
        if last_exception is not None:
            last_traceback = getattr(last_exception, "__traceback__", None) or getattr(sys, "last_traceback", None)
            record["interpreter_last_exception"] = "".join(traceback.format_exception(type(last_exception), last_exception, last_traceback))
            record["last_exception_qualification"] = "Interpreter last exception is retained without assuming it belongs to Animation Graph."
        return record

    collect("animation_import_exception", registration_exception)

    def logs():
        path = root / "logs" / runtime.session / "isaac.log"
        payload = path.read_bytes()
        lines = payload.decode(errors="replace").splitlines()
        rows = log_alerts(lines)
        animation = [row for row in rows if "omni.anim.graph.core" in row["text"] and ("failed" in row["text"] or "Traceback" in row["text"])]
        return {
            "path": str(path),
            "observed_prefix_bytes": len(payload),
            "observed_prefix_sha256": hashlib.sha256(payload).hexdigest(),
            "nul_bytes": payload.count(b"\0"),
            "alerts": rows,
            "animation_import_messages": animation,
            "qualification": "Prefix identity remains meaningful if the application appends later messages; no log lines are suppressed.",
        }

    collect("native_log_inventory", logs)
    collect(
        "collector_source",
        lambda: source_record(Path(sys.modules["observatory.runtime"].__file__).resolve().parents[2] / "src/observatory/native/native_diagnostics.py"),
    )
    result["status"] = "collected" if not result["errors"] else "incomplete"
    result["scientific_or_runtime_acceptance"] = False
    result["completed_utc"] = utc()
    atomic_json(output / "result.json", result)
    print(f"Native diagnostics completed status={result['status']} collection_errors={len(result['errors'])} evidence={output / 'result.json'}", flush=True)
    return {"status": result["status"], "path": str(output / "result.json"), "errors": result["errors"]}


if "omni.kit.app" in sys.modules:
    native_diagnostics_result = native_diagnostics()
