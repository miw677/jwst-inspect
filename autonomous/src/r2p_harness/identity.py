"""We hash every pinned input of a run, read the base code pins, extract the renderer settings from the Factory and the live adapter, and record the git identity of both trees."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from r2p_harness import pairs, schema, streams
from r2p_harness.knobs import knob_str

# agent1.md section 3.1 verified: the base code pins live as module constants of interface/group2/group2_capture.py.
PIN_NAMES = ("FACTORY_SHA256", "FACTORY_LABELS_SHA256", "GROUP2_SCHEMA_REFERENCE", "GROUP2_SCHEMA_SHA256")
CAPTURE_MODULE = Path("interface") / "group2" / "group2_capture.py"
# the base code may name a pinned path through its runtime snapshot lock instead of a string literal
RUNTIME_ASSETS_LOCK = Path("interface") / "runtime_assets.json"
_RUNTIME_ASSET_PIN = r'runtime_asset_path\(\s*"([^"]+)"\s*\)(?:\.as_posix\(\))?'
SCENE_DIR = Path("interface") / "group1" / "group1_scene"
PROFILE_FILE = "inspector_profile.json"
# agent1.md section 4 and group1_adapter.py GROUP1_SCENE_FILES verified: jwst mode composes jwst_scene.usda and inspector.usda; solar mode composes group1_scene.usda with solar_system.usda, solar_system_data.usdc and inspector.usda, never jwst_scene.usda.
SCENE_ENTRY_FILES = {
    "jwst": ("jwst_scene.usda", "inspector.usda"),
    "solar": ("group1_scene.usda", "solar_system.usda", "solar_system_data.usdc", "inspector.usda"),
}
SCENE_MAIN_ENTRY = {"jwst": "jwst_scene.usda", "solar": "group1_scene.usda"}
# agent1.md section 6 lists the base code modules that shape settings restoration, scene mount, mission and record layout.
BASE_CODE_MODULES = (
    "interface/group2/group2_capture.py",
    "interface/group2/group2_storage.py",
    "interface/group1/group1_inspector.py",
    "interface/group1/group1_adapter.py",
    "interface/isaac/isaac_camera_display.py",
    "interface/isaac/isaac_scene_loader.py",
    "interface/isaac/isaac_simulation_adapter.py",
)
PUBLICATION_MANIFEST = "PUBLICATION_MANIFEST.csv"
CURRENT_POINTER = "current"
FACTORY_REPLICATOR = Path("factory") / "replicator.py"
FACTORY_LABELS = Path("factory") / "class_labels.py"
USD_SUFFIXES = (".usd", ".usda", ".usdc")
CRATE_MAGIC = b"PXR-USDC"
SOURCE_KNOB = "knob"
SOURCE_CODE = "code_constant"
SOURCE_UNKNOWN = "unknown"
METHOD_TEXT = "text_scan"
METHOD_CRATE = "crate_layout_scan"
METHOD_UNRESOLVED = "unresolved"
# git prints this phrase under LC_ALL=C for a directory outside any repository; every other git failure is refused, never recorded as unversioned
NOT_A_REPOSITORY = "not a git repository"
_GIT_ENV = {"LC_ALL": "C", "LANG": "C"}
# record names aligned with the pair_manifest columns of README section 7; cli.py reads the summary values flat by column name
RECORD_INSPECTOR_PROFILE = "inspector_profile"
RECORD_INSPECTOR_SPEC = "inspector_spec"
RECORD_INSPECTOR_ASSET = "inspector_asset"
RECORD_INSPECTOR_ASSET_MANIFEST = "inspector_asset_manifest"
RECORD_FACTORY_REPLICATOR = "factory_replicator"
RECORD_FACTORY_LABELS = "factory_labels"
RECORD_GROUP2_SCHEMA = "group2_schema"
RECORD_SCENE_RESOLVED_MANIFEST = "scene_resolved_manifest"
SUMMARY_KEYS = (
    "inspector_profile_sha256", "inspector_spec_sha256", "inspector_asset_sha256", "factory_replicator_sha256",
    "factory_labels_sha256", "scene_entry_sha256", "scene_resolved_version_path", "scene_resolved_manifest_sha256",
)
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_ABSOLUTE_REFERENCE = re.compile(r"@(/[^@\s]+)@")
_SUBLAYERS_BLOCK = re.compile(r"subLayers\s*=\s*\[(.*?)\]", re.DOTALL)
_ANY_REFERENCE = re.compile(r"@([^@\s]+)@")
_CRATE_RELATIVE_TOKEN = re.compile(rb"\./[A-Za-z0-9_.\-]+")
# agent1.md section 1.1 verified: the Factory __init__ runs live and fixes the tokens, spp, denoiser and max bounces; the patterns span the multi-line .get(...) calls of replicator.py.
_FACTORY_PATTERNS = {
    "realtime_renderer": (re.compile(r'realtime_cfg\.get\(\s*"renderer"\s*,\s*"([^"]+)"\s*\)'), str),
    "pathtraced_renderer": (re.compile(r'pathtraced_cfg\.get\(\s*"renderer"\s*,\s*"([^"]+)"\s*\)'), str),
    "pt_spp_factory_default": (re.compile(r'pathtraced_cfg\.get\(\s*"samples_per_pixel"\s*,\s*(\d+)\s*\)'), int),
    "pt_denoiser": (re.compile(r'pathtraced_cfg\.get\(\s*"denoiser"\s*,\s*(True|False)\s*\)'), bool),
    "pt_max_bounces": (re.compile(r'pathtraced_cfg\.get\(\s*"max_bounces"\s*,\s*(\d+)\s*\)'), int),
}
# agent1.md section 1.1 verified: the live ViewportFactory in group2_capture.py forces the capture strategy and writes the multi-GPU flag; the Factory's own setters for both are never executed live.
_CAPTURE_PATTERNS = {
    "capture_strategy": (re.compile(r'self\.capture_strategy\s*=\s*"([^"]+)"'), str),
    "multi_gpu": (re.compile(r'"/renderer/multiGpu/enabled"\s*,\s*(True|False)\s*\)'), bool),
}


def sha256_file(path) -> str:
    """We digest PATH with the standard library's buffered file digest and return the hex digest."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"sha256_file: no file at {target}")
    with open(target, "rb") as fh:
        hexdigest = hashlib.file_digest(fh, "sha256").hexdigest()
    print(f"sha256_file path={target} bytes={target.stat().st_size} sha256={hexdigest[:16]}", flush=True)
    return hexdigest


def git_identity(repo_dir) -> dict:
    """We read commit, branch and the porcelain status limited to REPO_DIR from git, returning commit none only for a directory outside any repository and refusing every other git failure."""
    directory = Path(repo_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"git_identity: {directory} is not a directory")
    result = {"repo_dir": directory.as_posix(), "commit": "none", "branch": "none", "dirty": False, "status_porcelain": "", "status_prefix": "", "is_repository": False, "toplevel": "none", "git_error": ""}
    inside = _git(directory, "rev-parse", "--is-inside-work-tree")
    if inside["returncode"] != 0:
        reason = inside["stderr"].strip() or inside["error"]
        if NOT_A_REPOSITORY in reason:
            result["git_error"] = reason
            print(f"git_identity repo_dir={directory} is_repository=False reason={reason!r}", flush=True)
            return result
        raise RuntimeError(f"git_identity: git rev-parse --is-inside-work-tree in {directory} exited {inside['returncode']} with {reason!r}; a tree whose git identity cannot be read is refused rather than recorded as unversioned")
    if inside["stdout"].strip() != "true":
        raise RuntimeError(f"git_identity: {directory} is inside a git directory but not a work tree (is-inside-work-tree returned {inside['stdout'].strip()!r})")
    probes = {
        "head": _git(directory, "rev-parse", "HEAD"),
        "branch": _git(directory, "rev-parse", "--abbrev-ref", "HEAD"),
        "status": _git(directory, "status", "--porcelain", "--", "."),
        "toplevel": _git(directory, "rev-parse", "--show-toplevel"),
        "prefix": _git(directory, "rev-parse", "--show-prefix"),
    }
    for name, probe in probes.items():
        if probe["returncode"] != 0:
            raise RuntimeError(f"git_identity: git {name} probe failed in {directory} with exit {probe['returncode']}: {probe['stderr'].strip() or probe['error']}")
    commit = probes["head"]["stdout"].strip()
    if not _HEX40.match(commit):
        raise ValueError(f"git_identity: rev-parse HEAD in {directory} returned {commit!r}, expected 40 hex characters")
    result.update({
        "commit": commit,
        "branch": probes["branch"]["stdout"].strip(),
        "dirty": bool(probes["status"]["stdout"].strip()),
        "status_porcelain": probes["status"]["stdout"],
        "status_prefix": probes["prefix"]["stdout"].strip(),
        "is_repository": True,
        "toplevel": probes["toplevel"]["stdout"].strip(),
    })
    print(f"git_identity repo_dir={directory} commit={commit[:12]} branch={result['branch']} dirty={result['dirty']} status_prefix={result['status_prefix'] or '.'!r} modified_paths={len(probes['status']['stdout'].splitlines())}", flush=True)
    return result


def _runtime_asset_path(base_root, entry: str) -> str:
    """We resolve runtime_asset_path(ENTRY) as the base code does: the lock's snapshot root joined with its entry."""
    lock_path = Path(base_root) / RUNTIME_ASSETS_LOCK
    if not lock_path.is_file():
        raise FileNotFoundError(f"read_pins: {lock_path} is missing, so runtime_asset_path({entry!r}) cannot be resolved")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    root, entries = lock.get("root"), lock.get("entries") or {}
    if not isinstance(root, str) or not root.startswith("/") or entry not in entries:
        raise ValueError(f"read_pins: {lock_path} has no absolute root or no entry {entry!r}; entries {sorted(entries)}")
    relative = entries[entry]
    if not isinstance(relative, str) or relative.startswith("/") or ".." in Path(relative).parts:
        raise ValueError(f"read_pins: {lock_path} entry {entry!r} is {relative!r}, expected a relative path inside the snapshot")
    return f"{root.rstrip('/')}/{relative}"


def read_pins(base_root) -> dict:
    """We extract the four pin constants of the base code capture module by regex, with their line numbers."""
    capture_path = Path(base_root) / CAPTURE_MODULE
    if not capture_path.is_file():
        raise FileNotFoundError(f"read_pins: base root {base_root} has no {CAPTURE_MODULE}")
    text = capture_path.read_text(encoding="utf-8")
    pins = {}
    for name in PIN_NAMES:
        match = re.search(rf'^{name}\s*=\s*"([^"]*)"', text, re.MULTILINE)
        source = "literal"
        if match is None:
            match = re.search(rf'^{name}\s*=\s*{_RUNTIME_ASSET_PIN}\s*$', text, re.MULTILINE)
            source = "runtime_assets"
        if match is None:
            raise ValueError(f"read_pins: {capture_path} defines no string constant {name}; configured pins {PIN_NAMES}")
        value = match.group(1) if source == "literal" else _runtime_asset_path(base_root, match.group(1))
        if name.endswith("SHA256") and not _HEX64.match(value):
            raise ValueError(f"read_pins: {name} in {capture_path} is {value!r}, expected 64 hex characters")
        pins[name] = {"value": value, "line": text.count("\n", 0, match.start()) + 1, "path": capture_path.as_posix(),
                      "source": source}
    print(f"read_pins path={capture_path} pins={len(pins)} factory={pins['FACTORY_SHA256']['value'][:16]} labels={pins['FACTORY_LABELS_SHA256']['value'][:16]} schema={pins['GROUP2_SCHEMA_SHA256']['value'][:16]}", flush=True)
    return pins


def read_inspector_profile(base_root) -> dict:
    """We load the inspector profile and require the three fields the base code pins by."""
    profile_path = Path(base_root) / SCENE_DIR / PROFILE_FILE
    if not profile_path.is_file():
        raise FileNotFoundError(f"read_inspector_profile: base root {base_root} has no {SCENE_DIR / PROFILE_FILE}")
    with open(profile_path, encoding="utf-8") as fh:
        profile = json.load(fh)
    required = ("source_spec", "asset_usd", "source_sha256")
    missing = [key for key in required if not isinstance(profile.get(key), str) or not profile.get(key)]
    if missing:
        raise ValueError(f"read_inspector_profile: {profile_path} lacks string fields {missing}; required {required}")
    if not _HEX64.match(profile["source_sha256"]):
        raise ValueError(f"read_inspector_profile: source_sha256 in {profile_path} is {profile['source_sha256']!r}, expected 64 hex characters")
    out = {"path": profile_path.as_posix(), "profile": profile.get("profile", ""), "source_spec": profile["source_spec"], "asset_usd": profile["asset_usd"], "source_sha256": profile["source_sha256"]}
    print(f"read_inspector_profile path={profile_path} profile={out['profile']!r} source_spec={out['source_spec']} asset_usd={out['asset_usd']} source_sha256={out['source_sha256'][:16]}", flush=True)
    return out


def scene_references(entry_path) -> list[str]:
    """We list every absolute asset reference written as @/path@ in a text USD layer, in file order without repeats."""
    target = Path(entry_path)
    if not target.is_file():
        raise FileNotFoundError(f"scene_references: no file at {target}")
    text = target.read_bytes().decode("utf-8", errors="replace")
    refs = []
    for match in _ABSOLUTE_REFERENCE.finditer(text):
        if match.group(1) not in refs:
            refs.append(match.group(1))
    print(f"scene_references path={target} references={len(refs)}", flush=True)
    return refs


def resolve_scene_pointer(pointer) -> dict:
    """We hash a referenced USD, read its sublayers with a text scan or the known crate alias layout, and locate the published version directory and manifest it resolves to."""
    given = Path(pointer)
    record = {
        "pointer_path": given.as_posix(), "pointer_realpath": "", "pointer_sha256": "", "pointer_bytes": "",
        "sublayers": [], "resolved_layers": [], "resolution_method": METHOD_UNRESOLVED, "resolution_note": "",
        "version_path": "", "manifest_path": "", "manifest_sha256": "", "current_version_path": "", "resolved_is_current": "",
    }
    if not given.is_file():
        record["resolution_note"] = f"pointer {given} is not a file"
        print(f"resolve_scene_pointer pointer={given} missing", flush=True)
        return record
    record["pointer_realpath"] = Path(os.path.realpath(given)).as_posix()
    record["pointer_sha256"] = sha256_file(given)
    record["pointer_bytes"] = given.stat().st_size
    sublayers, method, note = _read_sublayers(given)
    record["sublayers"] = sublayers
    record["resolution_method"] = method
    record["resolution_note"] = note
    for sub in sublayers:
        resolved = Path(os.path.normpath(given.parent / sub)) if not os.path.isabs(sub) else Path(sub)
        layer = {"sublayer": sub, "path": resolved.as_posix(), "realpath": Path(os.path.realpath(resolved)).as_posix(), "sha256": "", "bytes": ""}
        if resolved.is_file():
            layer["sha256"] = sha256_file(resolved)
            layer["bytes"] = resolved.stat().st_size
        else:
            print(f"resolve_scene_pointer pointer={given} sublayer={sub} resolves to {resolved} which is missing", flush=True)
        record["resolved_layers"].append(layer)
    anchor = Path(record["resolved_layers"][0]["realpath"]) if record["resolved_layers"] else Path(record["pointer_realpath"])
    version_dir = _version_dir(anchor)
    if version_dir is not None:
        record["version_path"] = version_dir.as_posix()
        manifest = version_dir / PUBLICATION_MANIFEST
        record["manifest_path"] = manifest.as_posix()
        record["manifest_sha256"] = sha256_file(manifest)
        current = version_dir.parent.parent / CURRENT_POINTER
        if current.exists() or current.is_symlink():
            record["current_version_path"] = Path(os.path.realpath(current)).as_posix()
            record["resolved_is_current"] = record["current_version_path"] == version_dir.as_posix()
    print(f"resolve_scene_pointer pointer={given} method={method} sublayers={len(sublayers)} version_path={record['version_path'] or 'none'} manifest_sha256={record['manifest_sha256'][:16] or 'none'} current={record['current_version_path'] or 'none'} is_current={record['resolved_is_current']}", flush=True)
    return record


def input_identity(base_root, factory_root, settings: dict) -> dict:
    """We hash every pinned and composed input of a run under BASE_ROOT and FACTORY_ROOT for the scene SETTINGS select, and return the identity document."""
    base = Path(base_root)
    factory = Path(factory_root)
    if not base.is_dir():
        raise FileNotFoundError(f"input_identity: base root {base} is not a directory")
    if not factory.is_dir():
        raise FileNotFoundError(f"input_identity: factory root {factory} is not a directory")
    for key in ("scene_source", "group1_scene_mode"):
        if key not in settings:
            raise ValueError(f"input_identity: settings lack {key!r}; detected keys {sorted(settings)}")
    print(f"input_identity start base_root={base} factory_root={factory} scene={settings['scene_source']}/{settings['group1_scene_mode']}", flush=True)
    pins = read_pins(base)
    profile = read_inspector_profile(base)
    records: list[dict] = []
    capture_name = CAPTURE_MODULE.name
    _add_record(records, RECORD_INSPECTOR_PROFILE, Path(profile["path"]), "", "base_code")
    _add_record(records, RECORD_INSPECTOR_SPEC, Path(profile["source_spec"]), profile["source_sha256"], f"{PROFILE_FILE}:source_sha256")
    _add_record(records, RECORD_INSPECTOR_ASSET, Path(profile["asset_usd"]), "", f"{PROFILE_FILE}:asset_usd")
    inspector_manifest = Path(profile["asset_usd"]).parent / PUBLICATION_MANIFEST
    if inspector_manifest.is_file():
        _add_record(records, RECORD_INSPECTOR_ASSET_MANIFEST, inspector_manifest, "", "publication_manifest")
    else:
        print(f"input_identity inspector asset version manifest absent path={inspector_manifest}", flush=True)
    _add_record(records, RECORD_FACTORY_REPLICATOR, factory / FACTORY_REPLICATOR, pins["FACTORY_SHA256"]["value"], f"{capture_name}:{pins['FACTORY_SHA256']['line']} FACTORY_SHA256")
    _add_record(records, RECORD_FACTORY_LABELS, factory / FACTORY_LABELS, pins["FACTORY_LABELS_SHA256"]["value"], f"{capture_name}:{pins['FACTORY_LABELS_SHA256']['line']} FACTORY_LABELS_SHA256")
    _add_record(records, RECORD_GROUP2_SCHEMA, Path(pins["GROUP2_SCHEMA_REFERENCE"]["value"]), pins["GROUP2_SCHEMA_SHA256"]["value"], f"{capture_name}:{pins['GROUP2_SCHEMA_SHA256']['line']} GROUP2_SCHEMA_SHA256")
    for relative in BASE_CODE_MODULES:
        module_path = base / relative
        if module_path.is_file():
            _add_record(records, f"base_module_{module_path.stem}", module_path, "", "base_code_module")
        else:
            print(f"input_identity base module absent path={module_path}", flush=True)
    scene = _scene_identity(base, settings, records)
    first_pointer = scene["pointers"][0] if scene["pointers"] else None
    # the pair_manifest columns of README section 7; they ride flat for a consumer that reads them by column name and mirrored under summary for one that groups them
    summary = {
        "inspector_profile_sha256": _record_sha(records, RECORD_INSPECTOR_PROFILE),
        "inspector_spec_sha256": _record_sha(records, RECORD_INSPECTOR_SPEC),
        "inspector_asset_sha256": _record_sha(records, RECORD_INSPECTOR_ASSET),
        "factory_replicator_sha256": _record_sha(records, RECORD_FACTORY_REPLICATOR),
        "factory_labels_sha256": _record_sha(records, RECORD_FACTORY_LABELS),
        "scene_entry_sha256": scene["main_entry_sha256"],
        "scene_resolved_version_path": first_pointer["version_path"] if first_pointer else "",
        "scene_resolved_manifest_sha256": first_pointer["manifest_sha256"] if first_pointer else "",
    }
    if tuple(summary) != SUMMARY_KEYS:
        raise ValueError(f"input_identity summary keys {tuple(summary)} differ from SUMMARY_KEYS {SUMMARY_KEYS}")
    identity = {
        "schema_version": schema.SCHEMA_VERSION,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_root": base.as_posix(),
        "factory_root": factory.as_posix(),
        "settings": {"scene_source": settings["scene_source"], "group1_scene_mode": settings["group1_scene_mode"]},
        "base_git": git_identity(base),
        "pins": pins,
        "inspector_profile": profile,
        "scene": scene,
        "records": records,
        **summary,
        "summary": dict(summary),
    }
    pinned = sum(1 for record in records if record["expected_sha256"])
    matched = sum(1 for record in records if record["matches_expected"] is True)
    print(f"input_identity done records={len(records)} pinned={pinned} matched={matched} scene_version={summary['scene_resolved_version_path'] or 'none'}", flush=True)
    return identity


def pin_check(identity: dict) -> list[str]:
    """We return one human-readable line per pinned input whose on-disk hash differs from its pin, per required file that is missing, and per scene pointer that did not resolve."""
    records = _records(identity, "pin_check")
    mismatches = []
    for record in records:
        if record["sha256"] == "":
            expected = f" (expected {record['expected_sha256']} per {record['source']})" if record["expected_sha256"] else ""
            mismatches.append(f"{record['name']}: missing file {record['path']}{expected}")
        elif record["expected_sha256"] and record["matches_expected"] is not True:
            mismatches.append(f"{record['name']}: {record['path']} sha256 detected {record['sha256']} expected {record['expected_sha256']} per {record['source']}")
    pointers = identity.get("scene", {}).get("pointers", [])
    for pointer in pointers:
        if pointer["resolution_method"] == METHOD_UNRESOLVED:
            mismatches.append(f"scene_pointer: {pointer['pointer_path']} did not resolve to a published version (sha256 {pointer['pointer_sha256'] or 'missing'})")
        for layer in pointer["resolved_layers"]:
            if layer["sha256"] == "":
                mismatches.append(f"scene_pointer: {pointer['pointer_path']} sublayer {layer['sublayer']} resolves to missing file {layer['path']}")
    pinned = sum(1 for record in records if record["expected_sha256"])
    print(f"pin_check records={len(records)} pinned={pinned} pointers={len(pointers)} mismatches={len(mismatches)}", flush=True)
    for line in mismatches:
        print(f"pin_check mismatch {line}", flush=True)
    return mismatches


def renderer_settings(settings: dict, factory_root, base_root=None) -> dict:
    """We record the renderer tokens, spp, resolution, the Factory defaults for denoiser and max bounces, and the live adapter's capture strategy and multi-GPU flag, each tagged with its source and line."""
    replicator = Path(factory_root) / FACTORY_REPLICATOR
    if not replicator.is_file():
        raise FileNotFoundError(f"renderer_settings: factory root {factory_root} has no {FACTORY_REPLICATOR}")
    base = Path(base_root) if base_root is not None else default_base_root()
    capture_module = base / CAPTURE_MODULE
    if not capture_module.is_file():
        raise FileNotFoundError(f"renderer_settings: base root {base} has no {CAPTURE_MODULE}, the live adapter that sets the capture strategy and the multi-GPU flag")
    for key in ("pt_spp", "resolution_w", "resolution_h"):
        if key not in settings:
            raise ValueError(f"renderer_settings: settings lack {key!r}; detected keys {sorted(settings)}")
    values = {
        "pt_spp": {"value": int(settings["pt_spp"]), "source": SOURCE_KNOB, "evidence": "R2P_PT_SPP", "line": None},
        "resolution_w": {"value": int(settings["resolution_w"]), "source": SOURCE_KNOB, "evidence": "R2P_RESOLUTION", "line": None},
        "resolution_h": {"value": int(settings["resolution_h"]), "source": SOURCE_KNOB, "evidence": "R2P_RESOLUTION", "line": None},
    }
    unknown = []
    for source_path, patterns in ((replicator, _FACTORY_PATTERNS), (capture_module, _CAPTURE_PATTERNS)):
        text = source_path.read_text(encoding="utf-8")
        for name, (pattern, cast) in patterns.items():
            match = pattern.search(text)
            if match is None:
                values[name] = {"value": None, "source": SOURCE_UNKNOWN, "evidence": f"{source_path}: no match for {pattern.pattern}", "line": None}
                unknown.append(name)
                continue
            raw = match.group(1)
            value = (raw == "True") if cast is bool else cast(raw)
            line = text.count("\n", 0, match.start(1)) + 1
            values[name] = {"value": value, "source": SOURCE_CODE, "evidence": f"{source_path}:{line}", "line": line}
    tokens_match = values["realtime_renderer"]["value"] == pairs.RENDERER_CODE_NAMES["rasterized"] and values["pathtraced_renderer"]["value"] == pairs.RENDERER_CODE_NAMES["path_traced"]
    out = {
        "replicator_path": replicator.as_posix(),
        "replicator_sha256": sha256_file(replicator),
        "capture_module_path": capture_module.as_posix(),
        "capture_module_sha256": sha256_file(capture_module),
        "settings": values,
        "unknown": unknown,
        "tokens_match_arm_labels": tokens_match,
    }
    out["digest"] = renderer_settings_digest(out)
    print(f"renderer_settings replicator={replicator} capture_module={capture_module} realtime={values['realtime_renderer']['value']!r} pathtraced={values['pathtraced_renderer']['value']!r} pt_spp={values['pt_spp']['value']} resolution={values['resolution_w']['value']}x{values['resolution_h']['value']} denoiser={values['pt_denoiser']['value']!r}@{values['pt_denoiser']['line']} max_bounces={values['pt_max_bounces']['value']!r}@{values['pt_max_bounces']['line']} capture_strategy={values['capture_strategy']['value']!r}@{values['capture_strategy']['line']} multi_gpu={values['multi_gpu']['value']!r}@{values['multi_gpu']['line']} unknown={unknown} tokens_match_arm_labels={tokens_match} digest={out['digest']}", flush=True)
    if unknown:
        print(f"renderer_settings could not find {unknown}; their values are recorded as unknown, never guessed", flush=True)
    return out


def renderer_settings_digest(d: dict) -> str:
    """We digest the canonical JSON of the setting values only, so a moved line number never changes the digest but any changed value does."""
    if not isinstance(d, dict) or "settings" not in d:
        raise ValueError(f"renderer_settings_digest expects the renderer_settings dict, detected {type(d).__name__}")
    values = {name: entry["value"] for name, entry in d["settings"].items()}
    return streams.digest16(streams.canonical_json(values))


def default_base_root() -> Path:
    """We resolve the base package directory as README section 2 defines it: R2P_BASE_ROOT, else INSPECTION_ROOT, else the team clone path."""
    default = os.environ.get("INSPECTION_ROOT") or (Path.home() / "jwst_inspect" / "autonomous" / "src" / "jwst_code").as_posix()
    return Path(knob_str("R2P_BASE_ROOT", default))


def harness_identity(repo_dir) -> dict:
    """We record the harness tree's git identity flat beside the interpreter, host and the sha256 of every module of this package."""
    package_dir = Path(__file__).resolve().parent
    modules = {}
    for module_path in sorted(package_dir.glob("*.py")):
        modules[module_path.name] = sha256_file(module_path)
    modules[schema.SCHEMA_PATH.name] = sha256_file(schema.SCHEMA_PATH)
    out = {
        **git_identity(repo_dir),
        "package_dir": package_dir.as_posix(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "node": platform.node(),
        "schema_version": schema.SCHEMA_VERSION,
        "derivation_version": streams.DERIVATION_VERSION,
        "module_sha256": modules,
    }
    print(f"harness_identity repo_dir={repo_dir} commit={out['commit'][:12]} dirty={out['dirty']} modules={len(modules)} python={out['python']} node={out['node']}", flush=True)
    return out


def identity_records(identity: dict) -> list[dict]:
    """We turn the identity records into schema-valid identity_records rows."""
    records = _records(identity, "identity_records")
    rows = [{column: record[column] for column in schema.columns("identity_records")} for record in records]
    schema.validate_table("identity_records", rows)
    return rows


def write_identity(path, identity: dict) -> Path:
    """We write IDENTITY as JSON through a temporary file and os.replace, never under a forbidden tree."""
    if not isinstance(identity, dict):
        raise ValueError(f"write_identity expects a dict, detected {type(identity).__name__}")
    target = pairs.refuse_forbidden_root(Path(path), "write_identity")
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(identity, indent=2, sort_keys=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    print(f"write_identity path={target} bytes={target.stat().st_size} keys={len(identity)}", flush=True)
    return target


def load_identity(path) -> dict:
    """We read an identity document written by write_identity."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"load_identity: no identity at {source}")
    with open(source, encoding="utf-8") as fh:
        identity = json.load(fh)
    if not isinstance(identity, dict):
        raise ValueError(f"load_identity: {source} holds {type(identity).__name__}, expected an object")
    print(f"load_identity path={source} keys={len(identity)} records={len(identity.get('records', []))}", flush=True)
    return identity


def _git(directory: Path, *args: str) -> dict:
    """We run one git command in DIRECTORY under the C locale and return its streams and return code without raising."""
    try:
        completed = subprocess.run(["git", *args], cwd=directory, capture_output=True, text=True, check=False, env={**os.environ, **_GIT_ENV})
    except OSError as exc:
        return {"returncode": -1, "stdout": "", "stderr": "", "error": f"git not runnable: {exc}"}
    return {"returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr, "error": ""}


def _records(identity, caller: str) -> list[dict]:
    """We fetch the records list of an identity document or refuse a document without one."""
    if not isinstance(identity, dict) or not isinstance(identity.get("records"), list):
        raise ValueError(f"{caller} expects an identity dict with a records list, detected {type(identity).__name__} with keys {sorted(identity) if isinstance(identity, dict) else 'none'}")
    return identity["records"]


def _add_record(records: list[dict], name: str, path: Path, expected: str, source: str) -> dict:
    """We append one identity record, hashing PATH when present and recording an empty digest with a printed notice when it is missing."""
    unique = name
    suffix = 2
    while any(record["name"] == unique for record in records):
        unique = f"{name}_{suffix}"
        suffix += 1
    if unique != name:
        print(f"identity record name {name!r} already present; recording {path} as {unique!r}", flush=True)
    record = {"name": unique, "path": path.as_posix(), "sha256": "", "bytes": "", "expected_sha256": expected, "matches_expected": "", "source": source}
    if path.is_file():
        record["sha256"] = sha256_file(path)
        record["bytes"] = path.stat().st_size
        if expected:
            record["matches_expected"] = record["sha256"] == expected
    else:
        print(f"identity record {unique} missing path={path} expected={expected or 'none'} source={source}", flush=True)
        if expected:
            record["matches_expected"] = False
    records.append(record)
    return record


def _record_sha(records: list[dict], name: str) -> str:
    """We return the sha256 of the named record."""
    for record in records:
        if record["name"] == name:
            return record["sha256"]
    raise KeyError(f"identity record {name!r} absent; present {[r['name'] for r in records]}")


def _record_name_for(records: list[dict], path: str) -> str:
    """We return the name of the record that already hashed PATH."""
    for record in records:
        if record["path"] == path:
            return record["name"]
    raise KeyError(f"no identity record hashed {path}; present {[r['path'] for r in records]}")


def _scene_identity(base: Path, settings: dict, records: list[dict]) -> dict:
    """We hash the scene entry files of the configured mode, list every absolute asset they reference with the record that hashed it, and resolve the USD pointers the main entry composes."""
    scene = {"scene_source": settings["scene_source"], "mode": settings["group1_scene_mode"], "entry_dir": (base / SCENE_DIR).as_posix(), "main_entry": "", "main_entry_sha256": "", "entry_files": [], "references": [], "pointers": []}
    if settings["scene_source"] != "group1":
        print(f"input_identity scene_source={settings['scene_source']!r} composes no group1 entry files; nothing hashed for the scene", flush=True)
        return scene
    mode = settings["group1_scene_mode"]
    if mode not in SCENE_ENTRY_FILES:
        raise ValueError(f"input_identity: group1_scene_mode={mode!r} is not a known mode; known {sorted(SCENE_ENTRY_FILES)}")
    scene_dir = base / SCENE_DIR
    main_entry = scene_dir / SCENE_MAIN_ENTRY[mode]
    scene["main_entry"] = main_entry.as_posix()
    for filename in SCENE_ENTRY_FILES[mode]:
        entry = scene_dir / filename
        record = _add_record(records, f"scene_entry_{entry.stem}", entry, "", "scene_entry")
        scene["entry_files"].append(entry.as_posix())
        if entry == main_entry:
            scene["main_entry_sha256"] = record["sha256"]
    if scene["main_entry_sha256"] == "":
        raise FileNotFoundError(f"input_identity: main scene entry {main_entry} for mode {mode!r} is missing")
    hashed_paths = {record["path"] for record in records}
    main_refs: list[str] = []
    for filename in SCENE_ENTRY_FILES[mode]:
        entry = scene_dir / filename
        if entry.suffix != ".usda" or not entry.is_file():
            continue
        refs = scene_references(entry)
        if entry == main_entry:
            main_refs = refs
        for ref in refs:
            # a reference already hashed under another record keeps that record's name so the listing stays complete
            if ref in hashed_paths:
                name = _record_name_for(records, ref)
            else:
                name = _add_record(records, f"scene_reference_{Path(ref).stem}", Path(ref), "", f"scene_reference:{entry.name}")["name"]
                hashed_paths.add(ref)
            scene["references"].append({"from": entry.as_posix(), "path": ref, "record": name})
    usd_refs = [ref for ref in main_refs if Path(ref).suffix in USD_SUFFIXES]
    if not usd_refs:
        raise ValueError(f"input_identity: main scene entry {main_entry} references no absolute USD target; detected references {main_refs}")
    for ref in usd_refs:
        pointer = resolve_scene_pointer(ref)
        scene["pointers"].append(pointer)
        for layer in pointer["resolved_layers"]:
            if layer["path"] not in hashed_paths and layer["sha256"]:
                _add_record(records, f"scene_resolved_layer_{Path(layer['path']).stem}", Path(layer["path"]), "", f"scene_pointer_sublayer:{Path(ref).name}")
                hashed_paths.add(layer["path"])
        if pointer["manifest_path"] and pointer["manifest_path"] not in hashed_paths:
            _add_record(records, RECORD_SCENE_RESOLVED_MANIFEST, Path(pointer["manifest_path"]), "", f"publication_manifest:{Path(pointer['version_path']).name}")
            hashed_paths.add(pointer["manifest_path"])
    if len(usd_refs) > 1:
        print(f"input_identity main entry {main_entry} references {len(usd_refs)} USD targets; the flat summary names the first, every pointer is recorded", flush=True)
    print(f"input_identity scene mode={mode} entries={len(scene['entry_files'])} references={len(scene['references'])} pointers={len(scene['pointers'])} main_entry_sha256={scene['main_entry_sha256'][:16]}", flush=True)
    return scene


def _read_sublayers(pointer: Path) -> tuple[list[str], str, str]:
    """We read the sublayer paths of POINTER by scanning a text layer's subLayers block or a crate's alias layout, else report unresolved, without any USD runtime."""
    data = pointer.read_bytes()
    if data.startswith(CRATE_MAGIC):
        sublayers = _crate_layout_sublayers(pointer, data)
        if sublayers:
            return sublayers, METHOD_CRATE, "crate token table is compressed; the ./<alias> token found in the crate bytes names a sibling alias directory holding <alias>.usd*, the kept_top_level pointer layout of LEGACY_PATHS.csv"
        return [], METHOD_UNRESOLVED, "crate token table is compressed and no ./<alias> token with a sibling alias directory was found"
    text = data.decode("utf-8", errors="replace")
    block = _SUBLAYERS_BLOCK.search(text)
    if block is None:
        return [], METHOD_UNRESOLVED, "no subLayers block in the text layer"
    return [m.group(1) for m in _ANY_REFERENCE.finditer(block.group(1))], METHOD_TEXT, "subLayers block of the text layer"


def _crate_layout_sublayers(pointer: Path, data: bytes) -> list[str]:
    """We recover the sublayer of a crate pointer from the ./<alias> tokens in its bytes when a sibling alias directory holds exactly one <alias>.usd* layer."""
    # agent1.md section 4 and LEGACY_PATHS.csv row 54 verified: the legacy pointer sublayers ./<alias>/<alias>.usda through the top-level alias symlink beside it.
    found: list[str] = []
    for match in _CRATE_RELATIVE_TOKEN.finditer(data):
        token = match.group(0).decode("ascii")
        alias_dir = pointer.parent / token
        if not alias_dir.is_dir():
            print(f"resolve_scene_pointer crate token {token} has no sibling directory at {alias_dir}", flush=True)
            continue
        present = [alias_dir / f"{alias_dir.name}{suffix}" for suffix in USD_SUFFIXES if (alias_dir / f"{alias_dir.name}{suffix}").is_file()]
        if len(present) != 1:
            print(f"resolve_scene_pointer crate token {token} alias directory {alias_dir} holds {len(present)} candidate layers {[p.name for p in present]}, expected 1", flush=True)
            continue
        sublayer = f"{token}/{present[0].name}"
        if sublayer not in found:
            found.append(sublayer)
            print(f"resolve_scene_pointer crate token {token} resolves through alias directory {alias_dir} to sublayer {sublayer}", flush=True)
    return found


def _version_dir(anchor: Path) -> Path | None:
    """We walk up from ANCHOR to the nearest directory holding a publication manifest."""
    for candidate in (anchor, *anchor.parents):
        if (candidate / PUBLICATION_MANIFEST).is_file():
            return candidate
    return None
