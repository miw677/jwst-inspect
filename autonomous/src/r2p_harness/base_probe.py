"""We run inside the Isaac Lab interpreter with the base root first on sys.path and answer, without creating the Kit app, what the base offers: its profile, its verdict on planned argvs and which storage folder names its own guard accepts."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import importlib.metadata
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from r2p_harness import base


class _ParserRefusal(Exception):
    """We carry the base parser's own error text out of argparse instead of letting it exit the probe."""


# marks a config field the base did not write, distinct from one it wrote as null
_ABSENT = object()


def main() -> int:
    """We parse the mode, run it and write one JSON document atomically."""
    parser = argparse.ArgumentParser(description="Probe a jwst_code base without starting Kit.")
    parser.add_argument("mode", choices=base.PROBE_MODES)
    parser.add_argument("--out", required=True)
    parser.add_argument("--input", default="")
    args = parser.parse_args()
    started = time.monotonic()
    root = Path.cwd().resolve()
    print(f"base_probe start mode={args.mode} base_root={root} sys_path0={sys.path[0]} python={sys.executable} version={sys.version.split()[0]} pid={os.getpid()}", flush=True)
    payload = {}
    if args.input:
        with open(args.input, encoding="utf-8") as fh:
            payload = json.load(fh)
    if args.mode == "profile":
        doc = collect_profile(root)
    elif args.mode == "validate":
        doc = validate_argvs(root, payload)
    else:
        doc = storage_guard(root, payload)
    doc["contract_version"] = base.BASE_CONTRACT_VERSION
    doc["mode"] = args.mode
    doc["elapsed_s"] = round(time.monotonic() - started, 3)
    doc["heavy_modules_loaded"] = [name for name in base.HEAVY_MODULES if name in sys.modules]
    path = _write_atomic(Path(args.out), doc)
    print(f"base_probe done mode={args.mode} out={path} bytes={path.stat().st_size} elapsed_s={doc['elapsed_s']} heavy_modules_loaded={doc['heavy_modules_loaded']}", flush=True)
    return 0


def collect_profile(root: Path) -> dict:
    """We import every role from its candidate modules and read the flags, constants, pins, scene table, ranges and lock metadata the harness needs."""
    doc = {
        "base_root": root.as_posix(), "python": {"executable": sys.executable, "version": sys.version.split()[0]},
        "packages": {}, "modules": {}, "files": {}, "absent": {}, "failed_imports": {}, "missing_attrs": {}, "errors": {}, "outside_root": {}, "role_elapsed_s": {},
    }
    for package in base.PACKAGE_VERSIONS:
        try:
            doc["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            doc["packages"][package] = None
    loaded = {}
    for role, spec in base.ROLES.items():
        started = time.monotonic()
        name, module, problem = _import_role(spec["modules"])
        doc["role_elapsed_s"][role] = round(time.monotonic() - started, 3)
        # modules names only a role that imported; a candidate that exists but breaks is kept apart from one that is missing
        doc["modules"][role] = name if module is not None else None
        if module is None:
            doc["absent"][role] = problem
            if name is not None:
                doc["failed_imports"][role] = name
            print(f"base_probe role={role} module=none failed_candidate={name} optional={spec['optional']} problem={problem!r} elapsed_s={doc['role_elapsed_s'][role]}", flush=True)
            continue
        loaded[role] = module
        file = Path(getattr(module, "__file__", "") or "").resolve()
        doc["files"][role] = file.as_posix()
        if root not in file.parents:
            doc["outside_root"][role] = file.as_posix()
        members = [spec[key] for key in base.ROLE_MEMBER_KEYS if key in spec]
        missing = [member for member in members if not hasattr(module, member)]
        if missing:
            doc["missing_attrs"][role] = missing
        print(f"base_probe role={role} module={name} file={file} under_base_root={root in file.parents} missing_members={missing} elapsed_s={doc['role_elapsed_s'][role]}", flush=True)
    if "launcher" in loaded and not doc["missing_attrs"].get("launcher"):
        _section(doc, "launcher", lambda: _launcher_section(doc, loaded["launcher"]))
    else:
        doc.update(launcher=None, flags={}, observation_sources=[], session_close_supported=False, app_launcher_args=f"launcher role absent or incomplete: {doc['absent'].get('launcher') or doc['missing_attrs'].get('launcher')}")
    for role in ("run_config", "recorder", "storage", "capture", "session"):
        spec = base.ROLES[role]
        if role in loaded:
            _section(doc, spec["section"], lambda module=loaded[role], role=role: _attrs_section(doc, role, module))
        else:
            doc[spec["section"]] = None
    if "run_config" in loaded and callable(getattr(loaded["run_config"], base.ROLES["run_config"]["defaults_call"], None)):
        _section(doc, base.RUN_CONFIG_DEFAULTS_SECTION, lambda: _run_config_defaults(loaded["run_config"]))
    else:
        doc[base.RUN_CONFIG_DEFAULTS_SECTION] = None
    spec = base.ROLES["inspector"]
    if "inspector" in loaded and not doc["missing_attrs"].get("inspector"):
        _section(doc, spec["section"], lambda: {field: _plain(getattr(loaded["inspector"], spec["profile_attr"]).get(field)) for field in spec["profile_fields"]})
    else:
        doc[spec["section"]] = None
    if "scenes" in loaded:
        _section(doc, base.ROLES["scenes"]["section"], lambda: _attrs_section(doc, "scenes", loaded["scenes"]).get(base.ROLES["scenes"]["attrs"][0]))
    else:
        doc[base.ROLES["scenes"]["section"]] = None
    for role, build in (("runtime_assets", _runtime_assets_section), ("asset_baseline", _asset_baseline_section)):
        if role in loaded and not doc["missing_attrs"].get(role):
            _section(doc, base.ROLES[role]["section"], lambda module=loaded[role], build=build: build(module))
        else:
            doc[base.ROLES[role]["section"]] = None
    print(f"base_probe profile roles_found={sorted(loaded)} absent={sorted(doc['absent'])} failed_imports={sorted(doc['failed_imports'])} missing_attrs={doc['missing_attrs']} errors={sorted(doc['errors'])} flags={len(doc.get('flags') or {})} session_close_supported={doc.get('session_close_supported')}", flush=True)
    return doc


def validate_argvs(root: Path, payload: dict) -> dict:
    """We parse each planned argv with the base parser plus the Isaac Lab launcher arguments and apply the base's own run-config validator, recording its verdict verbatim."""
    argvs = payload.get("argvs")
    if not isinstance(argvs, dict) or not argvs:
        raise ValueError(f"validate payload needs a non-empty argvs mapping of label to argv, detected {type(argvs).__name__}")
    launcher_name, launcher, problem = _import_role(base.ROLES["launcher"]["modules"])
    config_name, config_module, config_problem = _import_role(base.ROLES["run_config"]["modules"])
    if launcher is None or config_module is None:
        raise ImportError(f"validate needs the launcher and run_config roles: launcher={launcher_name} ({problem}) run_config={config_name} ({config_problem})")
    adder = _app_launcher_adder()
    apply = getattr(config_module, base.ROLES["run_config"]["apply"])
    # the launcher's own device step after the validator, when it has one; without it the parsed device goes to AppLauncher unchanged
    resolver_name = base.ROLES["launcher"]["device_resolver"]
    resolver = getattr(launcher, resolver_name, None)
    resolver = resolver if callable(resolver) else None
    results = {}
    for label, argv in argvs.items():
        started = time.monotonic()
        arguments = base.launcher_args(argv)
        result = {"ok": False, "stage": "parse", "error": "", "error_type": "", "launcher_refusal": True, "argv_sha256": hashlib.sha256(json.dumps(arguments).encode("utf-8")).hexdigest()}
        parser = getattr(launcher, base.ROLES["launcher"]["parser_factory"])()
        adder(parser)
        parser.error = _raise_refusal
        device_dest, factory_dest = _dest(parser, base.DEVICE_FLAG), _dest(parser, base.FACTORY_ROOT_FLAG)
        try:
            args = parser.parse_args(arguments)
        except _ParserRefusal as exc:
            result.update(error=str(exc), error_type="argparse")
            results[label] = result
            print(f"base_probe validate label={label} ok=False stage=parse error={str(exc)!r}", flush=True)
            continue
        result["stage"] = "apply"
        device_parsed = _plain(getattr(args, device_dest, None)) if device_dest else None
        try:
            config = apply(args)
            if resolver is not None:
                resolver(args)
        except Exception as exc:
            # the launcher turns ValueError and OSError from the validator and the device step into parser.error before Kit; anything else would crash it
            result.update(error=str(exc), error_type=type(exc).__name__, launcher_refusal=isinstance(exc, (ValueError, OSError)))
            results[label] = result
            print(f"base_probe validate label={label} ok=False stage=apply error_type={type(exc).__name__} error={str(exc)!r}", flush=True)
            continue
        result["stage"] = "conditions"
        try:
            conditions = _conditions_stage(config_module, parser, args)
        except Exception as exc:
            # the launcher composes these after Kit starts, so the flight would fail inside the app rather than at parser.error
            result.update(error=str(exc), error_type=type(exc).__name__, launcher_refusal=False)
            results[label] = result
            print(f"base_probe validate label={label} ok=False stage=conditions error_type={type(exc).__name__} error={str(exc)!r}", flush=True)
            continue
        result["conditions"] = conditions
        plain = _plain(config)
        fields, missing = {}, []
        for name in base.CONFIG_FIELDS:
            value = base.config_field(plain if isinstance(plain, dict) else {}, name, _ABSENT)
            if value is _ABSENT:
                missing.append(name)
                value = None
            fields[name] = value
        missing_required = [name for name in base.REQUIRED_CONFIG_FIELDS if name in missing]
        result.update(fields)
        result.update({
            "missing_fields": missing, "factory_root_arg": _plain(getattr(args, factory_dest, None)) if factory_dest else None,
            "device_parsed": device_parsed, "device_resolver": resolver_name if resolver is not None else None,
            "device_effective": _plain(getattr(args, device_dest, None)) if device_dest else None,
            "config_sha256": hashlib.sha256(json.dumps(plain, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
            "config": plain,
        })
        if missing_required:
            # the base accepted the argv, but without these fields we cannot judge capture, seed or Factory root, so we refuse instead of reading None
            result.update(ok=False, stage="fields", launcher_refusal=False, error_type="missing_fields", error=f"resolved config lacks required fields {missing_required}; detected top-level keys {sorted(plain) if isinstance(plain, dict) else type(plain).__name__}")
            print(f"base_probe validate label={label} ok=False stage=fields missing_required={missing_required} missing={missing}", flush=True)
        else:
            result.update(ok=True, stage="done", launcher_refusal=False)
            print(f"base_probe validate label={label} ok=True schema={result['config_schema']} stream={result['stream']} capture_enabled={result['capture_enabled']} survey_mode={result['survey_mode']} seed={result['seed']} factory_root_effective={result['factory_root_effective']} device_parsed={device_parsed} device_effective={result['device_effective']} device_resolver={result['device_resolver']} missing_fields={missing} conditions_parsed={conditions['parsed']} conditions_mission={conditions['mission']} config_sha256={result['config_sha256'][:16]} elapsed_s={time.monotonic() - started:.2f}", flush=True)
        results[label] = result
    return {"base_root": root.as_posix(), "launcher_module": launcher_name, "run_config_module": config_name, "results": results}


def storage_guard(root: Path, payload: dict) -> dict:
    """We construct the base's own image storage for each candidate folder name inside a temporary folder under the given scratch and record whether its guard accepts the layout."""
    scratch = Path(str(payload.get("scratch") or ""))
    if not payload.get("scratch") or not scratch.is_dir():
        raise FileNotFoundError(f"storage payload needs an existing scratch directory, detected {payload.get('scratch')!r}")
    names = list(payload.get("names") or base.STORAGE_DIR_CANDIDATES)
    spec = base.ROLES["storage"]
    kwargs = {keyword: int(payload[key]) for key, keyword in spec["guard_kwargs"].items() if payload.get(key) is not None}
    name, module, problem = _import_role(spec["modules"])
    if module is None:
        raise ImportError(f"storage role absent: {problem}")
    guard = getattr(module, spec["guard_class"])
    results = {}
    for candidate in names:
        with tempfile.TemporaryDirectory(prefix="r2p_storage_probe_", dir=scratch) as tmp:
            retention = Path(tmp) / base.STORAGE_PROBE_RETENTION
            image_root = retention / base.STORAGE_PROBE_RUN_ID / candidate
            try:
                storage = guard(image_root, **{spec["guard_retention_kwarg"]: retention}, **kwargs)
            except Exception as exc:
                results[candidate] = {"accepted": False, "error": f"{type(exc).__name__}: {exc}"}
            else:
                getattr(storage, spec["guard_close"])()
                results[candidate] = {"accepted": True, "error": ""}
        print(f"base_probe storage candidate={candidate} accepted={results[candidate]['accepted']} error={results[candidate]['error']!r} kwargs={kwargs}", flush=True)
    accepted = [candidate for candidate in names if results[candidate]["accepted"]]
    return {"base_root": root.as_posix(), "storage_module": name, "scratch": scratch.as_posix(), "candidates": names, "results": results, "chosen": accepted[0] if accepted else None}


def _launcher_section(doc: dict, launcher) -> dict:
    """We read every long option of the base parser plus the Isaac Lab launcher arguments, the observation sources and the session close capability."""
    spec = base.ROLES["launcher"]
    parser = getattr(launcher, spec["parser_factory"])()
    try:
        _app_launcher_adder()(parser)
        doc["app_launcher_args"] = True
    except Exception as exc:
        doc["app_launcher_args"] = f"{type(exc).__name__}: {exc}"
    flags = {}
    for action in parser._actions:
        for option in action.option_strings:
            if option.startswith("--"):
                flags[option] = {"dest": action.dest, "choices": _plain(action.choices), "nargs": _plain(action.nargs), "default": _plain(action.default)}
    doc["flags"] = flags
    attrs = _attrs_section(doc, "launcher", launcher)
    doc["observation_sources"] = attrs.get(spec["attrs"][0])
    choices = (flags.get(base.COMMAND_FLAG) or {}).get("choices") or []
    doc["session_close_supported"] = base.SESSION_CLOSE_COMMAND in choices
    resolver = spec["device_resolver"] if callable(getattr(launcher, spec["device_resolver"], None)) else None
    return {"module": launcher.__name__, "parser_factory": spec["parser_factory"], "flag_count": len(flags), "device_resolver": resolver}


def _attrs_section(doc: dict, role: str, module) -> dict:
    """We read a role's attributes one at a time, recording each missing one under missing_attrs instead of losing the whole section."""
    spec = base.ROLES[role]
    out, missing = {}, []
    for attr in (*spec.get("attrs", ()), *spec.get("info_attrs", ())):
        if hasattr(module, attr):
            out[attr] = _plain(getattr(module, attr))
        else:
            missing.append(attr)
    if missing:
        known = doc["missing_attrs"].setdefault(role, [])
        known += [name for name in missing if name not in known]
        print(f"base_probe role={role} missing_attrs={missing} informational={[name for name in missing if name in spec.get('info_attrs', ())]}", flush=True)
    return out


def _run_config_defaults(module) -> dict:
    """We read the top-level fields of the base's own run-config defaults, the survey mode they carry, the value of every run-config dimension and whether the module offers the condition translation."""
    spec = base.ROLES["run_config"]
    config = _plain(getattr(module, spec["defaults_call"])())
    if not isinstance(config, dict):
        raise TypeError(f"{module.__name__}.{spec['defaults_call']}() returned {type(config).__name__}, expected the default run-config dict")
    out = {"fields": sorted(config), base.SURVEY_MODE_FIELD: config.get(base.SURVEY_MODE_FIELD), "conditions_call": callable(getattr(module, spec["conditions_call"], None)), "mission_class": isinstance(getattr(module, spec["mission_class"], None), type), "dimensions": base.dimension_defaults(config)}
    print(f"base_probe run_config_defaults fields={len(out['fields'])} {base.SURVEY_MODE_FIELD}={out[base.SURVEY_MODE_FIELD]!r} conditions_call={out['conditions_call']} mission_class={out['mission_class']} dimensions={ {key: entry['value'] for key, entry in out['dimensions'].items() if entry['offered']} }", flush=True)
    return out


def _conditions_stage(config_module, parser, args) -> dict:
    """We pass the parsed condition flags through the base's own relative-motion translation and its mission dataclass checks, the steps the launcher runs after Kit starts, returning the parsed values and the mission fields they produce."""
    spec = base.ROLES["run_config"]
    dests = {key: _dest(parser, flags[0]) for key, flags, _kind, _neutral in base.CONDITION_FLAGS}
    parsed = {key: _plain(getattr(args, dest, None)) for key, dest in dests.items() if dest is not None}
    translate = getattr(config_module, spec["conditions_call"], None)
    mission_class = getattr(config_module, spec["mission_class"], None)
    if not callable(translate) or not isinstance(mission_class, type) or any(dests[name] is None for name in base.CONDITION_MISSION_INPUTS):
        return {"parsed": parsed, "translated": None, "mission": None}
    translated = translate(args)
    inputs = {name: getattr(args, dests[name]) for name in base.CONDITION_MISSION_INPUTS}
    # dataclasses.replace runs the base dataclass's own __post_init__ checks on the composed fields
    mission = dataclasses.replace(mission_class(), **inputs, **translated)
    fields = sorted({*inputs, *translated})
    return {"parsed": parsed, "translated": _plain(translated), "mission": {name: _plain(getattr(mission, name)) for name in fields}}


def _runtime_assets_section(module) -> dict:
    """We read the runtime inventory metadata and resolve every inventory entry through the base's own path function."""
    spec = base.ROLES["runtime_assets"]
    out = _plain(getattr(module, spec["metadata_call"])())
    lock_path = Path(getattr(module, spec["lock_attr"]))
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if spec["inventory_key"] not in lock:
        raise KeyError(f"runtime inventory {lock_path} has no {spec['inventory_key']!r} key; detected keys {sorted(lock)}")
    entries = lock[spec["inventory_key"]]
    resolve = getattr(module, spec["path_call"])
    out["lock_path"] = lock_path.resolve().as_posix()
    out["locked_paths"] = {name: Path(resolve(name)).as_posix() for name in sorted(entries)}
    # a base that pins published versions composed in place names them as locked tokens too; an older base has none
    published_call = getattr(module, spec["published_call"], None)
    if callable(published_call):
        published = _plain(published_call())
        clash = sorted(set(published["entries"]) & set(out["locked_paths"]))
        if clash:
            raise ValueError(f"published asset names {clash} repeat runtime inventory entries of {lock_path}")
        resolve_published = getattr(module, spec["published_path_call"])
        out["published"] = published
        out["locked_paths"].update({name: Path(resolve_published(name)).as_posix() for name in sorted(published["entries"])})
        print(f"base_probe runtime_assets published={sorted(published['entries'])} pins_sha256={published['pins_sha256'][:16]}", flush=True)
    return out


def _asset_baseline_section(module) -> dict:
    """We read the asset baseline metadata and the path of its lock document."""
    spec = base.ROLES["asset_baseline"]
    out = _plain(getattr(module, spec["metadata_call"])())
    out["lock_path"] = Path(getattr(module, spec["lock_attr"])).resolve().as_posix()
    return out


def _section(doc: dict, key: str, build) -> None:
    """We fill one profile section, recording the error under errors instead of stopping the probe."""
    started = time.monotonic()
    try:
        doc[key] = build()
    except Exception as exc:
        doc[key] = None
        doc["errors"][key] = f"{type(exc).__name__}: {exc}"
    print(f"base_probe section={key} ok={key not in doc['errors']} elapsed_s={time.monotonic() - started:.3f}{'' if key not in doc['errors'] else ' error=' + repr(doc['errors'][key])}", flush=True)


def _import_role(candidates):
    """We import the first candidate module that exists, falling through only when the candidate itself is missing, never when it fails inside."""
    tried = []
    for name in candidates:
        try:
            return name, importlib.import_module(name), ""
        except ModuleNotFoundError as exc:
            if exc.name is not None and (name == exc.name or name.startswith(exc.name + ".")):
                tried.append(f"{name}: {exc}")
                continue
            return name, None, f"{name} failed to import: {type(exc).__name__}: {exc}"
        except Exception as exc:
            return name, None, f"{name} failed to import: {type(exc).__name__}: {exc}"
    return None, None, "; ".join(tried)


def _app_launcher_adder():
    """We return the Isaac Lab function that adds its launcher arguments to a parser, without creating the app."""
    module = importlib.import_module(base.APP_LAUNCHER_MODULE)
    return getattr(getattr(module, base.APP_LAUNCHER_CLASS), base.APP_LAUNCHER_ADDER)


def _dest(parser, option: str):
    """We return the argparse dest the base parser gives OPTION, or None when the parser does not offer it."""
    return next((action.dest for action in parser._actions if option in action.option_strings), None)


def _raise_refusal(message: str):
    """We raise the parser's error text instead of exiting."""
    raise _ParserRefusal(message)


def _plain(value):
    """We turn tuples, sets, paths and other objects into JSON values, keeping dict keys as strings."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_plain(item) for item in value), key=str)
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def _write_atomic(path: Path, doc: dict) -> Path:
    """We write the document through a temporary file in the same folder and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1, sort_keys=True, default=str)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


if __name__ == "__main__":
    sys.exit(main())
