"""We hash every pinned and composed input of a run from the base's own probe profile, follow its scene layers and lock documents to the published versions with every lock link checked against the bytes on disk, extract the renderer settings, and record the git identity of the base, this package and its job script."""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

from r2p_harness import arms, base, export, pairs, schema, streams

PUBLICATION_MANIFEST = base.PUBLICATION_MANIFEST
CURRENT_POINTER = base.CURRENT_POINTER
# the Group 2 Factory layout the capture module pins: O interface/group2/group2_capture.py:302-306 / N interface/group2/group2_capture.py:331-342
FACTORY_REPLICATOR = Path("factory") / "replicator.py"
FACTORY_LABELS = Path("factory") / "class_labels.py"
# the capture module attributes behind each Group 2 pin, looked up by role in base.CAPTURE_PINS
FACTORY_PIN = base.CAPTURE_PINS["factory_replicator"]
LABELS_PIN = base.CAPTURE_PINS["factory_labels"]
SCHEMA_PATH_PIN = base.CAPTURE_PINS["schema_path"]
SCHEMA_PIN = base.CAPTURE_PINS["schema_sha256"]
GROUP1_SCENE_SOURCE = base.GROUP1_SCENE_SOURCE
# N interface/group1/asset_baseline.py:84,97,115 binds @locked:NAME@ through the runtime inventory, and :109 through the published pins for a version read in place; absent on O
LOCKED_SCHEME = "locked:"
FORM_ABSOLUTE = "absolute"
FORM_RELATIVE = "relative"
FORM_LOCKED = "locked"
# the pxr Ar default resolver keeps a bare name that is not beside its layer unanchored and leaves it to the renderer's search paths (verified on the in-tree snapshot layers, which name the core MDL modules OmniPBR.mdl and OmniSurface.mdl this way)
FORM_SEARCH_PATH = "search_path"
SEARCH_PATH_SUFFIXES = (".mdl",)
ANCHORED_PREFIXES = ("./", "../")
USD_SUFFIXES = (".usd", ".usda", ".usdc")
TEXT_USD_SUFFIX = ".usda"
# a .usd file holds either encoding, so we read its first bytes before scanning it as text
TEXT_USD_SUFFIXES = (".usda", ".usd")
CRATE_MAGIC = b"PXR-USDC"
SOURCE_KNOB = "knob"
SOURCE_CODE = "code_constant"
SOURCE_UNKNOWN = "unknown"
SOURCE_PATH = "path"
METHOD_TEXT = "text_scan"
METHOD_CRATE = "crate_layout_scan"
METHOD_LOCK_CHAIN = base.METHOD_LOCK_CHAIN
METHOD_UNRESOLVED = base.METHOD_UNRESOLVED
# a walk that ends at a file a lock document lists among its own external sources (N interface/group1/asset_lock.json raw files) is that source, not an unresolved target
METHOD_EXTERNAL_SOURCE = "lock_external_source"
# the verdict on one lock link: the bytes at a hop's source against that hop's source_sha256 and the next hop's own entry
LINK_MATCH = "match"
LINK_MISMATCH = "mismatch"
LINK_MISSING = "missing"
LINK_UNPINNED = "unpinned"
# the source tag a record gains when a lock entry pins it
LOCK_PIN_SOURCE = "lock_entry"
# the source tags of the pins a composition read in place from a published version gains (the jwst_eval mode): a file of the version held to its PUBLICATION_MANIFEST.csv row, a raw file held to the sha256 a lock document lists for it as an external source, and the version's manifest held to the base's own published pin
PUBLICATION_PIN_SOURCE = "publication_manifest_row"
EXTERNAL_PIN_SOURCE = "lock_external_entry"
BASE_PIN_SOURCE = "base_published_pin"
PIN_SOURCES = (LOCK_PIN_SOURCE, PUBLICATION_PIN_SOURCE, EXTERNAL_PIN_SOURCE, BASE_PIN_SOURCE)
# after the --set edits the launcher takes these values from the resolved run config, not from the flags we pass; base.SETTING_CONFIG_PATHS names where the base records each
CONFIG_PATHS = {name: tuple(base.SETTING_CONFIG_PATHS[key].split(".")) for name, key in (("scene_source", "scene_source"), ("group1_scene_mode", "group1_scene_mode"), ("pt_spp", "pt_spp"), ("resolution", "resolution_w resolution_h"))}
SCENE_CONFIG_SETTINGS = ("scene_source", "group1_scene_mode")
RENDER_CONFIG_SETTINGS = ("pt_spp", "resolution")
SOURCE_RESOLVED_CONFIG = "resolved_config"
SOURCE_CONFIG_SET = "config_set"
SOURCE_SETTINGS = "settings"
# a capture dimension the plan predates: the plan pinned nothing, so the base flew its inherent neutral behaviour
SOURCE_NOT_PLANNED = "not_planned"
# autonomous/sbatch/r2p_pairs.sbatch:16-24 finds this package as <script dir>/../src, so the job script that launches a run sits at <package>/../../sbatch (README section 2)
JOB_SCRIPT = Path("sbatch") / "r2p_pairs.sbatch"
# the package files a run executes or reads, every top-level module and the record schemas; README.md and tests/ never shape a run
RUNTIME_PATHSPECS = (":(glob)*.py", "schemas")
# git prints this phrase under LC_ALL=C for a directory outside any repository; every other git failure is refused, never recorded as unversioned
NOT_A_REPOSITORY = "not a git repository"
# git prints these under LC_ALL=C when HEAD holds no tree at the prefix (a path never committed); the subtree is then recorded as none
NOT_IN_HEAD = ("does not exist in 'HEAD'", "exists on disk, but not in 'HEAD'")
_GIT_ENV = {"LC_ALL": "C", "LANG": "C"}
# record names aligned with the pair_manifest columns of README section 7; cli.py reads the summary values flat by column name
RECORD_INSPECTOR_PROFILE = "inspector_profile"
RECORD_INSPECTOR_SPEC = "inspector_spec"
RECORD_INSPECTOR_ASSET = "inspector_asset"
RECORD_INSPECTOR_ASSET_MANIFEST = "inspector_asset_manifest"
RECORD_FACTORY_REPLICATOR = "factory_replicator"
RECORD_FACTORY_LABELS = "factory_labels"
# the published exposure record a non-legacy render profile reads at run time, and the manifest the base holds it to
RECORD_RENDER_EXPOSURE_MANIFEST = "render_profile_exposure_manifest"
RECORD_RENDER_EXPOSURE = "render_profile_exposure_record"
RECORD_GROUP2_SCHEMA = "group2_schema"
RECORD_BASE_TREE = "base_tree"
RECORD_PROVENANCE_PREFIX = "provenance_"
RECORD_SCENE_ENTRY_PREFIX = "scene_entry_"
RECORD_SCENE_REFERENCE_PREFIX = "scene_reference_"
RECORD_SCENE_LAYER_PREFIX = "scene_layer_"
RECORD_SCENE_RESOLVED_LAYER_PREFIX = "scene_resolved_layer_"
RECORD_SCENE_RESOLVED_MANIFEST = "scene_resolved_manifest"
SUMMARY_KEYS = (
    "inspector_profile_sha256", "inspector_spec_sha256", "inspector_asset_sha256", "factory_replicator_sha256",
    "factory_labels_sha256", "scene_entry_sha256", "scene_resolved_version_path", "scene_resolved_manifest_sha256",
)
# the inspector PROFILE fields the probe reports (base.ROLES inspector profile_fields) that identify the profile document and the files it pins
INSPECTOR_ID_FIELDS = ("profile", "source_sha256")
INSPECTOR_PATH_FIELDS = ("asset_usd", "source_spec")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SUBLAYERS_BLOCK = re.compile(r"subLayers\s*=\s*\[(.*?)\]", re.DOTALL)
_ANY_REFERENCE = re.compile(r"@([^@\s]+)@")
# a URI scheme such as omniverse: or anon: names an asset we cannot hash from disk
_URI_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:")
_CRATE_RELATIVE_TOKEN = re.compile(rb"\./[A-Za-z0-9_.\-]+")
# agent1.md section 1.1 verified: the Factory __init__ runs live and fixes the tokens, spp, denoiser and max bounces; the patterns span the multi-line .get(...) calls of replicator.py.
_FACTORY_PATTERNS = {
    "realtime_renderer": (re.compile(r'realtime_cfg\.get\(\s*"renderer"\s*,\s*"([^"]+)"\s*\)'), str),
    "pathtraced_renderer": (re.compile(r'pathtraced_cfg\.get\(\s*"renderer"\s*,\s*"([^"]+)"\s*\)'), str),
    "pt_spp_factory_default": (re.compile(r'pathtraced_cfg\.get\(\s*"samples_per_pixel"\s*,\s*(\d+)\s*\)'), int),
    "pt_denoiser": (re.compile(r'pathtraced_cfg\.get\(\s*"denoiser"\s*,\s*(True|False)\s*\)'), bool),
    "pt_max_bounces": (re.compile(r'pathtraced_cfg\.get\(\s*"max_bounces"\s*,\s*(\d+)\s*\)'), int),
}
# agent1.md section 1.1 verified: the live ViewportFactory in the base capture module forces the capture strategy and writes the multi-GPU flag; the Factory's own setters for both are never executed live
_CAPTURE_PATTERNS = base.CAPTURE_RENDER_PATTERNS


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
    """We read commit, branch, the porcelain status limited to REPO_DIR and the tree id of REPO_DIR at HEAD from git, returning commit none only for a directory outside any repository and refusing every other git failure."""
    directory = Path(repo_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"git_identity: {directory} is not a directory")
    result = {"repo_dir": directory.as_posix(), "commit": "none", "branch": "none", "dirty": False, "status_porcelain": "", "status_prefix": "", "subtree": "none", "subtree_note": "", "is_repository": False, "toplevel": "none", "git_error": ""}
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
    prefix = probes["prefix"]["stdout"].strip()
    # HEAD:<prefix> names the committed tree of this directory, so two directories of one commit stay distinguishable
    tree = _git(directory, "rev-parse", f"HEAD:{prefix}")
    subtree, subtree_note = tree["stdout"].strip(), ""
    if tree["returncode"] != 0:
        reason = tree["stderr"].strip() or tree["error"]
        if not any(phrase in reason for phrase in NOT_IN_HEAD):
            raise RuntimeError(f"git_identity: git rev-parse HEAD:{prefix} in {directory} exited {tree['returncode']} with {reason!r}; expected a tree id or one of {NOT_IN_HEAD}")
        subtree, subtree_note = "none", reason
    elif not _HEX40.match(subtree):
        raise ValueError(f"git_identity: rev-parse HEAD:{prefix} in {directory} returned {subtree!r}, expected 40 hex characters")
    result.update({
        "commit": commit,
        "branch": probes["branch"]["stdout"].strip(),
        "dirty": bool(probes["status"]["stdout"].strip()),
        "status_porcelain": probes["status"]["stdout"],
        "status_prefix": prefix,
        "subtree": subtree,
        "subtree_note": subtree_note,
        "is_repository": True,
        "toplevel": probes["toplevel"]["stdout"].strip(),
    })
    print(f"git_identity repo_dir={directory} commit={commit[:12]} branch={result['branch']} dirty={result['dirty']} status_prefix={prefix or '.'!r} subtree={subtree[:12]} modified_paths={len(probes['status']['stdout'].splitlines())}", flush=True)
    return result


def scene_references(entry_path, locked_paths: dict | None = None) -> list[dict]:
    """We list every asset reference of a text USD layer in file order without repeats, each with its form, line and the path it resolves to: absolute as written, relative against the layer's folder, locked tokens through the base's runtime inventory, and a bare MDL module name absent beside the layer as left to the renderer's search paths."""
    target = Path(entry_path)
    if not target.is_file():
        raise FileNotFoundError(f"scene_references: no file at {target}")
    text = target.read_bytes().decode("utf-8", errors="replace")
    refs: list[dict] = []
    seen: set[str] = set()
    for match in _ANY_REFERENCE.finditer(text):
        raw = match.group(1)
        if raw in seen:
            continue
        seen.add(raw)
        line = text.count("\n", 0, match.start()) + 1
        if raw.startswith(LOCKED_SCHEME):
            name = raw[len(LOCKED_SCHEME):]
            if locked_paths is None:
                raise ValueError(f"scene_references: {target}:{line} holds @{raw}@ but the base reports no runtime inventory (profile runtime_assets absent); expected absolute or relative references on a base without locked assets")
            if name not in locked_paths:
                raise ValueError(f"scene_references: {target}:{line} holds unknown locked token @{raw}@ ({name!r}); the base's runtime inventory binds {sorted(locked_paths)}")
            form, resolved = FORM_LOCKED, Path(str(locked_paths[name]))
        elif os.path.isabs(raw):
            form, resolved = FORM_ABSOLUTE, Path(raw)
        elif _URI_SCHEME.match(raw):
            raise ValueError(f"scene_references: {target}:{line} holds reference @{raw}@ of a form we cannot hash from disk; expected an absolute path, a relative path or @{LOCKED_SCHEME}NAME@")
        else:
            anchored = Path(os.path.normpath(target.parent / raw))
            # only a bare MDL module name may fall through to the search paths; any other missing relative file stays relative and is reported missing
            if not raw.startswith(ANCHORED_PREFIXES) and Path(raw).suffix in SEARCH_PATH_SUFFIXES and not anchored.is_file():
                form, resolved = FORM_SEARCH_PATH, Path(raw)
            else:
                form, resolved = FORM_RELATIVE, anchored
        refs.append({"reference": raw, "form": form, "line": line, "path": resolved.as_posix()})
    counts = {form: sum(1 for ref in refs if ref["form"] == form) for form in (FORM_ABSOLUTE, FORM_RELATIVE, FORM_LOCKED, FORM_SEARCH_PATH)}
    print(f"scene_references path={target} references={len(refs)} forms={counts}", flush=True)
    return refs


def resolve_scene_pointer(pointer) -> dict:
    """We hash a legacy USD pointer, read its sublayers with a text scan or the known crate alias layout, and locate the published version directory and manifest it resolves to."""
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
    record["resolved_layers"] = _resolved_layers(given, sublayers, "resolve_scene_pointer")
    anchor =Path(record["resolved_layers"][0]["realpath"]) if record["resolved_layers"] else Path(record["pointer_realpath"])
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


def published_provenance(target, maps: list[dict]) -> dict:
    """We follow TARGET through the lock documents to its published version with base.published_version, record an external source a lock document lists in place of an unresolved target, and check every lock link against the bytes on disk."""
    found = base.published_version(target, maps)
    if found["resolution_method"] == METHOD_UNRESOLVED:
        final = found["chain"][-1]["source"] if found["chain"] else found["start_path"]
        final = Path(os.path.abspath(str(final))).as_posix()
        # an external entry is absolute as N asset_lock.json writes it; a relative one would sit under its document's root
        listing = [document["document"] for document in maps if final in {Path(os.path.normpath(os.path.join(document["root"], path))).as_posix() for path in document["external_files"]}]
        if listing:
            found = {**found, "resolved_path": final, "resolution_method": METHOD_EXTERNAL_SOURCE, "resolution_note": f"{len(found['chain'])} lock hop(s) to {final}, which {listing} list(s) as an external source pinned by its own sha256; a raw source has no publication manifest"}
            print(f"published_provenance target={target} method={METHOD_EXTERNAL_SOURCE} hops={len(found['chain'])} source={final} listed_by={listing}", flush=True)
    links = lock_links(found["chain"])
    found = {**found, "links": links}
    statuses = {status: sum(1 for link in links if link["status"] == status) for status in (LINK_MATCH, LINK_MISMATCH, LINK_MISSING, LINK_UNPINNED)}
    print(f"published_provenance target={target} method={found['resolution_method']} hops={len(found['chain'])} links={statuses}", flush=True)
    return found


def lock_links(chain: list[dict]) -> list[dict]:
    """We hash the file every lock hop names as its source, which is the next hop's file or the published or raw file the chain ends at, and compare it with that hop's source_sha256 and with the next hop's own entry."""
    links = []
    for index, hop in enumerate(chain):
        source = Path(str(hop["source"]))
        detected = sha256_file(source) if source.is_file() else ""
        following = chain[index + 1] if index + 1 < len(chain) else None
        expected = hop.get("source_sha256") or ""
        listed = following["sha256"] if following else ""
        if not detected:
            status = LINK_MISSING
        elif (expected and detected != expected) or (listed and detected != listed):
            status = LINK_MISMATCH
        elif not expected:
            status = LINK_UNPINNED
        else:
            status = LINK_MATCH
        links.append({
            "hop": index, "document": hop["document"], "entry": hop["path"], "source": source.as_posix(), "expected_sha256": expected, "detected_sha256": detected,
            "next_document": following["document"] if following else "", "next_entry": following["path"] if following else "", "listed_sha256": listed, "status": status,
        })
        if status != LINK_MATCH:
            print(f"lock_links hop={index} document={hop['document']} entry={hop['path']} source={source} status={status} detected={detected[:16] or 'missing'} expected={expected[:16] or 'none'} listed={listed[:16] or 'none'}", flush=True)
    return links


def scene_pointer(target, maps: list[dict], published: dict | None = None) -> dict:
    """We describe one external scene target in the pointer record shape, resolving its published version through the base's lock documents when they know it and through the legacy pointer layout otherwise, and hash the sublayers a text target loads."""
    path = Path(target)
    found = published if published is not None else published_provenance(path, maps)
    if not found["chain"] and found["resolution_method"] == METHOD_UNRESOLVED:
        record = resolve_scene_pointer(path)
        record.update({"chain": [], "links": [], "resolved_path": "", "lock_note": found["resolution_note"]})
        return record
    record = {
        "pointer_path": path.as_posix(), "pointer_realpath": "", "pointer_sha256": "", "pointer_bytes": "",
        "sublayers": [], "resolved_layers": [], "resolution_method": found["resolution_method"], "resolution_note": found["resolution_note"],
        "version_path": found["version_path"], "manifest_path": found["manifest_path"], "manifest_sha256": found["manifest_sha256"],
        "current_version_path": found["current_version_path"], "resolved_is_current": found["resolved_is_current"],
        "chain": found["chain"], "links": found.get("links") or [], "resolved_path": found["resolved_path"], "lock_note": "",
    }
    if path.is_file():
        record["pointer_realpath"] = Path(os.path.realpath(path)).as_posix()
        record["pointer_sha256"] = sha256_file(path)
        record["pointer_bytes"] = path.stat().st_size
    if is_text_usd(path):
        # the lock-chain target is a composed layer itself, so its own subLayers block names what it loads
        sublayers, _method, _note = _read_sublayers(path)
        record["sublayers"] = sublayers
        record["resolved_layers"] = _resolved_layers(path, sublayers, "scene_pointer")
    print(f"scene_pointer target={path} method={record['resolution_method']} hops={len(record['chain'])} links={len(record['links'])} sublayers={len(record['sublayers'])} version_path={record['version_path'] or 'none'} manifest_sha256={record['manifest_sha256'][:16] or 'none'} is_current={record['resolved_is_current']}", flush=True)
    return record


def inspector_profile_document(base_root, inspector: dict) -> Path:
    """We find the one JSON document in the base tree whose profile id and spec pin equal the probed inspector PROFILE, so we hash the file the base loads without naming where it lives."""
    root = _root_path(base_root)
    wanted = {field: inspector.get(field) for field in INSPECTOR_ID_FIELDS}
    found: list[Path] = []
    scanned = 0
    # O interface/group1/group1_inspector.py:20 / N :21 read the profile JSON beside the module; we match by content so a moved file needs no edit
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in base.PROVENANCE_SKIP_DIRS)
        for name in sorted(filenames):
            if not name.endswith(".json"):
                continue
            path = Path(dirpath) / name
            scanned += 1
            try:
                with open(path, encoding="utf-8") as fh:
                    doc = json.load(fh)
            except (OSError, ValueError):
                continue
            if isinstance(doc, dict) and all(doc.get(field) == value for field, value in wanted.items()):
                found.append(path)
    print(f"inspector_profile_document base_root={root} scanned_json={scanned} matches={[p.relative_to(root).as_posix() for p in found]} wanted={wanted}", flush=True)
    if len(found) != 1:
        raise FileNotFoundError(f"inspector_profile_document: {len(found)} JSON documents under {root} carry {wanted}, expected exactly 1: {[p.as_posix() for p in found]}")
    return found[0]


def input_identity(base_root, profile: dict, settings: dict, factory_root_effective, factory_root_requested=None, *, config: dict | None = None) -> dict:
    """We hash every pinned and composed input of a run on the probed base for the scene SETTINGS select, held to the base-resolved CONFIG when given, with the Factory files at the effective root, and return the identity document."""
    root, root_source = _base_root(base_root)
    if not root.is_dir():
        raise FileNotFoundError(f"input_identity: base root {root} is not a directory")
    factory = Path(str(factory_root_effective)) if factory_root_effective else None
    if factory is None or not factory.is_dir():
        raise FileNotFoundError(f"input_identity: effective factory root {factory_root_effective!r} is not a directory; expected the root the base loads its Factory from (plan-time dry validation, manifest config.capture.factory_root)")
    requested = "" if factory_root_requested in (None, "") else Path(str(factory_root_requested)).as_posix()
    for key in SCENE_CONFIG_SETTINGS:
        if key not in settings:
            raise ValueError(f"input_identity: settings lack {key!r}; detected keys {sorted(settings)}")
    # the scene we hash must be the scene the base composes after its R2P_CONFIG_SET edits
    applied = config_check(settings, SCENE_CONFIG_SETTINGS, config, "input_identity")
    _check_profile_base(root, profile)
    main_entry = _main_entry(root, profile, settings)
    pins = _profile_pins(profile)
    inspector = _profile_inspector(profile)
    capture_module = _profile_file(profile, "capture")
    capture_label = _relative_label(capture_module, root)
    print(f"input_identity start base_root={root} source={root_source} factory_root_effective={factory} requested={requested or 'none'} scene={settings['scene_source']}/{settings['group1_scene_mode']}", flush=True)
    maps = base.provenance_maps(root)
    tree = base.tree_digest(root)
    profile_path = inspector_profile_document(root, inspector)
    records: list[dict] = []
    _add_record(records, RECORD_INSPECTOR_PROFILE, profile_path, "", f"inspector_profile_document:{_relative_label(profile_path, root)}")
    _add_record(records, RECORD_INSPECTOR_SPEC, Path(inspector["source_spec"]), inspector["source_sha256"], "inspector PROFILE source_sha256")
    asset_record = _add_record(records, RECORD_INSPECTOR_ASSET, Path(inspector["asset_usd"]), "", "inspector PROFILE asset_usd")
    asset_provenance = published_provenance(inspector["asset_usd"], maps)
    _pin_to_lock(asset_record, asset_provenance)
    if asset_provenance["manifest_path"]:
        _add_record(records, RECORD_INSPECTOR_ASSET_MANIFEST, Path(asset_provenance["manifest_path"]), "", f"publication_manifest:{Path(asset_provenance['version_path']).name} via {len(asset_provenance['chain'])} lock hop(s)")
    else:
        print(f"input_identity inspector asset reaches no publication manifest asset_usd={inspector['asset_usd']} note={asset_provenance['resolution_note']}", flush=True)
    _add_record(records, RECORD_FACTORY_REPLICATOR, factory / FACTORY_REPLICATOR, pins[FACTORY_PIN], f"{capture_label} {FACTORY_PIN}")
    _add_record(records, RECORD_FACTORY_LABELS, factory / FACTORY_LABELS, pins[LABELS_PIN], f"{capture_label} {LABELS_PIN}")
    _add_record(records, RECORD_GROUP2_SCHEMA, Path(pins[SCHEMA_PATH_PIN]), pins[SCHEMA_PIN], f"{capture_label} {SCHEMA_PIN}")
    # a render profile that reads a published exposure record at run time makes that record an input of every frame, held to the manifest digest the base pins
    exposure = render_profile_exposure(capture_module, planned_render_profile(settings, config))
    if exposure is not None:
        module_label = _relative_label(exposure["module"], root)
        _add_record(records, RECORD_RENDER_EXPOSURE_MANIFEST, exposure["manifest"], exposure["manifest_sha256"], f"{module_label}:{exposure['lines']['manifest_sha256']} EXPOSURE_MANIFEST_SHA256")
        listed = _manifest_listed_sha256(exposure["manifest"], exposure["record_name"])
        _add_record(records, RECORD_RENDER_EXPOSURE, exposure["record"], listed, f"{exposure['manifest'].name} row {exposure['record_name']}" if listed else f"{exposure['manifest'].name} lists no single row {exposure['record_name']}")
    records.append({"name": _unique_name(records, RECORD_BASE_TREE), "path": root.as_posix(), "sha256": tree["sha256"], "bytes": tree["bytes"], "expected_sha256": "", "matches_expected": "", "source": f"tree_digest:{tree['files']} files"})
    for document in maps:
        _add_record(records, f"{RECORD_PROVENANCE_PREFIX}{Path(document['document']).stem}", Path(document["path"]), "", f"lock_document:{document['schema'] or 'no schema'}")
    scene = _scene_identity(root, main_entry, profile, settings, records, maps, {Path(inspector["asset_usd"]).as_posix(): asset_provenance})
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
        "contract_version": base.BASE_CONTRACT_VERSION,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_root": root.as_posix(),
        "base_root_source": root_source,
        "profile_digest": base.profile_digest(profile),
        "factory_root": factory.as_posix(),
        "factory_root_effective": factory.as_posix(),
        "factory_root_requested": requested,
        "settings": {"scene_source": settings["scene_source"], "group1_scene_mode": settings["group1_scene_mode"]},
        "config_check": applied,
        "base_git": git_identity(root),
        "base_tree": {key: tree[key] for key in ("root", "sha256", "files", "bytes", "entries")},
        "pins": {name: {"value": pins[name], "module": capture_module.as_posix(), "source": f"{capture_label} {name}"} for name in base.ROLES["capture"]["attrs"]},
        "inspector_profile": {"path": profile_path.as_posix(), **{field: inspector[field] for field in (*INSPECTOR_ID_FIELDS, *INSPECTOR_PATH_FIELDS)}},
        "inspector_asset_provenance": asset_provenance,
        "runtime_assets": profile.get("runtime_assets") or None,
        "asset_baseline": profile.get("asset_baseline") or None,
        "provenance": [{**{key: document[key] for key in ("document", "path", "sha256", "schema", "root", "external_files")}, "files": len(document["files"])} for document in maps],
        "scene": scene,
        "records": records,
        **summary,
        "summary": dict(summary),
    }
    pinned = sum(1 for record in records if record["expected_sha256"])
    matched = sum(1 for record in records if record["matches_expected"] is True)
    lock_pinned = sum(1 for record in records if LOCK_PIN_SOURCE in record["source"])
    in_place = {tag: sum(1 for record in records if tag in record["source"]) for tag in (PUBLICATION_PIN_SOURCE, EXTERNAL_PIN_SOURCE, BASE_PIN_SOURCE)}
    print(f"input_identity done records={len(records)} pinned={pinned} lock_pinned={lock_pinned} in_place_pins={in_place} matched={matched} provenance_documents={len(maps)} composed_files={len(scene['composed_files'])} base_tree={tree['sha256'][:16]} scene_version={summary['scene_resolved_version_path'] or 'none'}", flush=True)
    return identity


def config_check(settings: dict, names, config: dict | None, caller: str) -> dict:
    """We hold every scene or capture value named in NAMES that we read from SETTINGS to the value the base applies after the R2P_CONFIG_SET edits, read from the base-resolved CONFIG when given and from an edit naming exactly that field otherwise, refusing a difference or an edit we cannot judge."""
    if config is not None and not isinstance(config, dict):
        raise ValueError(f"{caller}: config must be the base-resolved run config dict (plan base.dry_validation.config or an arm manifest config), detected {type(config).__name__}")
    # the same edits arms.launcher_argv passes as --set after the harness pins
    edits = []
    for edit in arms.config_set_edits(settings):
        field, _sep, text = edit.partition("=")
        edits.append((field, json.loads(text)))
    fields = {}
    for name in names:
        path = CONFIG_PATHS[name]
        dotted = ".".join(path)
        expected = _setting_value(settings, name, caller)
        touching = [field for field, _value in edits if _paths_overlap(tuple(field.split(".")), path)]
        if config is not None:
            detected, source = _config_value(config, path, caller), SOURCE_RESOLVED_CONFIG
        elif touching == [dotted]:
            detected, source = next(value for field, value in edits if field == dotted), SOURCE_CONFIG_SET
        elif touching:
            raise ValueError(f"{caller}: R2P_CONFIG_SET edits {touching} touch config.{dotted}, which we read as settings {name}={expected!r}, and without the base-resolved config we cannot tell the value the base applies; pass config=plan base.dry_validation.config so we can hash the run that happens")
        else:
            detected, source = expected, SOURCE_SETTINGS
        if detected != expected:
            raise ValueError(f"{caller}: the base applies config.{dotted}={detected!r} (from {source}, edits {touching or 'none'}), detected against the settings {name}={expected!r}; an R2P_CONFIG_SET edit applied after the flags overrides the value we hash, so the identity would describe a run that never happened")
        fields[name] = {"setting": expected, "config_path": dotted, "detected": detected, "source": source, "edits": touching}
    out = {"config_given": config is not None, "edits": [f"{field}={json.dumps(value, separators=(',', ':'))}" for field, value in edits], "fields": fields}
    applied = {name: f"{entry['detected']!r} from {entry['source']}" for name, entry in fields.items()}
    print(f"config_check caller={caller} config_given={out['config_given']} edits={out['edits']} applied={applied}", flush=True)
    return out


def pin_check(identity: dict) -> list[str]:
    """We return one human-readable line per pinned input, profile pin or lock entry alike, whose on-disk hash differs from its pin, per required file that is missing, per scene pointer that reached no published version or loads a missing sublayer, and per lock link whose source bytes differ from the digest a lock document lists."""
    records = _records(identity, "pin_check")
    mismatches = []
    for record in records:
        if record["sha256"] == "":
            expected = f" (expected {record['expected_sha256']} per {record['source']})" if record["expected_sha256"] else ""
            mismatches.append(f"{record['name']}: missing file {record['path']}{expected}")
        elif record["expected_sha256"] and (record["matches_expected"] is not True or record["sha256"] != record["expected_sha256"]):
            mismatches.append(f"{record['name']}: {record['path']} sha256 detected {record['sha256']} expected {record['expected_sha256']} per {record['source']}")
    scene = identity.get("scene", {})
    pointers = scene.get("pointers", [])
    for pointer in pointers:
        if pointer["resolution_method"] == METHOD_UNRESOLVED or not pointer.get("version_path"):
            note = f", note {pointer['resolution_note']}" if pointer.get("resolution_note") else ""
            mismatches.append(f"scene_pointer: {pointer['pointer_path']} did not resolve to a published version (method {pointer['resolution_method']}, sha256 {pointer['pointer_sha256'] or 'missing'}{note})")
        for layer in pointer["resolved_layers"]:
            if layer["sha256"] == "":
                mismatches.append(f"scene_pointer: {pointer['pointer_path']} sublayer {layer['sublayer']} resolves to missing file {layer['path']}")
    # every composed file outside the base tree carries its lock pin on its record, so a replaced copy is named above; here each later link of its chain is held to the bytes it names
    holders = [(pointer["pointer_path"], pointer.get("links") or []) for pointer in pointers]
    holders += [(ref["path"], (ref.get("provenance") or {}).get("links") or []) for ref in scene.get("references", [])]
    # the inspector visual loads with every scene source, so its chain is held even when no group1 entry composes it
    inspector = identity.get("inspector_asset_provenance") or {}
    if inspector.get("start_path"):
        holders.append((inspector["start_path"], inspector.get("links") or []))
    checked: set[str] = set()
    links = 0
    for path, chain_links in holders:
        if path in checked:
            continue
        checked.add(path)
        for link in chain_links:
            links += 1
            listed = f", and {link['next_document']} entry {link['next_entry']} lists {link['listed_sha256']}" if link.get("listed_sha256") else ""
            if link["status"] == LINK_MISSING:
                mismatches.append(f"lock_link: {path} hop {link['hop']} source {link['source']} is missing; expected sha256 {link['expected_sha256'] or 'none'} per {link['document']} entry {link['entry']}{listed}")
            elif link["status"] == LINK_MISMATCH:
                mismatches.append(f"lock_link: {path} hop {link['hop']} source {link['source']} sha256 detected {link['detected_sha256']} expected {link['expected_sha256'] or 'none'} per {link['document']} entry {link['entry']}{listed}")
    pinned = sum(1 for record in records if record["expected_sha256"])
    lock_pinned = sum(1 for record in records if LOCK_PIN_SOURCE in record["source"])
    in_place = sum(1 for record in records if any(tag in record["source"] for tag in (PUBLICATION_PIN_SOURCE, EXTERNAL_PIN_SOURCE, BASE_PIN_SOURCE)))
    print(f"pin_check records={len(records)} pinned={pinned} lock_pinned={lock_pinned} in_place_pinned={in_place} pointers={len(pointers)} lock_links={links} mismatches={len(mismatches)}", flush=True)
    for line in mismatches:
        print(f"pin_check mismatch {line}", flush=True)
    return mismatches


def renderer_settings(settings: dict, factory_root, profile: dict, *, config: dict | None = None, dimensions: dict | None = None) -> dict:
    """We record the renderer tokens, spp and resolution held to the base-resolved CONFIG when given, the Factory defaults for denoiser and max bounces at the effective Factory root, the live capture module's strategy and multi-GPU flag, each tagged with its source and line, and, from the plan's DIMENSIONS, the path-traced wait and render profile, digested only when they leave neutral."""
    replicator = Path(factory_root) / FACTORY_REPLICATOR
    if not replicator.is_file():
        raise FileNotFoundError(f"renderer_settings: factory root {factory_root} has no {FACTORY_REPLICATOR}")
    capture_module = _profile_file(profile, "capture")
    if not capture_module.is_file():
        raise FileNotFoundError(f"renderer_settings: profile files.capture names {capture_module}, which is not a file; it is the live adapter that sets the capture strategy and the multi-GPU flag")
    for key in ("pt_spp", "resolution_w", "resolution_h"):
        if key not in settings:
            raise ValueError(f"renderer_settings: settings lack {key!r}; detected keys {sorted(settings)}")
    # the spp and resolution we record must be the ones the base renders after its R2P_CONFIG_SET edits
    applied = config_check(settings, RENDER_CONFIG_SETTINGS, config, "renderer_settings")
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
    capture = capture_dimensions(dimensions, config)
    for key, entry in capture.items():
        if entry["planned"] and entry["value"] != entry["neutral"]:
            values[key] = {"value": entry["value"], "source": entry["source"], "evidence": f"plan base.dimensions {entry['path']}", "line": None}
    # a non-legacy render profile writes its own switches after the Factory's, so the Factory value it overrides is kept as superseded and the profile's value is what the frames rendered with
    superseded = {}
    chosen = capture["capture_render_profile"]
    if chosen["planned"] and chosen["value"] != base.RENDER_PROFILE_NEUTRAL:
        for name, entry in render_profile_switches(capture_module, chosen["value"]).items():
            if name in values:
                superseded[name] = values[name]
            values[name] = entry
            if entry["source"] == SOURCE_UNKNOWN:
                unknown.append(name)
    tokens_match = values["realtime_renderer"]["value"] == pairs.RENDERER_CODE_NAMES["rasterized"] and values["pathtraced_renderer"]["value"] == pairs.RENDERER_CODE_NAMES["path_traced"]
    out = {
        "replicator_path": replicator.as_posix(),
        "replicator_sha256": sha256_file(replicator),
        "capture_module_path": capture_module.as_posix(),
        "capture_module_sha256": sha256_file(capture_module),
        "settings": values,
        "unknown": unknown,
        "tokens_match_arm_labels": tokens_match,
        "config_check": applied,
        "capture_dimensions": capture,
        "superseded": superseded,
    }
    out["digest"] = renderer_settings_digest(out)
    print(f"renderer_settings replicator={replicator} capture_module={capture_module} realtime={values['realtime_renderer']['value']!r} pathtraced={values['pathtraced_renderer']['value']!r} pt_spp={values['pt_spp']['value']} resolution={values['resolution_w']['value']}x{values['resolution_h']['value']} denoiser={values['pt_denoiser']['value']!r}@{values['pt_denoiser']['line']} max_bounces={values['pt_max_bounces']['value']!r}@{values['pt_max_bounces']['line']} capture_strategy={values['capture_strategy']['value']!r}@{values['capture_strategy']['line']} multi_gpu={values['multi_gpu']['value']!r}@{values['multi_gpu']['line']} unknown={unknown} tokens_match_arm_labels={tokens_match} digest={out['digest']}", flush=True)
    if unknown:
        print(f"renderer_settings could not find {unknown}; their values are recorded as unknown, never guessed", flush=True)
    print(f"renderer_settings capture_dimensions { {key: (entry['value'], entry['source']) for key, entry in capture.items()} } digested={[key for key in capture if key in values]} superseded={ {name: (entry['value'], values[name]['value']) for name, entry in superseded.items()} }", flush=True)
    return out


def render_profile_module(capture_module) -> Path:
    """We name the render profile module the capture module imports, the base.RENDER_PROFILE_MODULE beside it."""
    return Path(capture_module).with_name(base.RENDER_PROFILE_MODULE)


def render_profile_switches(capture_module, profile_name: str) -> dict:
    """We read the fixed renderer switches render profile PROFILE_NAME declares in the base's render profile module, each tagged with its line, recording every switch of a profile this harness has no patterns for as unknown rather than guessing it."""
    module = render_profile_module(capture_module)
    if not module.is_file():
        raise FileNotFoundError(f"renderer_settings: the plan selects render profile {profile_name!r}, but {module} beside the capture module is not a file; the base declares each profile's switches there")
    patterns = base.RENDER_PROFILE_PATTERNS.get(profile_name)
    if patterns is None:
        print(f"renderer_settings render profile {profile_name!r} has no patterns in base.RENDER_PROFILE_PATTERNS (known {sorted(base.RENDER_PROFILE_PATTERNS)}); its denoiser is recorded unknown", flush=True)
        return {"pt_denoiser": {"value": None, "source": SOURCE_UNKNOWN, "evidence": f"{module}: no patterns for profile {profile_name!r}", "line": None}}
    text = module.read_text(encoding="utf-8")
    out = {}
    for name, (pattern, cast) in patterns.items():
        match = pattern.search(text)
        if match is None:
            out[name] = {"value": None, "source": SOURCE_UNKNOWN, "evidence": f"{module}: no match for {pattern.pattern}", "line": None}
            continue
        raw = match.group(1)
        line = text.count("\n", 0, match.start(1)) + 1
        out[name] = {"value": (raw == "True") if cast is bool else cast(raw), "source": SOURCE_CODE, "evidence": f"{module}:{line} profile {profile_name}", "line": line}
    print(f"renderer_settings render_profile={profile_name} module={module} switches={ {name: entry['value'] for name, entry in out.items()} }", flush=True)
    return out


def planned_render_profile(settings: dict, config: dict | None) -> str:
    """We read the render profile a run flies from the base-resolved CONFIG when given, else from an R2P_CONFIG_SET edit of exactly capture.render_profile, else the neutral legacy."""
    path = base.DIMENSION_PATHS["capture_render_profile"]
    if isinstance(config, dict):
        present, value = base.dimension_value(config, path)
        return value if present else base.RENDER_PROFILE_NEUTRAL
    chosen = base.RENDER_PROFILE_NEUTRAL
    for edit in arms.config_set_edits(settings):
        field, _sep, text = edit.partition("=")
        if field == path:
            chosen = json.loads(text)
    return chosen


def _manifest_listed_sha256(manifest: Path, name: str) -> str:
    """We return the sha256 a publication MANIFEST lists for NAME when it lists it exactly once, else the empty string."""
    if not manifest.is_file():
        return ""
    with open(manifest, newline="", encoding="utf-8") as fh:
        rows = [row for row in csv.DictReader(fh) if row.get("path") == name]
    return rows[0].get("sha256", "") if len(rows) == 1 else ""


def render_profile_exposure(capture_module, profile_name: str) -> dict | None:
    """We read where render profile PROFILE_NAME takes its exposure at run time, the published version folder, record and manifest names and the manifest digest the base pins, from the base's render profile module, or None for a profile that reads no exposure record."""
    if profile_name not in base.RENDER_PROFILE_EXPOSURE_PROFILES:
        return None
    module = render_profile_module(capture_module)
    if not module.is_file():
        raise FileNotFoundError(f"input_identity: the plan selects render profile {profile_name!r}, but {module} beside the capture module is not a file; the base names the exposure record that profile reads there")
    text = module.read_text(encoding="utf-8")
    found, lines, missing = {}, {}, []
    for name, pattern in base.RENDER_PROFILE_EXPOSURE_PATTERNS.items():
        match = pattern.search(text)
        if match is None:
            missing.append(name)
            continue
        found[name], lines[name] = match.group(1), text.count("\n", 0, match.start(1)) + 1
    if missing:
        raise ValueError(f"input_identity: {module} names no {missing} for render profile {profile_name!r} (patterns {[base.RENDER_PROFILE_EXPOSURE_PATTERNS[name].pattern for name in missing]}); the exposure record that shapes every frame could not be pinned, so the identity would omit an input")
    version = Path(found["version_dir"])
    return {"module": module, "record": version / found["file"], "manifest": version / found["manifest"], "manifest_sha256": found["manifest_sha256"], "lines": lines, "record_name": found["file"]}


def capture_dimensions(dimensions: dict | None, config: dict | None) -> dict:
    """We read the planned value of every base.RENDER_DIMENSION_KEYS dimension from a plan's DIMENSIONS record, held to the base-resolved CONFIG when given, marking a dimension the plan predates as not planned at its neutral value."""
    out = {}
    items = (dimensions or {}).get("items") or {}
    neutral = dict((key, value) for key, _path, value in base.CONFIG_DIMENSIONS)
    paths = dict((key, path) for key, path, _value in base.CONFIG_DIMENSIONS)
    for key in base.RENDER_DIMENSION_KEYS:
        entry = items.get(key)
        if entry is None:
            out[key] = {"path": paths[key], "value": neutral[key], "neutral": neutral[key], "source": SOURCE_NOT_PLANNED, "offered": None, "planned": False}
            continue
        if config is not None and entry["offered"] is True:
            present, resolved = base.dimension_value(config, entry["path"])
            if not present or resolved != entry["value"]:
                raise ValueError(f"renderer_settings: the base resolves config.{entry['path']}={resolved!r} (present {present}), detected against the planned {entry['value']!r}; the identity would describe a render that never happened")
        out[key] = {"path": entry["path"], "value": entry["value"], "neutral": entry["neutral"], "source": entry["source"], "offered": entry["offered"], "planned": True}
    return out


def renderer_settings_digest(d: dict) -> str:
    """We digest the canonical JSON of the setting values only, so a moved line number never changes the digest but any changed value does."""
    if not isinstance(d, dict) or "settings" not in d:
        raise ValueError(f"renderer_settings_digest expects the renderer_settings dict, detected {type(d).__name__}")
    values = {name: entry["value"] for name, entry in d["settings"].items()}
    return streams.digest16(streams.canonical_json(values))


def harness_identity(repo_dir=None, job_script=None) -> dict:
    """We record the git identity of this package's own directory and of the job script that launches a run, so an edit to the base never marks the harness dirty while an edit to a module, the record schema or that script does, beside the interpreter, host and the sha256 of every module of the package."""
    package_dir = Path(__file__).resolve().parent
    repo = ""
    if repo_dir is not None:
        given = Path(repo_dir).resolve()
        if given != package_dir and given not in package_dir.parents:
            raise ValueError(f"harness_identity: package {package_dir} is not inside the given repository {given}; the harness identity describes the package that runs")
        repo = given.as_posix()
    script = Path(job_script) if job_script is not None else package_dir.parent.parent / JOB_SCRIPT
    modules = {}
    for module_path in sorted(package_dir.glob("*.py")):
        modules[module_path.name] = sha256_file(module_path)
    modules[schema.SCHEMA_PATH.name] = sha256_file(schema.SCHEMA_PATH)
    out = {
        **run_scope(package_dir, script),
        "harness_repo": repo,
        "package_dir": package_dir.as_posix(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "node": platform.node(),
        "schema_version": schema.SCHEMA_VERSION,
        "derivation_version": streams.DERIVATION_VERSION,
        "module_sha256": modules,
    }
    print(f"harness_identity package_dir={package_dir} repo={repo or 'none'} commit={out['commit'][:12]} subtree={out['subtree'][:12]} dirty={out['dirty']} dirty_any={out['dirty_any']} job_script={script} job_script_sha256={out['job_script']['sha256'][:16] or 'missing'} modules={len(modules)} python={out['python']} node={out['node']}", flush=True)
    return out


def run_scope(package_dir, job_script) -> dict:
    """We read the git identity of PACKAGE_DIR beside the status of its run-shaping files and the bytes and status of JOB_SCRIPT, marking dirty only a change that shapes a run while dirty_any keeps every change under the package."""
    directory = Path(package_dir)
    script = Path(os.path.abspath(str(job_script)))
    git = git_identity(directory)
    runtime_status, script_status, script_note = "", "", ""
    if git["is_repository"]:
        runtime = _git(directory, "status", "--porcelain", "--", *RUNTIME_PATHSPECS)
        if runtime["returncode"] != 0:
            raise RuntimeError(f"run_scope: git status of the run-shaping paths {RUNTIME_PATHSPECS} in {directory} exited {runtime['returncode']}: {runtime['stderr'].strip() or runtime['error']}")
        runtime_status = runtime["stdout"]
        toplevel = Path(git["toplevel"])
        if _inside(script, toplevel):
            scripted = _git(directory, "status", "--porcelain", "--", os.path.relpath(script, directory))
            if scripted["returncode"] != 0:
                raise RuntimeError(f"run_scope: git status of the job script {script} in {directory} exited {scripted['returncode']}: {scripted['stderr'].strip() or scripted['error']}")
            script_status = scripted["stdout"]
        else:
            script_note = f"job script {script} lies outside the repository {toplevel}; only its bytes are recorded"
    present = script.is_file()
    if not present:
        script_note = script_note or f"job script {script} is absent; a run launched without it records no script bytes"
        print(f"run_scope job_script={script} missing", flush=True)
    job = {"path": script.as_posix(), "sha256": sha256_file(script) if present else "", "bytes": script.stat().st_size if present else "", "status_porcelain": script_status, "dirty": bool(script_status.strip()), "note": script_note}
    out = {
        **git,
        "dirty": bool(runtime_status.strip()) or job["dirty"],
        "dirty_any": git["dirty"] or job["dirty"],
        "runtime_pathspecs": list(RUNTIME_PATHSPECS),
        "runtime_status_porcelain": runtime_status,
        "job_script": job,
    }
    print(f"run_scope package_dir={directory} dirty={out['dirty']} dirty_any={out['dirty_any']} runtime_paths={len(runtime_status.splitlines())} package_paths={len(git['status_porcelain'].splitlines())} job_script={script} job_script_dirty={job['dirty']} note={script_note or 'none'}", flush=True)
    return out


def identity_records(identity: dict) -> list[dict]:
    """We turn the identity records into schema-valid identity_records rows."""
    records = _records(identity, "identity_records")
    rows = [{column: record[column] for column in schema.columns("identity_records")} for record in records]
    schema.validate_table("identity_records", rows)
    return rows


def write_identity(path, identity: dict) -> Path:
    """We write IDENTITY as JSON through a temporary file and os.replace under the umask, never under a forbidden tree."""
    if not isinstance(identity, dict):
        raise ValueError(f"write_identity expects a dict, detected {type(identity).__name__}")
    target = pairs.refuse_forbidden_root(Path(path), "write_identity")
    # export creates the file under the umask so teammates can read the identity in the team run folder
    export.atomic_write_text(target, json.dumps(identity, indent=2, sort_keys=False) + "\n")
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


def _base_root(base_root) -> tuple[Path, str]:
    """We accept a base.BaseRoot or a path and return the absolute path with the source that chose it."""
    if isinstance(base_root, base.BaseRoot):
        return Path(base_root.path), base_root.source
    return Path(os.path.abspath(os.path.expanduser(str(base_root)))), SOURCE_PATH


def _root_path(base_root) -> Path:
    """We return the path of a base.BaseRoot or a path."""
    return _base_root(base_root)[0]


def _check_profile_base(root: Path, profile) -> None:
    """We refuse a probe profile of another contract version or of another base root, since its pins and scene table would describe different code."""
    if not isinstance(profile, dict):
        raise ValueError(f"input_identity expects the probe profile dict of base.run_probe, detected {type(profile).__name__}")
    contract = profile.get("contract_version")
    if contract != base.BASE_CONTRACT_VERSION:
        raise ValueError(f"input_identity: profile contract_version detected {contract!r}, expected {base.BASE_CONTRACT_VERSION!r}; probe the base again with this harness")
    recorded = profile.get("base_root")
    if not recorded or Path(str(recorded)).resolve() != root.resolve():
        raise ValueError(f"input_identity: profile base_root detected {recorded!r}, expected {root}; the profile describes another base, probe {root} with base.run_probe")


def _profile_pins(profile: dict) -> dict:
    """We read the capture module pins the probe recorded as attributes, refusing a missing pin, a digest pin that is not 64 hex and a schema path that is not absolute."""
    section = profile.get("capture_pins")
    if not isinstance(section, dict):
        raise ValueError(f"input_identity: profile capture_pins detected {section!r}, expected the capture module attributes {list(base.ROLES['capture']['attrs'])}")
    pins = {}
    for name in base.ROLES["capture"]["attrs"]:
        value = section.get(name)
        valid = isinstance(value, str) and (os.path.isabs(value) if name == SCHEMA_PATH_PIN else bool(_HEX64.match(value)))
        if not valid:
            expected = "an absolute path" if name == SCHEMA_PATH_PIN else "64 hex characters"
            raise ValueError(f"input_identity: profile capture_pins {name} detected {value!r}, expected {expected}; profile files.capture {(profile.get('files') or {}).get('capture')}")
        pins[name] = value
    print(f"input_identity pins factory={pins[FACTORY_PIN][:16]} labels={pins[LABELS_PIN][:16]} schema={pins[SCHEMA_PIN][:16]} schema_path={pins[SCHEMA_PATH_PIN]}", flush=True)
    return pins


def _profile_inspector(profile: dict) -> dict:
    """We read the inspector PROFILE fields the probe recorded, refusing an empty field, a spec pin that is not 64 hex and a path that is not absolute."""
    section = profile.get("inspector")
    if not isinstance(section, dict):
        raise ValueError(f"input_identity: profile inspector detected {section!r}, expected the PROFILE fields {list(base.ROLES['inspector']['profile_fields'])}")
    missing = [field for field in (*INSPECTOR_ID_FIELDS, *INSPECTOR_PATH_FIELDS) if not isinstance(section.get(field), str) or not section.get(field)]
    if missing:
        raise ValueError(f"input_identity: profile inspector lacks string fields {missing}; detected {section}")
    if not _HEX64.match(section["source_sha256"]):
        raise ValueError(f"input_identity: profile inspector source_sha256 detected {section['source_sha256']!r}, expected 64 hex characters")
    relative = [field for field in INSPECTOR_PATH_FIELDS if not os.path.isabs(section[field])]
    if relative:
        raise ValueError(f"input_identity: profile inspector paths {[(field, section[field]) for field in relative]} are not absolute; expected the paths the base resolved")
    print(f"input_identity inspector profile={section['profile']!r} asset_usd={section['asset_usd']} source_spec={section['source_spec']} source_sha256={section['source_sha256'][:16]}", flush=True)
    return {field: section[field] for field in (*INSPECTOR_ID_FIELDS, *INSPECTOR_PATH_FIELDS)}


def _profile_file(profile, role: str) -> Path:
    """We return the module file the probe recorded for ROLE, refusing a profile that recorded none."""
    files = profile.get("files") if isinstance(profile, dict) else None
    path = (files or {}).get(role)
    if not path:
        raise ValueError(f"profile records no files.{role}; detected roles {sorted(files or {})}; expected the probe profile of base.run_probe")
    return Path(str(path))


def _relative_label(path: Path, root: Path) -> str:
    """We name PATH relative to the base root when it lies inside it, else by its absolute path."""
    for candidate_root in (root, root.resolve()):
        for candidate in (path, path.resolve()):
            try:
                return candidate.relative_to(candidate_root).as_posix()
            except ValueError:
                continue
    return path.as_posix()


def _records(identity, caller: str) -> list[dict]:
    """We fetch the records list of an identity document or refuse a document without one."""
    if not isinstance(identity, dict) or not isinstance(identity.get("records"), list):
        raise ValueError(f"{caller} expects an identity dict with a records list, detected {type(identity).__name__} with keys {sorted(identity) if isinstance(identity, dict) else 'none'}")
    return identity["records"]


def _unique_name(records: list[dict], name: str) -> str:
    """We return NAME, or NAME with the first free numeric suffix when a record already holds it."""
    unique = name
    suffix = 2
    while any(record["name"] == unique for record in records):
        unique = f"{name}_{suffix}"
        suffix += 1
    return unique


def _add_record(records: list[dict], name: str, path: Path, expected: str, source: str) -> dict:
    """We append one identity record, hashing PATH when present and recording an empty digest with a printed notice when it is missing."""
    unique = _unique_name(records, name)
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


def _main_entry(root: Path, profile: dict, settings: dict) -> Path | None:
    """We return the main scene entry the base maps the configured mode to, None for a scene source that composes no group1 entry, refusing a mode the base does not offer with the discovered modes named."""
    if settings["scene_source"] != GROUP1_SCENE_SOURCE:
        return None
    scene_files = profile.get("scene_files")
    if not isinstance(scene_files, dict) or not scene_files:
        raise ValueError(f"input_identity: profile scene_files detected {scene_files!r}, expected the base's mode to entry file table")
    mode = settings["group1_scene_mode"]
    if mode not in scene_files:
        raise ValueError(f"input_identity: group1_scene_mode={mode!r} is not a mode of the base at {root}; discovered modes {sorted(scene_files)} from profile scene_files")
    return Path(str(scene_files[mode]))


def _scene_identity(root: Path, main_entry: Path | None, profile: dict, settings: dict, records: list[dict], maps: list[dict], known_provenance: dict | None = None) -> dict:
    """We hash the main scene entry and every file the scene reaches through text USD layers, inside the base tree and beyond it, hold each file outside the base tree to its lock entry, list every reference with the record that hashed it, and resolve the published version of each external USD target of the main entry."""
    scene = {"scene_source": settings["scene_source"], "mode": settings["group1_scene_mode"], "discovered_modes": [], "main_entry": "", "main_entry_sha256": "", "entry_files": [], "composed_files": [], "references": [], "pointers": []}
    if main_entry is None:
        print(f"input_identity scene_source={settings['scene_source']!r} composes no group1 entry files; nothing hashed for the scene", flush=True)
        return scene
    scene["discovered_modes"] = sorted(profile["scene_files"])
    mode = settings["group1_scene_mode"]
    scene["main_entry"] = main_entry.as_posix()
    runtime_assets = profile.get("runtime_assets")
    locked_paths = (runtime_assets.get("locked_paths") or {}) if isinstance(runtime_assets, dict) else None
    hashed = {record["path"]: record["name"] for record in records}
    by_name = {record["name"]: record for record in records}
    provenance_cache: dict[str, dict] = dict(known_provenance or {})
    manifest_rows: dict[str, dict] = {}
    walked: set[str] = set()
    main_refs: list[dict] = []

    def record_for(path: Path, prefix: str, source: str) -> str:
        """We return the record that already hashed PATH, or hash it under a new record named from PREFIX and its stem."""
        key = path.as_posix()
        if key not in hashed:
            record = _add_record(records, f"{prefix}{path.stem}", path, "", source)
            hashed[key], by_name[record["name"]] = record["name"], record
        return hashed[key]

    def provenance_of(path: str) -> dict:
        """We follow one composed file through the lock documents once, keeping the full record for the pointers."""
        if path not in provenance_cache:
            provenance_cache[path] = published_provenance(path, maps)
        return provenance_cache[path]

    def visit(path: Path, prefix: str, source: str) -> str:
        """We hash one composed file once, hold it to its lock entry when it lies outside the base tree, and for a text USD layer list and follow every reference it holds."""
        nonlocal main_refs
        key = path.as_posix()
        name = record_for(path, prefix, source)
        if key in walked:
            return name
        walked.add(key)
        inside = _inside(path, root)
        scene["entry_files" if inside else "composed_files"].append(key)
        if not inside:
            found = provenance_of(key)
            _pin_to_lock(by_name[name], found)
            _pin_to_publication(by_name[name], found, manifest_rows, profile)
            _pin_to_external(by_name[name], found, maps)
        if path == main_entry:
            scene["main_entry_sha256"] = by_name[name]["sha256"]
        if not is_text_usd(path):
            return name
        refs = scene_references(path, locked_paths)
        if path == main_entry:
            main_refs = refs
        for ref in refs:
            listed = {"from": key, **ref}
            target = Path(ref["path"])
            if ref["form"] == FORM_SEARCH_PATH:
                listed["record"] = ""
                listed["note"] = f"no {target.name} beside {path.parent}; the renderer resolves the bare module name through its search paths, which we cannot hash from disk"
            elif ref["form"] == FORM_RELATIVE:
                within = _inside(target, root)
                listed["record"] = visit(target, RECORD_SCENE_ENTRY_PREFIX if within else RECORD_SCENE_LAYER_PREFIX, "scene_entry" if within else f"scene_layer:{path.name}")
                if not within:
                    listed["provenance"] = _provenance_summary(provenance_of(ref["path"]))
            else:
                listed["record"] = visit(target, RECORD_SCENE_REFERENCE_PREFIX, f"scene_reference:{path.name}:{ref['form']}")
                listed["provenance"] = _provenance_summary(provenance_of(ref["path"]))
            scene["references"].append(listed)
        return name

    visit(main_entry, RECORD_SCENE_ENTRY_PREFIX, "scene_entry")
    if scene["main_entry_sha256"] == "":
        raise FileNotFoundError(f"input_identity: main scene entry {main_entry} for mode {mode!r} is missing")
    targets = [ref for ref in main_refs if ref["form"] in (FORM_ABSOLUTE, FORM_LOCKED) and Path(ref["path"]).suffix in USD_SUFFIXES]
    if not targets:
        raise ValueError(f"input_identity: main scene entry {main_entry} references no external USD target; detected references {[(ref['form'], ref['reference']) for ref in main_refs]}")
    for ref in targets:
        pointer = scene_pointer(ref["path"], maps, provenance_of(ref["path"]))
        pointer.update({"reference": ref["reference"], "reference_form": ref["form"]})
        scene["pointers"].append(pointer)
        for layer in pointer["resolved_layers"]:
            if layer["sha256"]:
                record_for(Path(layer["path"]), RECORD_SCENE_RESOLVED_LAYER_PREFIX, f"scene_pointer_sublayer:{Path(ref['path']).name}")
        if pointer["manifest_path"] and pointer["manifest_path"] not in hashed:
            manifest_record = _add_record(records, RECORD_SCENE_RESOLVED_MANIFEST, Path(pointer["manifest_path"]), "", f"publication_manifest:{Path(pointer['version_path']).name}")
            hashed[pointer["manifest_path"]], by_name[manifest_record["name"]] = manifest_record["name"], manifest_record
        # a version the base pins by its own published-asset document holds its manifest to that pin, so a republished or edited version fails pin_check
        pin_name, pin = _base_published_pin(profile, pointer["version_path"])
        published = (profile.get("runtime_assets") or {}).get("published") or {}
        pointer["base_published_pin"] = pin_name
        # the digest of the base's pin document, which validate.check_inputs_pinned holds every arm's recorded pins to
        pointer["base_published_pins_sha256"] = str(published.get("pins_sha256") or "") if pin is not None else ""
        if pin is not None and pointer["manifest_path"]:
            _hold(by_name[hashed[pointer["manifest_path"]]], pin["manifest_sha256"], f"{BASE_PIN_SOURCE}:{pin_name} {published.get('schema', '')}")
    if len(targets) > 1:
        print(f"input_identity main entry {main_entry} references {len(targets)} external USD targets; the flat summary names the first, every pointer is recorded", flush=True)
    search = sorted({ref["reference"] for ref in scene["references"] if ref["form"] == FORM_SEARCH_PATH})
    crate = sum(1 for key in scene["composed_files"] if Path(key).suffix in USD_SUFFIXES and not is_text_usd(Path(key)))
    print(f"input_identity scene mode={mode} discovered_modes={scene['discovered_modes']} entries={len(scene['entry_files'])} composed_files={len(scene['composed_files'])} references={len(scene['references'])} search_path_references={search} crate_layers_hashed_not_scanned={crate} pointers={len(scene['pointers'])} main_entry_sha256={scene['main_entry_sha256'][:16]}", flush=True)
    return scene


def _provenance_summary(found: dict) -> dict:
    """We keep the provenance fields a reference listing needs: the method, the published version, the first lock entry and every checked lock link."""
    first = found["chain"][0] if found["chain"] else {}
    return {
        "method": found["resolution_method"], "hops": len(found["chain"]), "version_path": found["version_path"], "manifest_sha256": found["manifest_sha256"],
        "resolved_is_current": found["resolved_is_current"], "current_version_path": found.get("current_version_path", ""), "resolved_path": found["resolved_path"], "lock_document": first.get("document", ""), "lock_path": first.get("path", ""),
        "lock_sha256": first.get("sha256", ""), "links": found.get("links") or [], "note": found["resolution_note"],
    }


def _hold(record: dict, expected: str, tag: str) -> None:
    """We hold RECORD to EXPECTED and append TAG to its source, refusing a file another source already pins to different bytes."""
    if record["expected_sha256"] == expected:
        return
    if record["expected_sha256"]:
        raise ValueError(f"input_identity: {record['path']} is pinned to {record['expected_sha256']} by {record['source']} and to {expected} by {tag}; two pins of one file must agree")
    record["expected_sha256"] = expected
    record["matches_expected"] = bool(record["sha256"]) and record["sha256"] == expected
    record["source"] = f"{record['source']}; {tag}"


def _pin_to_lock(record: dict, provenance: dict) -> None:
    """We hold RECORD to the sha256 its first lock entry lists, refusing a file another source already pins to different bytes."""
    chain = provenance.get("chain") or []
    if not chain:
        return
    hop = chain[0]
    _hold(record, hop["sha256"], f"{LOCK_PIN_SOURCE}:{hop['document']} {hop['path']}")


def _pin_to_publication(record: dict, provenance: dict, rows_cache: dict, profile: dict) -> None:
    """We hold a file read in place, with no lock hop, from a published version the base pins in its published-asset document to its row of that version's PUBLICATION_MANIFEST.csv, refusing a composed file the manifest does not list; a version the base does not pin leaves the record as it was."""
    if provenance.get("chain") or provenance.get("resolution_method") != METHOD_LOCK_CHAIN or not provenance.get("version_path"):
        return
    # only a version the base itself pins is held to its rows, so a base without published pins keeps its identity records unchanged
    if _base_published_pin(profile, provenance["version_path"])[1] is None:
        return
    version = Path(provenance["version_path"])
    path = Path(record["path"])
    relative = next((candidate.relative_to(version_root).as_posix() for version_root in (version, version.resolve()) for candidate in (path, path.resolve()) if candidate.is_relative_to(version_root)), None)
    if relative is None:
        raise ValueError(f"input_identity: {path} resolved to the published version {version} but does not lie in it")
    manifest = (version / PUBLICATION_MANIFEST).as_posix()
    if manifest not in rows_cache:
        with open(manifest, newline="", encoding="utf-8") as fh:
            rows_cache[manifest] = {row["path"]: row["sha256"] for row in csv.DictReader(fh)}
        print(f"input_identity publication manifest {manifest} rows={len(rows_cache[manifest])}", flush=True)
    rows = rows_cache[manifest]
    if relative not in rows:
        raise ValueError(f"input_identity: {path} is read in place from {version}, whose {PUBLICATION_MANIFEST} lists no row {relative!r}; a published version composes only files it lists")
    _hold(record, rows[relative], f"{PUBLICATION_PIN_SOURCE}:{version.name} {relative}")


def _pin_to_external(record: dict, provenance: dict, maps: list[dict]) -> None:
    """We hold a raw file a published version composes in place, with no lock hop, to the sha256 the lock documents that list it as an external source give it, refusing documents that disagree."""
    if provenance.get("chain") or provenance.get("resolution_method") != METHOD_EXTERNAL_SOURCE:
        return
    final = provenance["resolved_path"]
    listed = {}
    for document in maps:
        for path, sha in (document.get("external_sha256") or {}).items():
            if Path(os.path.normpath(os.path.join(document["root"], path))).as_posix() == final:
                listed[document["document"]] = (path, sha)
    if len(set(sha for _path, sha in listed.values())) > 1:
        raise ValueError(f"input_identity: lock documents list the external source {final} with different sha256 {listed}")
    if listed:
        document, (path, sha) = next(iter(listed.items()))
        _hold(record, sha, f"{EXTERNAL_PIN_SOURCE}:{document} {path}")


def _base_published_pin(profile: dict, version_path: str) -> tuple[str, dict | None]:
    """We return the name and pin of the base's published-asset entry for VERSION_PATH, or an empty name and None when the base pins no such version."""
    published = ((profile.get("runtime_assets") or {}).get("published") or {}).get("entries") or {}
    for name, entry in sorted(published.items()):
        if version_path and entry.get("version") == version_path:
            return name, entry
    return "", None


def _setting_value(settings: dict, name: str, caller: str):
    """We read the value the harness passes by flag for one CONFIG_PATHS name from the scenario settings."""
    keys = ("resolution_w", "resolution_h") if name == "resolution" else (name,)
    missing = [key for key in keys if key not in settings]
    if missing:
        raise ValueError(f"{caller}: settings lack {missing}; detected keys {sorted(settings)}")
    if name == "resolution":
        return [int(settings["resolution_w"]), int(settings["resolution_h"])]
    if name == "pt_spp":
        return int(settings["pt_spp"])
    return settings[name]


def _config_value(config: dict, path: tuple, caller: str):
    """We read one key path of the base-resolved run config, refusing a config that lacks it."""
    current = config
    for key in path:
        if not isinstance(current, dict) or key not in current:
            raise ValueError(f"{caller}: the base-resolved config lacks {'.'.join(path)}; detected top-level keys {sorted(config)}")
        current = current[key]
    return current


def _paths_overlap(field: tuple, path: tuple) -> bool:
    """We say whether an edit of FIELD replaces PATH, a parent of it or a part of it."""
    depth = min(len(field), len(path))
    return field[:depth] == path[:depth]


def _inside(path: Path, root: Path) -> bool:
    """We say whether PATH lies under ROOT as given or as resolved."""
    for candidate_root in (root, root.resolve()):
        for candidate in (path, path.resolve()):
            if candidate == candidate_root or candidate_root in candidate.parents:
                return True
    return False


def is_text_usd(path) -> bool:
    """We say whether PATH is a USD layer in the text encoding, which we can scan for references without any USD runtime."""
    target = Path(path)
    if target.suffix not in TEXT_USD_SUFFIXES or not target.is_file():
        return False
    with open(target, "rb") as fh:
        return not fh.read(len(CRATE_MAGIC)).startswith(CRATE_MAGIC)


def _resolved_layers(layer: Path, sublayers: list[str], caller: str) -> list[dict]:
    """We resolve and hash every sublayer LAYER names, recording a missing one with an empty digest."""
    resolved_layers = []
    for sub in sublayers:
        resolved = Path(os.path.normpath(layer.parent / sub)) if not os.path.isabs(sub) else Path(sub)
        entry = {"sublayer": sub, "path": resolved.as_posix(), "realpath": Path(os.path.realpath(resolved)).as_posix(), "sha256": "", "bytes": ""}
        if resolved.is_file():
            entry["sha256"] = sha256_file(resolved)
            entry["bytes"] = resolved.stat().st_size
        else:
            print(f"{caller} layer={layer} sublayer={sub} resolves to {resolved} which is missing", flush=True)
        resolved_layers.append(entry)
    return resolved_layers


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
