"""We test input hashing, pin extraction and checking, scene pointer resolution, renderer setting extraction and git identity against the real base code, Factory roots and shared assets."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from r2p_harness import identity, pairs, schema

# README section 2 names the base root resolution order; the workstation clone the fact reports were read from is the last candidate so the suite still exercises it on this account
BASE_CANDIDATES = tuple(Path(p) for p in (
    os.environ.get("R2P_BASE_ROOT", ""), os.environ.get("INSPECTION_ROOT", ""),
    (Path.home() / "jwst_inspect" / "autonomous" / "src" / "jwst_code").as_posix(),
) if p)
BASE = next((candidate for candidate in BASE_CANDIDATES if (candidate / identity.CAPTURE_MODULE).is_file()), BASE_CANDIDATES[-1])
FACTORY = Path(os.environ.get("R2P_FACTORY_ROOT") or "/data/groups/benchmark/source/src/generation")
OLD_FACTORY = Path("/data/groups/benchmark/synthetic_data_factory")
LEGACY_POINTER = Path("/data/shared/assets/jwst_inspect_scene_v1.usd")
HARNESS_REPO = Path(identity.__file__).resolve().parents[3]
# agent1.md sections 2 and 3.1 verified: the base code pins and the older Factory's replicator hash.
PIN_FACTORY = "e58267475ecbb9a2a659e3ccb6c381ff0793fc4ef389cd0cf1b1e94cedfcc213"
PIN_LABELS = "895377f8c69cc7b26388313dba8d26a134d8a7292028824e6c27fee9e6394f83"
PIN_SCHEMA = "258ec398512967ffdf39b57ebb87d3f518480e96086699cce3c48c7ffd037d6b"
OLD_FACTORY_SHA = "202f7fdba1f357e4faeef06f57e50b765a3363a8e3c9ed70f50ad0adf71696ff"
# agent1.md sections 1.1 and 3.2 verified: the live capture module hash, and the lines that force the capture strategy and write the multi-GPU flag
CAPTURE_MODULE_SHA = "5f95349b350c175277c1cb13b77d8e25dd07dc9d7ffc7d5efbbac0ea6b314fa7"
CAPTURE_STRATEGY_LINE = 343
MULTI_GPU_LINE = 357
# agent1.md section 4 verified: the legacy pointer resolves to version v1_1 whose manifest digests to this value
V1_1_MANIFEST_SHA = "017dacd256af19beb1200bb3512f1cd4a2039cf68ce309d52799677818f706c2"
SETTINGS = {"scene_source": "group1", "group1_scene_mode": "jwst", "pt_spp": 128, "resolution_w": 2464, "resolution_h": 2056}
needs_base = pytest.mark.skipif(not (BASE / identity.CAPTURE_MODULE).is_file(), reason=f"base code absent at {BASE}")
needs_factory = pytest.mark.skipif(not (FACTORY / identity.FACTORY_REPLICATOR).is_file(), reason=f"factory absent at {FACTORY}")
needs_old_factory = pytest.mark.skipif(not (OLD_FACTORY / identity.FACTORY_REPLICATOR).is_file(), reason=f"older factory absent at {OLD_FACTORY}")
needs_pointer = pytest.mark.skipif(not LEGACY_POINTER.is_file(), reason=f"legacy pointer absent at {LEGACY_POINTER}")
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not on PATH")


@pytest.fixture
def real_inputs() -> dict:
    """We skip when any external file the real base code names is absent, so a pin-check test never fails on a missing shared asset."""
    if not (BASE / identity.CAPTURE_MODULE).is_file():
        pytest.skip(f"base code absent at {BASE}")
    pins = identity.read_pins(BASE)
    profile = identity.read_inspector_profile(BASE)
    required = [Path(pins["GROUP2_SCHEMA_REFERENCE"]["value"]), Path(profile["source_spec"]), Path(profile["asset_usd"])]
    for filenames in identity.SCENE_ENTRY_FILES.values():
        required.extend(BASE / identity.SCENE_DIR / filename for filename in filenames)
    for main in identity.SCENE_MAIN_ENTRY.values():
        entry = BASE / identity.SCENE_DIR / main
        if entry.is_file():
            required.extend(Path(ref) for ref in identity.scene_references(entry))
    missing = [path.as_posix() for path in required if not path.exists()]
    if missing:
        pytest.skip(f"real inputs absent: {missing}")
    return {"pins": pins, "profile": profile}


def _git(cwd: Path, *args: str) -> str:
    """We run one git command for test fixtures with a fixed author and the C locale."""
    completed = subprocess.run(["git", "-c", "user.name=r2p-tests", "-c", "user.email=r2p-tests@localhost", *args], cwd=cwd, capture_output=True, text=True, check=True, env={**os.environ, "LC_ALL": "C"})
    return completed.stdout


def test_sha256_file_known_content(tmp_path):
    # the digest equals hashlib over the bytes for a payload larger than one read buffer, and a missing file is refused
    payload = bytes(range(256)) * 4099
    target = tmp_path / "known.bin"
    target.write_bytes(payload)
    assert identity.sha256_file(target) == hashlib.sha256(payload).hexdigest()
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    assert identity.sha256_file(empty) == hashlib.sha256(b"").hexdigest()
    with pytest.raises(FileNotFoundError):
        identity.sha256_file(tmp_path / "absent.bin")


@needs_base
def test_read_pins_real_base_returns_listed_hashes():
    # the four constants of group2_capture.py come back with the values agent1.md lists and with line numbers
    pins = identity.read_pins(BASE)
    assert set(pins) == set(identity.PIN_NAMES)
    assert pins["FACTORY_SHA256"]["value"] == PIN_FACTORY
    assert pins["FACTORY_LABELS_SHA256"]["value"] == PIN_LABELS
    assert pins["GROUP2_SCHEMA_SHA256"]["value"] == PIN_SCHEMA
    assert pins["GROUP2_SCHEMA_REFERENCE"]["value"].endswith("synthetic_schema_v2.json")
    lines = (BASE / identity.CAPTURE_MODULE).read_text(encoding="utf-8").splitlines()
    for name, pin in pins.items():
        assert pin["path"] == (BASE / identity.CAPTURE_MODULE).as_posix()
        assert lines[pin["line"] - 1].startswith(name), (name, pin["line"])


def test_read_pins_resolves_a_runtime_asset_reference(tmp_path):
    # the current base code names the schema through its snapshot lock; the reader resolves it the same way
    module = tmp_path / identity.CAPTURE_MODULE
    module.parent.mkdir(parents=True)
    module.write_text(f'FACTORY_SHA256 = "{PIN_FACTORY}"\nFACTORY_LABELS_SHA256 = "{PIN_LABELS}"\n'
                      'GROUP2_SCHEMA_REFERENCE = runtime_asset_path("group2_schema").as_posix()\n'
                      f'GROUP2_SCHEMA_SHA256 = "{PIN_SCHEMA}"\n', encoding="utf-8")
    lock = tmp_path / identity.RUNTIME_ASSETS_LOCK
    lock.write_text(json.dumps({"root": "/data/snap", "entries": {"group2_schema": "group2/interface/s_v2.json"}}), encoding="utf-8")
    pins = identity.read_pins(tmp_path)
    assert pins["GROUP2_SCHEMA_REFERENCE"]["value"] == "/data/snap/group2/interface/s_v2.json"
    assert pins["GROUP2_SCHEMA_REFERENCE"]["source"] == "runtime_assets" and pins["GROUP2_SCHEMA_REFERENCE"]["line"] == 3
    assert pins["FACTORY_SHA256"]["source"] == "literal"
    for bad in ({"root": "/data/snap", "entries": {}}, {"root": "relative", "entries": {"group2_schema": "a.json"}},
                {"root": "/data/snap", "entries": {"group2_schema": "../escape.json"}}):
        lock.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="read_pins"):
            identity.read_pins(tmp_path)
    lock.unlink()
    with pytest.raises(FileNotFoundError, match="runtime_assets.json"):
        identity.read_pins(tmp_path)


def test_read_pins_refuses_missing_constant(tmp_path):
    # a capture module without every pin is refused with the missing name, and a missing module is refused
    module = tmp_path / identity.CAPTURE_MODULE
    module.parent.mkdir(parents=True)
    module.write_text(f'FACTORY_SHA256 = "{PIN_FACTORY}"\r\nFACTORY_LABELS_SHA256 = "{PIN_LABELS}"\r\n', encoding="utf-8")
    with pytest.raises(ValueError, match="GROUP2_SCHEMA_REFERENCE"):
        identity.read_pins(tmp_path)
    with pytest.raises(FileNotFoundError):
        identity.read_pins(tmp_path / "nowhere")


@needs_factory
def test_input_identity_real_base_passes_pin_check(real_inputs):
    # on the published Factory root every pinned input matches, the flat summary carries the pair manifest columns, the rows validate and every reference is listed with its record
    ident = identity.input_identity(BASE, FACTORY, SETTINGS)
    assert identity.pin_check(ident) == []
    summary = {key: ident[key] for key in identity.SUMMARY_KEYS}
    assert all(not isinstance(value, (dict, list)) for value in summary.values())
    assert ident["summary"] == summary and tuple(ident["summary"]) == identity.SUMMARY_KEYS
    assert summary["factory_replicator_sha256"] == PIN_FACTORY
    assert summary["factory_labels_sha256"] == PIN_LABELS
    assert summary["inspector_spec_sha256"] == real_inputs["profile"]["source_sha256"]
    assert len(summary["inspector_profile_sha256"]) == 64
    assert len(summary["inspector_asset_sha256"]) == 64
    assert summary["scene_entry_sha256"] == identity.sha256_file(BASE / identity.SCENE_DIR / identity.SCENE_MAIN_ENTRY["jwst"])
    version = Path(summary["scene_resolved_version_path"])
    assert "versions" in version.parts
    assert summary["scene_resolved_manifest_sha256"] == identity.sha256_file(version / identity.PUBLICATION_MANIFEST)
    names = [record["name"] for record in ident["records"]]
    assert len(names) == len(set(names))
    for required in (identity.RECORD_INSPECTOR_PROFILE, identity.RECORD_INSPECTOR_SPEC, identity.RECORD_INSPECTOR_ASSET, identity.RECORD_FACTORY_REPLICATOR, identity.RECORD_FACTORY_LABELS, identity.RECORD_GROUP2_SCHEMA, identity.RECORD_SCENE_RESOLVED_MANIFEST, "scene_entry_jwst_scene", "scene_entry_inspector"):
        assert required in names, required
    assert "scene_entry_group1_scene" not in names
    if (Path(real_inputs["profile"]["asset_usd"]).parent / identity.PUBLICATION_MANIFEST).is_file():
        assert identity.RECORD_INSPECTOR_ASSET_MANIFEST in names
    pinned = [record for record in ident["records"] if record["expected_sha256"]]
    assert [record["name"] for record in pinned] == [identity.RECORD_INSPECTOR_SPEC, identity.RECORD_FACTORY_REPLICATOR, identity.RECORD_FACTORY_LABELS, identity.RECORD_GROUP2_SCHEMA]
    assert all(record["matches_expected"] is True for record in pinned)
    rows = identity.identity_records(ident)
    assert [row["name"] for row in rows] == names
    assert set(rows[0]) == set(schema.columns("identity_records"))
    assert ident["base_git"]["commit"] == identity.git_identity(BASE)["commit"]
    pointer = ident["scene"]["pointers"][0]
    assert pointer["pointer_path"] == LEGACY_POINTER.as_posix()
    assert pointer["resolution_method"] in (identity.METHOD_TEXT, identity.METHOD_CRATE)
    assert pointer["resolution_note"]
    assert pointer["version_path"] == summary["scene_resolved_version_path"]
    manifest_record = next(record for record in ident["records"] if record["name"] == identity.RECORD_SCENE_RESOLVED_MANIFEST)
    assert Path(manifest_record["path"]).parent == version
    # every absolute reference of every entry file is listed, including the inspector asset that was already hashed under its own record
    references = ident["scene"]["references"]
    by_path = {record["path"]: record["name"] for record in ident["records"]}
    for entry in ident["scene"]["entry_files"]:
        if entry.endswith(".usda"):
            listed = [ref["path"] for ref in references if ref["from"] == entry]
            assert listed == identity.scene_references(entry), entry
    for ref in references:
        assert ref["record"] == by_path[ref["path"]], ref
    inspector_refs = [ref for ref in references if ref["path"] == real_inputs["profile"]["asset_usd"]]
    assert len(inspector_refs) == 1 and inspector_refs[0]["record"] == identity.RECORD_INSPECTOR_ASSET
    assert inspector_refs[0]["from"] == (BASE / identity.SCENE_DIR / "inspector.usda").as_posix()
    assert any(ref["path"] == LEGACY_POINTER.as_posix() and ref["from"] == ident["scene"]["main_entry"] for ref in references)


@needs_old_factory
def test_pin_check_reports_old_factory_root(real_inputs):
    # the older Factory hashes differently and lacks class_labels.py, and both facts are reported with detected against expected
    ident = identity.input_identity(BASE, OLD_FACTORY, SETTINGS)
    mismatches = identity.pin_check(ident)
    assert len(mismatches) == 2, mismatches
    replicator = [m for m in mismatches if m.startswith(f"{identity.RECORD_FACTORY_REPLICATOR}:")]
    assert len(replicator) == 1
    assert f"detected {OLD_FACTORY_SHA}" in replicator[0]
    assert f"expected {PIN_FACTORY}" in replicator[0]
    labels = [m for m in mismatches if m.startswith(f"{identity.RECORD_FACTORY_LABELS}:")]
    assert len(labels) == 1
    assert "missing file" in labels[0]
    record = next(r for r in ident["records"] if r["name"] == identity.RECORD_FACTORY_LABELS)
    assert record["sha256"] == "" and record["bytes"] == "" and record["matches_expected"] is False
    assert ident["factory_replicator_sha256"] == OLD_FACTORY_SHA
    assert ident["factory_labels_sha256"] == ""
    rows = identity.identity_records(ident)
    assert len(rows) == len(ident["records"])


@needs_factory
def test_input_identity_solar_mode_hashes_composed_entries_only(real_inputs):
    # solar mode hashes group1_scene.usda, the two solar files and inspector.usda, never jwst_scene.usda which group1_scene.usda does not compose, plus the star map the solar layer references
    ident = identity.input_identity(BASE, FACTORY, {**SETTINGS, "group1_scene_mode": "solar"})
    names = [record["name"] for record in ident["records"]]
    for required in ("scene_entry_group1_scene", "scene_entry_solar_system", "scene_entry_solar_system_data", "scene_entry_inspector"):
        assert required in names, required
    assert "scene_entry_jwst_scene" not in names
    assert len(ident["scene"]["entry_files"]) == len(identity.SCENE_ENTRY_FILES["solar"]) == 4
    assert ident["scene_entry_sha256"] == identity.sha256_file(BASE / identity.SCENE_DIR / identity.SCENE_MAIN_ENTRY["solar"])
    references = [ref["path"] for ref in ident["scene"]["references"]]
    assert any(path.endswith(".exr") for path in references), references
    assert identity.pin_check(ident) == []


@needs_factory
def test_input_identity_solar_mode_ignores_absent_jwst_entry(real_inputs, tmp_path):
    # a base tree copied from the real one without jwst_scene.usda still passes the solar pin check, because the solar flight never reads that file
    copied = tmp_path / "base"
    (copied / identity.CAPTURE_MODULE).parent.mkdir(parents=True)
    shutil.copy2(BASE / identity.CAPTURE_MODULE, copied / identity.CAPTURE_MODULE)
    (copied / identity.SCENE_DIR).mkdir(parents=True)
    for source in (BASE / identity.SCENE_DIR).iterdir():
        if source.is_file() and source.name != identity.SCENE_MAIN_ENTRY["jwst"]:
            shutil.copy2(source, copied / identity.SCENE_DIR / source.name)
    assert not (copied / identity.SCENE_DIR / identity.SCENE_MAIN_ENTRY["jwst"]).exists()
    ident = identity.input_identity(copied, FACTORY, {**SETTINGS, "group1_scene_mode": "solar"})
    assert identity.pin_check(ident) == []
    assert ident["scene_entry_sha256"] == identity.sha256_file(BASE / identity.SCENE_DIR / identity.SCENE_MAIN_ENTRY["solar"])
    with pytest.raises(FileNotFoundError, match="main scene entry"):
        identity.input_identity(copied, FACTORY, SETTINGS)


@needs_base
@needs_factory
def test_input_identity_refuses_bad_settings_and_roots(tmp_path):
    # unknown scene modes, missing setting keys and non-directories are refused before any hashing
    with pytest.raises(ValueError, match="group1_scene_mode='lunar'"):
        identity.input_identity(BASE, FACTORY, {**SETTINGS, "group1_scene_mode": "lunar"})
    with pytest.raises(ValueError, match="scene_source"):
        identity.input_identity(BASE, FACTORY, {"group1_scene_mode": "jwst"})
    with pytest.raises(FileNotFoundError, match="factory root"):
        identity.input_identity(BASE, tmp_path / "absent", SETTINGS)
    with pytest.raises(FileNotFoundError, match="base root"):
        identity.input_identity(tmp_path / "absent", FACTORY, SETTINGS)


@needs_factory
def test_input_identity_simple_scene_hashes_no_entries(real_inputs):
    # a scene source other than group1 composes no entry files, so the scene block stays empty and the pins still check
    ident = identity.input_identity(BASE, FACTORY, {**SETTINGS, "scene_source": "simple"})
    assert ident["scene"]["entry_files"] == [] and ident["scene"]["pointers"] == [] and ident["scene"]["references"] == []
    assert ident["scene_entry_sha256"] == "" and ident["scene_resolved_version_path"] == "" and ident["scene_resolved_manifest_sha256"] == ""
    assert identity.pin_check(ident) == []


@needs_factory
def test_input_identity_feeds_cli_consumer(real_inputs):
    # the real cli consumer reads our records list into identity_records rows and our flat summary values into the pair_manifest columns; a renamed helper fails here, never skips
    from r2p_harness import cli
    for helper in ("identity_rows_from", "identity_summary", "IDENTITY_SUMMARY_COLUMNS"):
        assert hasattr(cli, helper), f"cli consumer lacks {helper}; its identity reader moved and this contract test must follow it"
    ident = identity.input_identity(BASE, FACTORY, SETTINGS)
    doc = {"inputs": ident}
    assert cli.identity_rows_from(doc) == identity.identity_records(ident)
    assert tuple(cli.IDENTITY_SUMMARY_COLUMNS) == identity.SUMMARY_KEYS
    assert cli.identity_summary(doc) == {key: ident[key] for key in identity.SUMMARY_KEYS}
    harness = identity.harness_identity(HARNESS_REPO)
    expected_repository = (HARNESS_REPO / ".git").exists()
    assert harness["is_repository"] is expected_repository, (HARNESS_REPO, harness["git_error"])
    if expected_repository:
        assert len(harness["commit"]) == 40 and int(harness["commit"], 16) >= 0
    assert isinstance(harness["dirty"], bool)


@needs_base
@needs_factory
def test_renderer_settings_real_factory_and_live_adapter(monkeypatch):
    # denoiser False and max_bounces 4 come from replicator.py, capture_strategy viewport and multi_gpu False from the live group2_capture.py, each with a line that points at the literal; knobs are tagged knob, nothing is unknown
    rs = identity.renderer_settings(SETTINGS, FACTORY, BASE)
    values = rs["settings"]
    replicator_lines = (FACTORY / identity.FACTORY_REPLICATOR).read_text(encoding="utf-8").splitlines()
    capture_lines = (BASE / identity.CAPTURE_MODULE).read_text(encoding="utf-8").splitlines()
    assert values["pt_max_bounces"]["value"] == 4 and values["pt_max_bounces"]["source"] == identity.SOURCE_CODE
    assert values["pt_denoiser"]["value"] is False and values["pt_denoiser"]["source"] == identity.SOURCE_CODE
    for name, literal in (("pt_max_bounces", "4"), ("pt_denoiser", "False"), ("pt_spp_factory_default", "128")):
        line = values[name]["line"]
        assert isinstance(line, int) and line >= 1, (name, line)
        assert replicator_lines[line - 1].strip().rstrip(",") == literal, (name, line, replicator_lines[line - 1])
        assert values[name]["evidence"] == f"{FACTORY / identity.FACTORY_REPLICATOR}:{line}"
    for name, fragment in (("capture_strategy", 'self.capture_strategy = "viewport"'), ("multi_gpu", '"/renderer/multiGpu/enabled", False')):
        line = values[name]["line"]
        assert isinstance(line, int) and line >= 1, (name, line)
        assert fragment in capture_lines[line - 1], (name, line, capture_lines[line - 1])
        assert values[name]["evidence"] == f"{BASE / identity.CAPTURE_MODULE}:{line}"
        assert values[name]["source"] == identity.SOURCE_CODE
    assert rs["capture_module_path"] == (BASE / identity.CAPTURE_MODULE).as_posix()
    assert rs["capture_module_sha256"] == identity.sha256_file(BASE / identity.CAPTURE_MODULE)
    if rs["replicator_sha256"] == PIN_FACTORY:
        # agent1.md section 1.1 verified on the pinned replicator: denoiser default at line 90, max_bounces default at line 97
        assert values["pt_denoiser"]["line"] == 90 and values["pt_max_bounces"]["line"] == 97
    if rs["capture_module_sha256"] == CAPTURE_MODULE_SHA:
        assert values["capture_strategy"]["line"] == CAPTURE_STRATEGY_LINE and values["multi_gpu"]["line"] == MULTI_GPU_LINE
    assert values["realtime_renderer"]["value"] == pairs.RENDERER_CODE_NAMES["rasterized"]
    assert values["pathtraced_renderer"]["value"] == pairs.RENDERER_CODE_NAMES["path_traced"]
    assert values["pt_spp"] == {"value": 128, "source": identity.SOURCE_KNOB, "evidence": "R2P_PT_SPP", "line": None}
    assert values["resolution_w"]["value"] == 2464 and values["resolution_h"]["value"] == 2056
    assert values["multi_gpu"]["value"] is False
    assert values["capture_strategy"]["value"] == "viewport"
    assert rs["unknown"] == []
    assert rs["tokens_match_arm_labels"] is True
    assert rs["digest"] == identity.renderer_settings_digest(rs)
    changed = identity.renderer_settings({**SETTINGS, "pt_spp": 256}, FACTORY, BASE)
    assert changed["digest"] != rs["digest"]
    # without an explicit base root the README section 2 knob names the live adapter, and the document is identical
    monkeypatch.setenv("R2P_BASE_ROOT", BASE.as_posix())
    assert identity.default_base_root() == BASE
    again = identity.renderer_settings(SETTINGS, FACTORY)
    assert again["digest"] == rs["digest"] and again["settings"] == values and again["capture_module_path"] == rs["capture_module_path"]


def test_renderer_settings_marks_missing_constants_unknown(tmp_path):
    # Factory and capture sources without the expected literals yield unknown entries with no guessed value, the line numbers follow the text, and a missing source file is refused
    factory_root = tmp_path / "factory_root"
    replicator = factory_root / identity.FACTORY_REPLICATOR
    replicator.parent.mkdir(parents=True)
    replicator.write_text('x = 1\nself.pathtracing_max_bounces = int(\n    pathtraced_cfg.get(\n        "max_bounces",\n        6\n    )\n)\n', encoding="utf-8")
    base_root = tmp_path / "base_root"
    capture = base_root / identity.CAPTURE_MODULE
    capture.parent.mkdir(parents=True)
    capture.write_text("y = 2\n", encoding="utf-8")
    rs = identity.renderer_settings(SETTINGS, factory_root, base_root)
    assert rs["settings"]["pt_max_bounces"] == {"value": 6, "source": identity.SOURCE_CODE, "evidence": f"{replicator}:5", "line": 5}
    assert rs["settings"]["pt_denoiser"]["value"] is None and rs["settings"]["pt_denoiser"]["source"] == identity.SOURCE_UNKNOWN
    assert set(rs["unknown"]) == {"realtime_renderer", "pathtraced_renderer", "pt_spp_factory_default", "pt_denoiser", "capture_strategy", "multi_gpu"}
    for name in ("capture_strategy", "multi_gpu"):
        assert rs["settings"][name]["value"] is None and rs["settings"][name]["evidence"].startswith(f"{capture}: no match")
    assert rs["tokens_match_arm_labels"] is False
    capture.write_text('z = 3\n    self.capture_strategy = "annotator"\n    self.settings.set("/renderer/multiGpu/enabled", True)\n', encoding="utf-8")
    live = identity.renderer_settings(SETTINGS, factory_root, base_root)
    assert live["settings"]["capture_strategy"] == {"value": "annotator", "source": identity.SOURCE_CODE, "evidence": f"{capture}:2", "line": 2}
    assert live["settings"]["multi_gpu"] == {"value": True, "source": identity.SOURCE_CODE, "evidence": f"{capture}:3", "line": 3}
    assert live["digest"] != rs["digest"]
    with pytest.raises(FileNotFoundError, match="factory root"):
        identity.renderer_settings(SETTINGS, tmp_path / "absent", base_root)
    with pytest.raises(FileNotFoundError, match="base root"):
        identity.renderer_settings(SETTINGS, factory_root, tmp_path / "absent")
    with pytest.raises(ValueError, match="pt_spp"):
        identity.renderer_settings({"resolution_w": 1, "resolution_h": 1}, factory_root, base_root)


def test_renderer_settings_digest_ignores_lines():
    # two dicts with equal values and different line numbers digest the same, a changed value digests differently
    a = {"settings": {"pt_max_bounces": {"value": 4, "source": identity.SOURCE_CODE, "evidence": "a:97", "line": 97}, "pt_spp": {"value": 128, "source": identity.SOURCE_KNOB, "evidence": "R2P_PT_SPP", "line": None}}}
    b = json.loads(json.dumps(a))
    b["settings"]["pt_max_bounces"]["line"] = 1
    assert identity.renderer_settings_digest(a) == identity.renderer_settings_digest(b)
    b["settings"]["pt_max_bounces"]["value"] = 5
    assert identity.renderer_settings_digest(a) != identity.renderer_settings_digest(b)
    with pytest.raises(ValueError, match="renderer_settings dict"):
        identity.renderer_settings_digest({"values": {}})


@needs_git
def test_git_identity_non_repository(tmp_path):
    # a directory outside any repository yields commit none and no exception; a missing directory is refused
    ident = identity.git_identity(tmp_path)
    assert ident["commit"] == "none" and ident["branch"] == "none"
    assert ident["dirty"] is False and ident["is_repository"] is False
    assert ident["status_porcelain"] == "" and ident["status_prefix"] == ""
    assert identity.NOT_A_REPOSITORY in ident["git_error"]
    with pytest.raises(FileNotFoundError):
        identity.git_identity(tmp_path / "absent")


@needs_git
def test_git_identity_status_is_scoped_to_the_directory(tmp_path):
    # an uncommitted edit elsewhere in the repository leaves the queried subtree clean while the repository root reports dirty
    _git(tmp_path, "init", "-q")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "keep.txt").write_text("keep\n", encoding="utf-8")
    (tmp_path / "b" / "other.txt").write_text("other\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    (tmp_path / "b" / "other.txt").write_text("edited\n", encoding="utf-8")
    subtree = identity.git_identity(tmp_path / "a")
    root = identity.git_identity(tmp_path)
    assert subtree["is_repository"] is True and root["is_repository"] is True
    assert subtree["commit"] == root["commit"] and len(root["commit"]) == 40
    assert subtree["dirty"] is False and subtree["status_porcelain"] == "" and subtree["status_prefix"] == "a/"
    assert root["dirty"] is True and "b/other.txt" in root["status_porcelain"] and root["status_prefix"] == ""
    assert Path(subtree["toplevel"]).resolve() == tmp_path.resolve()
    (tmp_path / "a" / "keep.txt").write_text("changed\n", encoding="utf-8")
    assert identity.git_identity(tmp_path / "a")["dirty"] is True


def test_git_identity_refuses_an_unreadable_repository(tmp_path, monkeypatch):
    # a git failure other than not-a-repository is refused with its message instead of being recorded as commit none
    def dubious(directory, *args):
        return {"returncode": 128, "stdout": "", "stderr": f"fatal: detected dubious ownership in repository at '{directory}'\n", "error": ""}

    monkeypatch.setattr(identity, "_git", dubious)
    with pytest.raises(RuntimeError, match="dubious ownership"):
        identity.git_identity(tmp_path)

    def missing_git(directory, *args):
        return {"returncode": -1, "stdout": "", "stderr": "", "error": "git not runnable: [Errno 2] No such file or directory: 'git'"}

    monkeypatch.setattr(identity, "_git", missing_git)
    with pytest.raises(RuntimeError, match="git not runnable"):
        identity.git_identity(tmp_path)

    def head_fails(directory, *args):
        if args[:2] == ("rev-parse", "--is-inside-work-tree"):
            return {"returncode": 0, "stdout": "true\n", "stderr": "", "error": ""}
        return {"returncode": 128, "stdout": "", "stderr": "fatal: ambiguous argument 'HEAD': unknown revision\n", "error": ""}

    monkeypatch.setattr(identity, "_git", head_fails)
    with pytest.raises(RuntimeError, match="head probe failed"):
        identity.git_identity(tmp_path)


@needs_base
@needs_git
def test_git_identity_real_base():
    # the base code checkout reports a 40 hex commit, a branch name, a dirty flag consistent with the porcelain text, and a status limited to the package subtree
    ident = identity.git_identity(BASE)
    assert ident["is_repository"] is True
    assert len(ident["commit"]) == 40 and int(ident["commit"], 16) >= 0
    assert ident["branch"]
    assert ident["dirty"] == bool(ident["status_porcelain"].strip())
    toplevel = Path(ident["toplevel"])
    assert toplevel in (BASE.resolve(), *BASE.resolve().parents)
    assert (toplevel / ident["status_prefix"]).resolve() == BASE.resolve()
    for line in ident["status_porcelain"].splitlines():
        path = line[3:].split(" -> ")[-1].strip('"')
        assert path.startswith(ident["status_prefix"]), (line, ident["status_prefix"])


@needs_pointer
def test_resolve_scene_pointer_real_legacy_pointer():
    # the legacy pointer resolves to a published version directory with a manifest digest, and the current pointer is read beside it
    record = identity.resolve_scene_pointer(LEGACY_POINTER)
    assert record["pointer_sha256"] == identity.sha256_file(LEGACY_POINTER)
    assert record["pointer_bytes"] == LEGACY_POINTER.stat().st_size
    assert record["resolution_method"] in (identity.METHOD_TEXT, identity.METHOD_CRATE), record["resolution_method"]
    assert record["resolution_note"]
    assert len(record["sublayers"]) >= 1
    assert record["resolved_layers"][0]["sha256"]
    version = Path(record["version_path"])
    assert (version / identity.PUBLICATION_MANIFEST).is_file()
    assert record["manifest_sha256"] == identity.sha256_file(version / identity.PUBLICATION_MANIFEST)
    assert record["resolved_is_current"] in (True, False)
    if version.name == "v1_1":
        assert record["manifest_sha256"] == V1_1_MANIFEST_SHA


@needs_pointer
def test_resolve_scene_pointer_matches_pxr_oracle():
    # the module resolves the crate pointer without any USD runtime; where pxr is importable in the test interpreter it serves only as the oracle for the sublayer list
    sdf = pytest.importorskip("pxr.Sdf")
    layer = sdf.Layer.FindOrOpen(LEGACY_POINTER.as_posix())
    assert layer is not None
    oracle = [Path(str(sub)).as_posix() for sub in layer.subLayerPaths]
    record = identity.resolve_scene_pointer(LEGACY_POINTER)
    assert LEGACY_POINTER.read_bytes().startswith(identity.CRATE_MAGIC)
    assert record["resolution_method"] == identity.METHOD_CRATE
    assert "alias" in record["resolution_note"]
    assert [Path(sub).as_posix() for sub in record["sublayers"]] == oracle
    for resolved in record["resolved_layers"]:
        oracle_path = Path(os.path.normpath(LEGACY_POINTER.parent / resolved["sublayer"]))
        assert resolved["path"] == oracle_path.as_posix() and resolved["sha256"] == identity.sha256_file(oracle_path)


def test_resolve_scene_pointer_text_layer(tmp_path):
    # a text layer's subLayers block is scanned, the version directory is found through the manifest and the current link is read; opaque and plain layers stay unresolved
    deliverable = tmp_path / "assets" / "digital_twin" / "scene"
    version = deliverable / "versions" / "v9"
    version.mkdir(parents=True)
    (version / "scene_v9.usda").write_text("#usda 1.0\ndef Xform \"World\" {}\n", encoding="utf-8")
    (version / identity.PUBLICATION_MANIFEST).write_text("relative_path,sha256,bytes\n", encoding="utf-8")
    (deliverable / "current").symlink_to(version)
    (tmp_path / "assets" / "scene_v9").symlink_to(version)
    pointer = tmp_path / "assets" / "scene_v9.usda"
    pointer.write_text("#usda 1.0\n(\n    subLayers = [\n        @./scene_v9/scene_v9.usda@\n    ]\n)\n", encoding="utf-8")
    record = identity.resolve_scene_pointer(pointer)
    assert record["resolution_method"] == identity.METHOD_TEXT
    assert record["sublayers"] == ["./scene_v9/scene_v9.usda"]
    assert record["resolved_layers"][0]["realpath"] == (version / "scene_v9.usda").resolve().as_posix()
    assert Path(record["version_path"]) == version.resolve()
    assert record["manifest_sha256"] == identity.sha256_file(version / identity.PUBLICATION_MANIFEST)
    assert record["resolved_is_current"] is True
    opaque = tmp_path / "assets" / "opaque.usd"
    opaque.write_bytes(identity.CRATE_MAGIC + b"\x00compressed tokens\x00")
    unresolved = identity.resolve_scene_pointer(opaque)
    assert unresolved["resolution_method"] == identity.METHOD_UNRESOLVED and unresolved["version_path"] == ""
    assert "no ./<alias> token" in unresolved["resolution_note"]
    plain = tmp_path / "assets" / "plain.usda"
    plain.write_text("#usda 1.0\ndef Xform \"World\" {}\n", encoding="utf-8")
    assert identity.resolve_scene_pointer(plain)["resolution_method"] == identity.METHOD_UNRESOLVED
    missing = identity.resolve_scene_pointer(tmp_path / "assets" / "absent.usd")
    assert missing["pointer_sha256"] == "" and missing["resolution_method"] == identity.METHOD_UNRESOLVED


def test_pin_check_reports_unresolved_pointer_and_missing_sublayer():
    # an identity whose scene pointer did not resolve, or whose sublayer is missing, names both in the mismatch list
    ident = {
        "records": [{"name": "x", "path": "/p", "sha256": "a" * 64, "bytes": 1, "expected_sha256": "", "matches_expected": "", "source": "s"}],
        "scene": {"pointers": [{
            "pointer_path": "/p.usd", "pointer_sha256": "b" * 64, "resolution_method": identity.METHOD_UNRESOLVED,
            "resolved_layers": [{"sublayer": "./x.usda", "path": "/x.usda", "sha256": ""}],
        }]},
    }
    mismatches = identity.pin_check(ident)
    assert len(mismatches) == 2
    assert mismatches[0].startswith("scene_pointer: /p.usd did not resolve")
    assert "missing file /x.usda" in mismatches[1]
    with pytest.raises(ValueError, match="records list"):
        identity.pin_check({"items": []})


def test_identity_records_refuses_duplicate_names():
    # the identity_records table keys on name, so repeated names are refused by the schema
    ident = {"records": [
        {"name": "same", "path": "/a", "sha256": "a" * 64, "bytes": 1, "expected_sha256": "", "matches_expected": "", "source": "s"},
        {"name": "same", "path": "/b", "sha256": "b" * 64, "bytes": 2, "expected_sha256": "", "matches_expected": "", "source": "s"},
    ]}
    with pytest.raises(ValueError, match="duplicate key"):
        identity.identity_records(ident)


@needs_git
def test_harness_identity_hashes_package_modules():
    # the harness identity lists every module of this package with a digest, the schema file, the interpreter and the git fields flat, and recognises the checkout when one is present
    ident = identity.harness_identity(HARNESS_REPO)
    assert ident["module_sha256"]["identity.py"] == identity.sha256_file(identity.__file__)
    assert ident["module_sha256"]["knobs.py"] == identity.sha256_file(Path(identity.__file__).with_name("knobs.py"))
    assert schema.SCHEMA_PATH.name in ident["module_sha256"]
    assert ident["schema_version"] == schema.SCHEMA_VERSION
    expected_repository = (HARNESS_REPO / ".git").exists()
    assert ident["is_repository"] is expected_repository, (HARNESS_REPO, ident["git_error"])
    assert (len(ident["commit"]) == 40) if expected_repository else (ident["commit"] == "none")
    assert isinstance(ident["dirty"], bool) and "status_porcelain" in ident and "branch" in ident
    assert ident["python"].startswith("3.")


def test_write_and_load_identity_round_trip(tmp_path):
    # an identity writes atomically, reads back equal, and never lands under the shared tree
    ident = {"schema_version": schema.SCHEMA_VERSION, "records": [], "scene_entry_sha256": ""}
    path = tmp_path / "attempt" / "identity.json"
    written = identity.write_identity(path, ident)
    assert written == path and path.is_file()
    assert not list(path.parent.glob(".identity.json.*.tmp"))
    assert identity.load_identity(path) == ident
    assert json.loads(path.read_text(encoding="utf-8")) == ident
    with pytest.raises(ValueError, match="refuses"):
        identity.write_identity(Path("/data/shared/agent_logs/identity.json"), ident)
    with pytest.raises(ValueError, match="expects a dict"):
        identity.write_identity(tmp_path / "bad.json", ["not", "a", "dict"])
    with pytest.raises(FileNotFoundError):
        identity.load_identity(tmp_path / "absent.json")
