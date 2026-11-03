"""We test input hashing from the base's own probe profile, scene references in their three forms, lock-chain and legacy provenance, renderer settings and git identity against the real in-tree base, the GitLab base when R2P_TEST_OLD_BASE_ROOT names it, and the real v1 and v1.1 run outputs."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from r2p_harness import base, identity, pairs, schema

HARNESS_REPO = Path(identity.__file__).resolve().parents[3]
# change plan W05 acceptance values per base; the GitLab base values not listed here come from the v1 proof attempt's own identity.json
EXPECTED = {
    "in_tree": {
        "modes": ["jwst", "jwst_eval", "roman", "solar"],
        "method": identity.METHOD_LOCK_CHAIN,
        "version": "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2",
        "manifest_prefix": "9724a2b0c4fb",
        "mode_versions": {
            "jwst": "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2",
            # read in place from its version folder, pinned by interface/published_assets.json
            "jwst_eval": "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v3",
            "roman": "/data/shared/assets/digital_twin/roman_inspect_scene/versions/v3",
            "solar": "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2",
        },
        "locked_target": "jwst_inspect_scene_v2.usda",
        "provenance_documents": ["interface/group1/asset_lock.json", "interface/runtime_assets.json"],
        # N interface/runtime_assets.json lists the snapshot copy, whose source N interface/group1/asset_lock.json lists in turn
        "chain_documents": ["interface/runtime_assets.json", "interface/group1/asset_lock.json"],
    },
    "old": {
        "modes": ["jwst", "solar"],
        "method": identity.METHOD_CRATE,
        "version_name": "v1_1",
        "manifest_prefix": "017dacd2",
        "provenance_documents": [],
    },
}
RUNTIME_LOCK_DOCUMENT, BASELINE_LOCK_DOCUMENT = EXPECTED["in_tree"]["chain_documents"]
MAIN_ENTRY_NAME = "jwst_scene.usda"
LOCKED_JWST = f"{identity.LOCKED_SCHEME}jwst"
# both bases load the published Inspector v2 visual, through the lock chain on the in-tree base and directly on the GitLab base
INSPECTOR_VERSION = "/data/shared/assets/digital_twin/inspector_microsat/versions/v2"
# the v1 proof attempt's identity.json renderer_settings_digest (Slurm job 10451), which the change plan expects unchanged on the in-tree base
RENDERER_DIGEST = "4680a4908e7306d2"
# agent1.md sections 2 and 3.1 verified: the older Factory's replicator hash; it has no class_labels.py
OLD_FACTORY = Path("/data/groups/benchmark/synthetic_data_factory")
OLD_FACTORY_SHA = "202f7fdba1f357e4faeef06f57e50b765a3363a8e3c9ed70f50ad0adf71696ff"
LEGACY_POINTER = Path("/data/shared/assets/jwst_inspect_scene_v1.usd")
# agent1.md section 4 verified: the legacy pointer resolves to version v1_1 whose manifest digests to this value
V1_1_MANIFEST_SHA = "017dacd256af19beb1200bb3512f1cd4a2039cf68ce309d52799677818f706c2"
PINNED_RECORDS = [identity.RECORD_INSPECTOR_SPEC, identity.RECORD_FACTORY_REPLICATOR, identity.RECORD_FACTORY_LABELS, identity.RECORD_GROUP2_SCHEMA]
UNKNOWN_TOKEN = f"{identity.LOCKED_SCHEME}jwst_v9"
# the solar scene's star map texture: an absolute raw reference on the GitLab base, @locked:starmap@ on the in-tree base
STARMAP_SUFFIX = ".exr"
# the launcher flag whose choices the probe reads from the base parser
SCENE_SOURCE_FLAG = dict(base.LAUNCH_FLAGS)["scene_source"]
URI_REFERENCE = "omniverse://localhost/jwst.usd"
needs_pointer = pytest.mark.skipif(not LEGACY_POINTER.is_file(), reason=f"legacy pointer absent at {LEGACY_POINTER}")
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not on PATH")


def _metrics(arm_root: Path) -> Path:
    """We return the one launcher metrics directory under an arm root."""
    found = sorted((arm_root / "run").glob("*/metrics"))
    assert len(found) == 1, f"expected one metrics directory under {arm_root / 'run'}, detected {[p.as_posix() for p in found]}"
    return found[0]


def _is_current(version_path) -> bool:
    """We say whether the published version VERSION_PATH is the one its deliverable's current pointer names today, read from the asset tree rather than frozen, since Group 1 publishes new versions on its own schedule."""
    version = Path(version_path)
    return os.path.realpath(version.parent.parent / "current") == os.path.realpath(version)


def _pin_names(lines: list[str]) -> list[str]:
    """We read the record name each pin_check line opens with."""
    return [line.split(":", 1)[0] for line in lines]


def _relative(path, root: Path) -> Path:
    """We return PATH relative to ROOT, trying both as given and as resolved, since probe paths come from module files."""
    for candidate_root in (root, root.resolve()):
        for candidate in (Path(path), Path(path).resolve()):
            try:
                return candidate.relative_to(candidate_root)
            except ValueError:
                continue
    raise AssertionError(f"{path} is not under {root}")


def _git_out(cwd: Path, *args: str) -> str:
    """We run one read-only git command under the C locale and return its output without trailing newlines, failing the test on a nonzero exit."""
    completed = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False, env={**os.environ, "LC_ALL": "C"})
    assert completed.returncode == 0, f"git {args} in {cwd} exited {completed.returncode}: {completed.stderr}"
    # porcelain status keeps its leading column, so only trailing newlines go
    return completed.stdout.rstrip("\n")


def _git(cwd: Path, *args: str) -> str:
    """We run one git command for test fixtures with a fixed author and the C locale."""
    completed = subprocess.run(["git", "-c", "user.name=r2p-tests", "-c", "user.email=r2p-tests@localhost", *args], cwd=cwd, capture_output=True, text=True, check=True, env={**os.environ, "LC_ALL": "C"})
    return completed.stdout


def _porcelain_paths(text: str) -> list[str]:
    """We read the paths of git status --porcelain lines, taking the new path of a rename."""
    return [line[3:].split(" -> ")[-1].strip('"') for line in text.splitlines()]


def _clean_scopes() -> list[tuple[Path, str]]:
    """We name the git scopes that must stay unchanged: the in-tree base subtree and, when configured, the whole GitLab clone."""
    scopes = [(base.HARNESS_SRC / base.IN_TREE_BASE_NAME, ".")]
    old = os.environ.get("R2P_TEST_OLD_BASE_ROOT") or ""
    if old:
        top = subprocess.run(["git", "-C", old, "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False)
        if top.returncode == 0:
            scopes.append((Path(top.stdout.strip()), ":/"))
    return scopes


def _porcelain() -> dict:
    """We read git status --porcelain for every scope of _clean_scopes."""
    out = {}
    for root, pathspec in _clean_scopes():
        result = subprocess.run(["git", "-C", root.as_posix(), "status", "--porcelain", "--", pathspec], capture_output=True, text=True, check=False)
        out[root.as_posix()] = result.stdout if result.returncode == 0 else f"git status failed: {result.stderr}"
    return out


@pytest.fixture(scope="module", autouse=True)
def bases_stay_clean():
    """We require every base clone under test to show the same git status after this module as before it."""
    before = _porcelain()
    print(f"bases_stay_clean before={before}", flush=True)
    yield
    after = _porcelain()
    print(f"bases_stay_clean after={after}", flush=True)
    assert after == before, f"git status changed during the identity tests: before {before}, after {after}"


@pytest.fixture(scope="module")
def case(request) -> dict:
    """We bundle one base under test with its real probe profile, the real arm that ran on it, the Factory roots that arm requested and loaded, and the acceptance values that apply."""
    label = request.param
    expected = copy.deepcopy(EXPECTED[label])
    if label == "old":
        root = request.getfixturevalue("old_base_root")
        arm_root = request.getfixturevalue("v1_arm_roots")["rasterized"]
        v1_path = arm_root.parents[2] / "identity.json"
        if not v1_path.is_file():
            pytest.skip(f"real artifact absent: {v1_path}")
        pointer = json.loads(v1_path.read_text(encoding="utf-8"))["inputs"]["scene"]["pointers"][0]
        expected.update(version=pointer["version_path"], manifest=pointer["manifest_sha256"], v1_is_current=pointer["resolved_is_current"])
        expected["mode_versions"] = {mode: pointer["version_path"] for mode in expected["modes"]}
    else:
        root = request.getfixturevalue("base_root")
        if root.source != base.SOURCE_IN_TREE:
            pytest.skip(f"base under test comes from R2P_BASE_ROOT={root.path}, not the in-tree base, so the in-tree acceptance values do not apply")
        arm_root = request.getfixturevalue("probe_arm_roots")["livestream"]
    profile = base.run_probe(root, "profile")
    manifest = json.loads((_metrics(arm_root) / base.MANIFEST_FILE).read_text(encoding="utf-8"))
    full_argv = json.loads((arm_root / "launcher.argv.json").read_text(encoding="utf-8"))["argv"]
    argv = base.launcher_args(full_argv)
    requested = argv[argv.index(base.FACTORY_ROOT_FLAG) + 1] if base.FACTORY_ROOT_FLAG in argv else ""
    effective = base.manifest_field(manifest, "factory_root_effective")
    settings = json.loads((arm_root.parents[2] / "plan.json").read_text(encoding="utf-8"))["settings"]
    # the GitLab base reads Group 2's live source, republished on 2026-10-25, so its pin check names each drifted Factory file; the in-tree base reads its pinned snapshot
    drift = request.getfixturevalue("factory_pin_drift")(profile, effective)
    print(f"case label={label} base_root={root.path} arm_root={arm_root} requested={requested!r} effective={effective!r} profile_digest={base.profile_digest(profile)[:16]} factory_drift={drift}", flush=True)
    return {"label": label, "root": root, "profile": profile, "manifest": manifest, "argv": full_argv, "requested": requested, "effective": effective, "settings": settings, "expected": expected, "drift": drift}


def pytest_generate_tests(metafunc):
    """We run every test that takes the case fixture once on the in-tree base and once on the GitLab base."""
    if "case" in metafunc.fixturenames:
        metafunc.parametrize("case", ["in_tree", "old"], indirect=True, scope="module")


def _identity(case: dict, **settings) -> dict:
    """We compute the identity of the case's base for its real settings with any scene setting replaced."""
    return identity.input_identity(case["root"], case["profile"], {**case["settings"], **settings}, case["effective"], case["requested"])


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


def test_input_identity_meets_the_acceptance_values(case):
    # no pin mismatch but the Group 2 Factory files that drifted from the base's pin, with the Factory hashed where the real arm loaded it, the main entry the base composed, the published scene version, the base tree and lock documents as records, and the base subtree id
    expected, profile, root = case["expected"], case["profile"], case["root"].path
    ident = _identity(case)
    assert _pin_names(identity.pin_check(ident)) == case["drift"]
    scene = ident["scene"]
    main = Path(scene["main_entry"])
    assert main.name == MAIN_ENTRY_NAME and main == Path(profile["scene_files"]["jwst"])
    assert case["manifest"]["scene"]["source_usd"].endswith("/" + _relative(main, root).as_posix())
    pointer = scene["pointers"][0]
    assert pointer["resolution_method"] == expected["method"]
    assert pointer["version_path"] == expected["version"] == ident["scene_resolved_version_path"]
    assert pointer["manifest_sha256"].startswith(expected["manifest_prefix"]) and pointer["manifest_sha256"] == ident["scene_resolved_manifest_sha256"]
    assert pointer["resolved_is_current"] is _is_current(pointer["version_path"])
    if case["label"] == "old":
        assert Path(pointer["version_path"]).name == expected["version_name"] and pointer["manifest_sha256"] == expected["manifest"]
        assert pointer["resolved_is_current"] == expected["v1_is_current"]
    assert ident["scene_resolved_manifest_sha256"] == identity.sha256_file(Path(pointer["version_path"]) / identity.PUBLICATION_MANIFEST)
    assert ident["scene_entry_sha256"] == identity.sha256_file(main)
    summary = {key: ident[key] for key in identity.SUMMARY_KEYS}
    assert ident["summary"] == summary and tuple(ident["summary"]) == identity.SUMMARY_KEYS
    assert all(not isinstance(value, (dict, list)) for value in summary.values())
    names = [record["name"] for record in ident["records"]]
    assert len(names) == len(set(names))
    by_name = {record["name"]: record for record in ident["records"]}
    pinned = [record for record in ident["records"] if record["expected_sha256"]]
    assert [record["name"] for record in pinned if identity.LOCK_PIN_SOURCE not in record["source"]] == PINNED_RECORDS
    assert all(record["matches_expected"] is (record["name"] not in case["drift"]) and (record["sha256"] == record["expected_sha256"]) is (record["name"] not in case["drift"]) for record in pinned)
    lock_pinned = sorted(record["path"] for record in pinned if identity.LOCK_PIN_SOURCE in record["source"])
    if profile.get("runtime_assets"):
        # every file the scene composes outside the base tree, the snapshot scene with its layers, textures and raw geometry and the inspector visual, is held to its lock entry
        assert lock_pinned == sorted(scene["composed_files"]) and Path(profile["inspector"]["asset_usd"]).as_posix() in lock_pinned
        layers = pointer["resolved_layers"]
        assert pointer["sublayers"] and len(layers) == len(pointer["sublayers"]), pointer["sublayers"]
        assert all(layer["sha256"] and layer["path"] in scene["composed_files"] for layer in layers)
        assert all(link["status"] == identity.LINK_MATCH for link in pointer["links"]) and len(pointer["links"]) == len(pointer["chain"])
    else:
        assert lock_pinned == [] and pointer["links"] == []
    pins = profile["capture_pins"]
    assert Path(by_name[identity.RECORD_FACTORY_REPLICATOR]["path"]) == Path(case["effective"]) / identity.FACTORY_REPLICATOR
    assert by_name[identity.RECORD_FACTORY_REPLICATOR]["expected_sha256"] == pins[identity.FACTORY_PIN]
    assert Path(by_name[identity.RECORD_FACTORY_LABELS]["path"]) == Path(case["effective"]) / identity.FACTORY_LABELS
    assert by_name[identity.RECORD_GROUP2_SCHEMA]["path"] == pins[identity.SCHEMA_PATH_PIN] and by_name[identity.RECORD_GROUP2_SCHEMA]["expected_sha256"] == pins[identity.SCHEMA_PIN]
    assert ident["factory_root_effective"] == ident["factory_root"] == case["effective"] and ident["factory_root_requested"] == case["requested"]
    if profile.get("runtime_assets"):
        # the in-tree base loads the Factory from its own pinned snapshot even when the argv names the alias
        assert case["effective"] == profile["runtime_assets"]["locked_paths"]["group2_factory"] != case["requested"]
    tree = base.tree_digest(case["root"])
    assert by_name[identity.RECORD_BASE_TREE]["sha256"] == ident["base_tree"]["sha256"] == tree["sha256"]
    assert ident["base_tree"]["files"] == tree["files"] and by_name[identity.RECORD_BASE_TREE]["bytes"] == tree["bytes"]
    assert sorted(document["document"] for document in ident["provenance"]) == expected["provenance_documents"]
    for document in ident["provenance"]:
        record = by_name[f"{identity.RECORD_PROVENANCE_PREFIX}{Path(document['document']).stem}"]
        assert record["sha256"] == document["sha256"] == identity.sha256_file(document["path"])
    inspector = profile["inspector"]
    profile_doc = Path(by_name[identity.RECORD_INSPECTOR_PROFILE]["path"])
    loaded = json.loads(profile_doc.read_text(encoding="utf-8"))
    assert loaded["profile"] == inspector["profile"] and loaded["source_sha256"] == inspector["source_sha256"]
    # O interface/group1/group1_inspector.py:20 / N :21 load the profile from group1_scene/inspector_profile.json beside the module; the content match must find that file
    assert profile_doc == Path(profile["files"]["inspector"]).with_name("group1_scene") / "inspector_profile.json"
    assert by_name[identity.RECORD_INSPECTOR_ASSET]["path"] == inspector["asset_usd"] and by_name[identity.RECORD_INSPECTOR_SPEC]["path"] == inspector["source_spec"]
    assert Path(by_name[identity.RECORD_INSPECTOR_ASSET_MANIFEST]["path"]).parent.as_posix() == INSPECTOR_VERSION
    rows = identity.identity_records(ident)
    assert [row["name"] for row in rows] == names and set(rows[0]) == set(schema.columns("identity_records"))
    git = ident["base_git"]
    prefix = _relative(root, Path(git["toplevel"])).as_posix()
    assert git["subtree"] == _git_out(Path(git["toplevel"]), "rev-parse", f"HEAD:{prefix}") and len(git["subtree"]) == 40
    assert ident["profile_digest"] == base.profile_digest(profile) and ident["contract_version"] == base.BASE_CONTRACT_VERSION
    # without R2P_CONFIG_SET edits the scene we hash is the one the settings pass by flag
    assert ident["config_check"]["config_given"] is False and ident["config_check"]["edits"] == []
    assert {name: entry["source"] for name, entry in ident["config_check"]["fields"].items()} == {name: identity.SOURCE_SETTINGS for name in identity.SCENE_CONFIG_SETTINGS}
    # write_identity serializes with plain json.dumps, so the document must round-trip unchanged
    assert json.loads(json.dumps(ident)) == ident


def test_scene_references_resolve_in_three_forms(case):
    # every text layer the scene reaches lists its references in file order, relative ones are followed inside the base tree and beyond it, locked tokens resolve through the inventory, bare MDL module names absent beside their layer are left to the renderer, and the main target's provenance is the lock chain or the legacy pointer
    expected, profile = case["expected"], case["profile"]
    ident = _identity(case)
    scene = ident["scene"]
    root = case["root"].path
    runtime_assets = profile.get("runtime_assets")
    locked = runtime_assets["locked_paths"] if runtime_assets else None
    by_path = {record["path"]: record["name"] for record in ident["records"]}
    record_by_name = {record["name"]: record for record in ident["records"]}
    walked = scene["entry_files"] + scene["composed_files"]
    assert len(walked) == len(set(walked)) and all(not Path(path).is_relative_to(root) for path in scene["composed_files"])
    for layer in walked:
        if identity.is_text_usd(layer):
            listed = [{key: ref[key] for key in ("reference", "form", "line", "path")} for ref in scene["references"] if ref["from"] == layer]
            assert listed == identity.scene_references(layer, locked), layer
    for ref in scene["references"]:
        if ref["form"] == identity.FORM_SEARCH_PATH:
            # the pxr default resolver keeps such a name unanchored when no file sits beside the layer, so the renderer finds it on its search paths
            assert ref["record"] == "" and Path(ref["reference"]).suffix in identity.SEARCH_PATH_SUFFIXES and "/" not in ref["reference"], ref
            assert not (Path(ref["from"]).parent / ref["reference"]).exists() and "provenance" not in ref, ref
            continue
        assert ref["record"] == by_path[ref["path"]] and ref["path"] in walked, ref
        if ref["form"] == identity.FORM_RELATIVE and Path(ref["path"]).is_relative_to(root):
            assert ref["path"] in scene["entry_files"] and "provenance" not in ref
            continue
        assert ref["provenance"]["method"] in (identity.METHOD_LOCK_CHAIN, identity.METHOD_EXTERNAL_SOURCE, identity.METHOD_UNRESOLVED)
        record = record_by_name[ref["record"]]
        if locked is not None:
            # every copy the scene composes outside the base tree carries the pin of its first lock entry, and every later link of its chain matches the bytes it names
            assert ref["provenance"]["lock_document"] and ref["provenance"]["lock_sha256"] == record["expected_sha256"] == record["sha256"], ref
            assert identity.LOCK_PIN_SOURCE in record["source"] and record["matches_expected"] is True, record
            assert [link["status"] for link in ref["provenance"]["links"]] == [identity.LINK_MATCH] * ref["provenance"]["hops"], ref
        else:
            assert ref["provenance"]["lock_sha256"] == "" and ref["provenance"]["hops"] == 0 and ref["provenance"]["links"] == [], ref
    inspector_refs = [ref for ref in scene["references"] if ref["path"] == profile["inspector"]["asset_usd"]]
    assert len(inspector_refs) == 1 and inspector_refs[0]["record"] == identity.RECORD_INSPECTOR_ASSET
    assert Path(inspector_refs[0]["from"]).name == "inspector.usda" and inspector_refs[0]["provenance"]["version_path"] == INSPECTOR_VERSION
    pointer = scene["pointers"][0]
    main_refs = [ref for ref in scene["references"] if ref["from"] == scene["main_entry"] and ref["form"] != identity.FORM_RELATIVE]
    assert pointer["pointer_path"] == main_refs[0]["path"] and pointer["reference"] == main_refs[0]["reference"]
    if locked is not None:
        assert pointer["reference"] == LOCKED_JWST and pointer["reference_form"] == identity.FORM_LOCKED
        assert pointer["pointer_path"] == locked["jwst"] and Path(pointer["pointer_path"]).name == expected["locked_target"]
        assert [hop["document"] for hop in pointer["chain"]] == expected["chain_documents"]
        assert pointer["chain"][0]["sha256"] == pointer["pointer_sha256"] == identity.sha256_file(locked["jwst"])
        assert Path(pointer["resolved_path"]).is_relative_to(expected["version"]) and pointer["version_path"] == expected["version"]
        assert pointer["chain"][-1]["source"] == pointer["resolved_path"]
        assert all(ref["form"] != identity.FORM_ABSOLUTE for ref in scene["references"])
        # the snapshot scene loads its layers and raw geometry by relative path, so the walk reaches them as composed files under the snapshot root
        snapshot_root = Path(runtime_assets["root"])
        composed = [Path(path) for path in scene["composed_files"]]
        assert all(path.is_relative_to(snapshot_root) for path in composed) and len(composed) > len(pointer["sublayers"])
        assert [layer["path"] for layer in pointer["resolved_layers"]] == [ref["path"] for ref in scene["references"] if ref["from"] == pointer["pointer_path"] and ref["reference"] in pointer["sublayers"]]
    else:
        assert pointer["pointer_path"] == LEGACY_POINTER.as_posix() and pointer["reference_form"] == identity.FORM_ABSOLUTE and pointer["chain"] == []
        assert pointer["resolved_layers"] and all(layer["sha256"] for layer in pointer["resolved_layers"])
        assert all(ref["form"] in (identity.FORM_ABSOLUTE, identity.FORM_RELATIVE) for ref in scene["references"])


def test_every_discovered_scene_mode_builds(case):
    # every mode the base maps builds from its own entry with no mismatch but the drifted Group 2 Factory files, reaches its published version and says whether that version is current today, never reads another mode's entry, and solar reaches the star map
    expected, profile = case["expected"], case["profile"]
    modes = sorted(profile["scene_files"])
    assert modes == expected["modes"]
    for mode in modes:
        ident = _identity(case, group1_scene_mode=mode)
        assert _pin_names(identity.pin_check(ident)) == case["drift"], mode
        scene = ident["scene"]
        assert scene["discovered_modes"] == modes and scene["entry_files"][0] == profile["scene_files"][mode]
        assert ident["scene_resolved_version_path"] == expected["mode_versions"][mode], mode
        assert ident["scene"]["pointers"][0]["resolved_is_current"] is _is_current(ident["scene_resolved_version_path"]), mode
        for other in modes:
            if other != mode:
                assert profile["scene_files"][other] not in scene["entry_files"], (mode, other)
        if mode == "solar":
            # the solar entry names the star map itself; on the in-tree base the snapshot environment layer may reach the same texture by relative path as well
            starmaps = [ref for ref in scene["references"] if Path(ref["path"]).suffix == STARMAP_SUFFIX and ref["form"] in (identity.FORM_ABSOLUTE, identity.FORM_LOCKED)]
            assert len(starmaps) == 1 and identity.sha256_file(starmaps[0]["path"]), scene["references"]
            provenance = starmaps[0]["provenance"]
            if profile.get("runtime_assets"):
                # the in-tree base composes a snapshot copy whose lock entry names a raw source the frozen baseline lists by its own sha256
                maps = base.provenance_maps(case["root"])
                listed = [document["document"] for document in maps if provenance["resolved_path"] in document["external_files"]]
                assert provenance["method"] == identity.METHOD_EXTERNAL_SOURCE and provenance["hops"] == 1 and listed, provenance
                assert provenance["version_path"] == "" and listed[0] in provenance["note"], provenance
            else:
                # the GitLab base names the raw file directly and holds no lock document that lists it
                assert provenance["method"] == identity.METHOD_UNRESOLVED and provenance["hops"] == 0, provenance


def test_jwst_eval_reads_the_published_version_in_place_with_every_file_pinned(case):
    # the in-tree jwst_eval entry composes JWST v3 from its own version folder: no lock hop, the base's published pin holds the manifest, every composed file of the version is held to its manifest row, every raw input to its lock document's external entry and the Inspector to its snapshot lock entry; a base pin that names other bytes is named by pin_check; the GitLab base offers no such mode
    profile = case["profile"]
    if not (profile.get("runtime_assets") or {}).get("published"):
        assert "jwst_eval" not in profile["scene_files"]
        return
    pins = profile["runtime_assets"]["published"]["entries"]
    settings = {**case["settings"], "group1_scene_mode": "jwst_eval"}
    ident = identity.input_identity(case["root"], profile, settings, case["effective"], case["requested"])
    assert _pin_names(identity.pin_check(ident)) == case["drift"]
    pointer = ident["scene"]["pointers"][0]
    pin = pins[pointer["base_published_pin"]]
    assert pointer["base_published_pins_sha256"] == profile["runtime_assets"]["published"]["pins_sha256"]
    assert pointer["reference_form"] == identity.FORM_LOCKED and pointer["pointer_path"] == pin["path"]
    assert pointer["resolution_method"] == identity.METHOD_LOCK_CHAIN and pointer["chain"] == [] and pointer["links"] == []
    assert pointer["version_path"] == pin["version"] == ident["scene_resolved_version_path"]
    assert pointer["manifest_sha256"] == pin["manifest_sha256"] == ident["scene_resolved_manifest_sha256"]
    assert pointer["resolved_is_current"] is _is_current(pointer["version_path"])
    by_path = {record["path"]: record for record in ident["records"]}
    manifest = by_path[pointer["manifest_path"]]
    assert manifest["expected_sha256"] == pin["manifest_sha256"] and manifest["matches_expected"] is True and identity.BASE_PIN_SOURCE in manifest["source"]
    composed = ident["scene"]["composed_files"]
    in_version = [path for path in composed if Path(path).is_relative_to(pin["version"])]
    assert pin["path"] in in_version and len(in_version) > len(pointer["sublayers"])
    assert all(identity.PUBLICATION_PIN_SOURCE in by_path[path]["source"] and by_path[path]["matches_expected"] is True for path in in_version)
    raw = [path for path in composed if identity.EXTERNAL_PIN_SOURCE in by_path[path]["source"]]
    assert raw and all(by_path[path]["matches_expected"] is True and not Path(path).is_relative_to(pin["version"]) for path in raw)
    inspector = by_path[profile["inspector"]["asset_usd"]]
    assert identity.LOCK_PIN_SOURCE in inspector["source"] and inspector["matches_expected"] is True
    assert all(by_path[path]["expected_sha256"] for path in composed), [path for path in composed if not by_path[path]["expected_sha256"]]
    altered = copy.deepcopy(profile)
    altered["runtime_assets"]["published"]["entries"][pointer["base_published_pin"]]["manifest_sha256"] = "0" * 64
    other = identity.input_identity(case["root"], altered, settings, case["effective"], case["requested"])
    assert sorted(_pin_names(identity.pin_check(other))) == sorted([*case["drift"], identity.RECORD_SCENE_RESOLVED_MANIFEST])


def test_in_place_pins_hold_manifest_rows_and_external_entries(tmp_path):
    # a file read in place with no lock hop from a version the base pins is held to its version's manifest row, an unlisted file is refused, a version the base does not pin leaves the record as it was, a raw file takes its lock document's external sha256, documents that disagree are refused, and a file with lock hops gains neither pin
    version = tmp_path / "assets" / "group" / "deliverable" / "versions" / "v1"
    (version / "layers").mkdir(parents=True)
    layer = version / "layers" / "a.usda"
    layer.write_bytes(b"#usda 1.0\n")
    listed = hashlib.sha256(layer.read_bytes()).hexdigest()
    (version / identity.PUBLICATION_MANIFEST).write_text(f"path,bytes,sha256\nlayers/a.usda,{layer.stat().st_size},{listed}\n", encoding="utf-8")
    record = {"path": layer.as_posix(), "sha256": listed, "expected_sha256": "", "matches_expected": "", "source": "scene_layer:root.usda"}
    in_place = {"chain": [], "resolution_method": identity.METHOD_LOCK_CHAIN, "version_path": version.as_posix()}
    profile = {"runtime_assets": {"published": {"schema": "jwst-published-assets-v1", "entries": {"scene_v1": {"version": version.as_posix(), "manifest_sha256": "0" * 64}}}}}
    # a base without published pins, as the GitLab base, and a base pinning another version leave the record unpinned
    for unpinned in ({}, {"runtime_assets": {"locked_paths": {}}}, {"runtime_assets": {"published": {"entries": {"scene_v1": {"version": (tmp_path / "other").as_posix()}}}}}):
        untouched = dict(record)
        identity._pin_to_publication(untouched, in_place, {}, unpinned)
        assert untouched == record
    identity._pin_to_publication(record, in_place, {}, profile)
    assert record["expected_sha256"] == listed and record["matches_expected"] is True and f"{identity.PUBLICATION_PIN_SOURCE}:v1 layers/a.usda" in record["source"]
    stray = version / "layers" / "b.usda"
    stray.write_bytes(b"#usda 1.0\n")
    with pytest.raises(ValueError, match="lists no row 'layers/b.usda'"):
        identity._pin_to_publication({**record, "path": stray.as_posix(), "expected_sha256": ""}, in_place, {}, profile)
    copied = dict(record, expected_sha256="", matches_expected="")
    identity._pin_to_publication(copied, {**in_place, "chain": [{"sha256": listed}]}, {}, profile)
    assert copied["expected_sha256"] == ""
    raw = tmp_path / "raw" / "mesh.usdc"
    raw.parent.mkdir()
    raw.write_bytes(b"PXR-USDC")
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    external = {"chain": [], "resolution_method": identity.METHOD_EXTERNAL_SOURCE, "resolved_path": raw.as_posix()}
    maps = [{"document": "interface/group1/asset_lock.json", "root": (tmp_path / "baseline").as_posix(), "external_sha256": {raw.as_posix(): digest}}]
    held = {"path": raw.as_posix(), "sha256": digest, "expected_sha256": "", "matches_expected": "", "source": "scene_reference:root.usda:absolute"}
    identity._pin_to_external(held, external, maps)
    assert held["expected_sha256"] == digest and held["matches_expected"] is True and identity.EXTERNAL_PIN_SOURCE in held["source"]
    with pytest.raises(ValueError, match="different sha256"):
        identity._pin_to_external(dict(held, expected_sha256=""), external, [*maps, {**maps[0], "document": "other.json", "external_sha256": {raw.as_posix(): "0" * 64}}])
    # a raw file reached through lock hops keeps only its lock pin, even when a lock document lists it as an external source
    hopped = dict(held, expected_sha256="", matches_expected="", source="scene_reference:root.usda:absolute")
    identity._pin_to_external(hopped, {**external, "chain": [{"document": "interface/runtime_assets.json", "path": "raw/mesh.usdc", "sha256": digest}]}, maps)
    assert hopped["expected_sha256"] == "" and identity.EXTERNAL_PIN_SOURCE not in hopped["source"]


def test_input_identity_refuses_bad_settings_profiles_and_roots(case, tmp_path):
    # unknown modes name the discovered ones; missing settings, Factory roots, base roots, a profile of another base or contract, a missing pin and an empty inspector field are refused before any hashing
    root, profile, settings, effective = case["root"], case["profile"], case["settings"], case["effective"]
    with pytest.raises(ValueError, match=r"group1_scene_mode='lunar'.*discovered modes"):
        identity.input_identity(root, profile, {**settings, "group1_scene_mode": "lunar"}, effective)
    with pytest.raises(ValueError, match="scene_source"):
        identity.input_identity(root, profile, {"group1_scene_mode": "jwst"}, effective)
    with pytest.raises(FileNotFoundError, match="effective factory root"):
        identity.input_identity(root, profile, settings, tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="effective factory root"):
        identity.input_identity(root, profile, settings, "")
    with pytest.raises(FileNotFoundError, match="base root"):
        identity.input_identity(tmp_path / "absent", profile, settings, effective)
    with pytest.raises(ValueError, match="describes another base"):
        identity.input_identity(tmp_path, profile, settings, effective)
    with pytest.raises(ValueError, match="contract_version"):
        identity.input_identity(root, {**profile, "contract_version": "r2p-base-contract-v0"}, settings, effective)
    without_labels = {name: value for name, value in profile["capture_pins"].items() if name != identity.LABELS_PIN}
    with pytest.raises(ValueError, match=identity.LABELS_PIN):
        identity.input_identity(root, {**profile, "capture_pins": without_labels}, settings, effective)
    without_spec = {**profile["inspector"], "source_spec": ""}
    with pytest.raises(ValueError, match="lacks string fields"):
        identity.input_identity(root, {**profile, "inspector": without_spec}, settings, effective)


def test_unknown_reference_forms_are_refused(base_root, scratch_tmp_root):
    # in a probed scratch copy of the in-tree base, an unknown locked token and a URI reference are refused naming the token and the file, and a locked token on a base without an inventory is refused
    if base_root.source != base.SOURCE_IN_TREE:
        pytest.skip(f"base under test comes from R2P_BASE_ROOT={base_root.path}; this test edits a copy of the in-tree base")
    copied = scratch_tmp_root / "base_tokens"
    shutil.copytree(base_root.path, copied, symlinks=True, ignore=shutil.ignore_patterns(*base.TREE_SKIP_DIRS))
    profile = base.run_probe(copied, "profile")
    entry = Path(profile["scene_files"]["jwst"])
    assert _relative(entry, copied) and entry.is_file()
    original = entry.read_text(encoding="utf-8")
    assert f"@{LOCKED_JWST}@" in original
    settings = {"scene_source": identity.GROUP1_SCENE_SOURCE, "group1_scene_mode": "jwst"}
    effective = profile["runtime_assets"]["locked_paths"]["group2_factory"]
    assert identity.pin_check(identity.input_identity(copied, profile, settings, effective)) == []
    entry.write_text(original.replace(f"@{LOCKED_JWST}@", f"@{UNKNOWN_TOKEN}@"), encoding="utf-8")
    with pytest.raises(ValueError) as unknown:
        identity.input_identity(copied, profile, settings, effective)
    message = str(unknown.value)
    assert UNKNOWN_TOKEN in message and entry.as_posix() in message and repr(sorted(profile["runtime_assets"]["locked_paths"])) in message
    with pytest.raises(ValueError, match="no runtime inventory"):
        identity.scene_references(entry, None)
    entry.write_text(original.replace(f"@{LOCKED_JWST}@", f"@{URI_REFERENCE}@"), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot hash") as uri:
        identity.input_identity(copied, profile, settings, effective)
    assert URI_REFERENCE in str(uri.value) and entry.as_posix() in str(uri.value)


def test_solar_mode_never_reads_the_jwst_entry(case, scratch_tmp_root):
    # a probed scratch copy of the base without the jwst entry still passes the solar pin check with the same solar entry hash, and the jwst mode is refused for its missing main entry
    root, profile = case["root"], case["profile"]
    copied = scratch_tmp_root / "base_without_jwst_entry"
    shutil.copytree(root.path, copied, symlinks=True, ignore=shutil.ignore_patterns(*base.TREE_SKIP_DIRS))
    (copied / _relative(profile["scene_files"]["jwst"], root.path)).unlink()
    probed = base.run_probe(copied, "profile")
    assert not Path(probed["scene_files"]["jwst"]).exists()
    solar = identity.input_identity(copied, probed, {**case["settings"], "group1_scene_mode": "solar"}, case["effective"])
    assert _pin_names(identity.pin_check(solar)) == case["drift"]
    assert solar["scene_entry_sha256"] == identity.sha256_file(profile["scene_files"]["solar"])
    with pytest.raises(FileNotFoundError, match="main scene entry"):
        identity.input_identity(copied, probed, case["settings"], case["effective"])


def test_pin_check_names_an_old_factory_root(case):
    # the older Factory hashes differently and lacks class_labels.py, and both facts are reported with detected against expected
    if not (OLD_FACTORY / identity.FACTORY_REPLICATOR).is_file():
        pytest.skip(f"real artifact absent: {OLD_FACTORY / identity.FACTORY_REPLICATOR}")
    ident = identity.input_identity(case["root"], case["profile"], case["settings"], OLD_FACTORY, OLD_FACTORY)
    mismatches = identity.pin_check(ident)
    assert len(mismatches) == 2, mismatches
    replicator = [m for m in mismatches if m.startswith(f"{identity.RECORD_FACTORY_REPLICATOR}:")]
    assert len(replicator) == 1
    assert f"detected {OLD_FACTORY_SHA}" in replicator[0] and f"expected {case['profile']['capture_pins'][identity.FACTORY_PIN]}" in replicator[0]
    labels = [m for m in mismatches if m.startswith(f"{identity.RECORD_FACTORY_LABELS}:")]
    assert len(labels) == 1 and "missing file" in labels[0]
    record = next(r for r in ident["records"] if r["name"] == identity.RECORD_FACTORY_LABELS)
    assert record["sha256"] == "" and record["bytes"] == "" and record["matches_expected"] is False
    assert ident["factory_replicator_sha256"] == OLD_FACTORY_SHA and ident["factory_labels_sha256"] == ""
    assert len(identity.identity_records(ident)) == len(ident["records"])


def _lock_pin_line(record: dict, detected: str) -> str:
    """We spell the pin_check line for a lock-pinned record whose bytes hash to DETECTED."""
    return f"{record['name']}: {record['path']} sha256 detected {detected} expected {record['expected_sha256']} per {record['source']}"


def test_pin_check_names_a_lock_copy_that_differs_from_its_entry(case):
    # the scene target's record carries the pin of its first lock entry, so bytes that differ from what the runtime inventory lists are reported with detected, expected and the lock document and entry named
    if not case["profile"].get("runtime_assets"):
        pytest.skip("a base without a runtime inventory composes no lock copies")
    ident = _identity(case)
    altered = copy.deepcopy(ident)
    pointer = altered["scene"]["pointers"][0]
    hop = pointer["chain"][0]
    record = next(record for record in altered["records"] if record["path"] == pointer["pointer_path"])
    assert record["expected_sha256"] == hop["sha256"] == record["sha256"] and record["source"].endswith(f"{identity.LOCK_PIN_SOURCE}:{hop['document']} {hop['path']}")
    record["sha256"] = ident["scene_entry_sha256"]
    assert identity.pin_check(altered) == [_lock_pin_line(record, ident["scene_entry_sha256"])]


def test_pin_check_names_a_composed_lock_copy_that_differs_from_its_entry(case):
    # a lock copy the scene composes beside the main target, the inspector visual, is held to its first lock entry and named with detected, expected and the lock document
    if not case["profile"].get("runtime_assets"):
        pytest.skip("a base without a runtime inventory composes no lock copies")
    ident = _identity(case)
    assert identity.pin_check(ident) == []
    altered = copy.deepcopy(ident)
    ref = next(ref for ref in altered["scene"]["references"] if ref["record"] == identity.RECORD_INSPECTOR_ASSET)
    lock = ref["provenance"]
    record = next(record for record in altered["records"] if record["name"] == identity.RECORD_INSPECTOR_ASSET)
    assert record["sha256"] == lock["lock_sha256"] == record["expected_sha256"] and f"{lock['lock_document']} {lock['lock_path']}" in record["source"]
    record["sha256"] = ident["scene_entry_sha256"]
    assert identity.pin_check(altered) == [_lock_pin_line(record, ident["scene_entry_sha256"])]


def _base_copy_with_lock_edit(base_root: base.BaseRoot, scratch: Path, document: str, edit) -> tuple[Path, dict]:
    """We copy the in-tree base under scratch, apply EDIT to one of its lock documents, and probe the copy, leaving every composed file where the lock documents point."""
    copied = scratch / "base_lock_edit"
    shutil.copytree(base_root.path, copied, symlinks=True, ignore=shutil.ignore_patterns(*base.TREE_SKIP_DIRS))
    path = copied / document
    doc = json.loads(path.read_text(encoding="utf-8"))
    edit(doc)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return copied, base.run_probe(copied, "profile")


def test_pin_check_names_a_snapshot_layer_whose_lock_entry_differs(base_root, scratch_tmp_root):
    # a layer the snapshot scene loads is hashed and held to its runtime inventory entry, so an entry recording other bytes is named with the layer, both digests and the entry
    if base_root.source != base.SOURCE_IN_TREE:
        pytest.skip(f"base under test comes from R2P_BASE_ROOT={base_root.path}; this test edits a copy of the in-tree base")
    settings = {"scene_source": identity.GROUP1_SCENE_SOURCE, "group1_scene_mode": "jwst"}
    profile = base.run_probe(base_root, "profile")
    effective = profile["runtime_assets"]["locked_paths"]["group2_factory"]
    clean = identity.input_identity(base_root, profile, settings, effective)
    pointer = clean["scene"]["pointers"][0]
    layer = pointer["resolved_layers"][0]
    record = next(record for record in clean["records"] if record["path"] == layer["path"])
    runtime = next(document for document in clean["provenance"] if document["document"] == RUNTIME_LOCK_DOCUMENT)
    entry = Path(layer["path"]).relative_to(runtime["root"]).as_posix()
    assert record["name"].startswith(identity.RECORD_SCENE_LAYER_PREFIX) and record["sha256"] == layer["sha256"] == record["expected_sha256"]
    assert record["source"].endswith(f"{identity.LOCK_PIN_SOURCE}:{RUNTIME_LOCK_DOCUMENT} {entry}")
    # the edited entry records the bytes of the snapshot scene file itself, a real digest of another file
    other = pointer["pointer_sha256"]
    assert other != layer["sha256"]

    def edit(doc):
        """We point the layer's inventory entry at other bytes."""
        target = next(item for item in doc["files"] if item["path"] == entry)
        target["sha256"] = other

    copied, probed = _base_copy_with_lock_edit(base_root, scratch_tmp_root, RUNTIME_LOCK_DOCUMENT, edit)
    altered = identity.input_identity(copied, probed, settings, effective)
    named = next(item for item in altered["records"] if item["path"] == layer["path"])
    assert named["expected_sha256"] == other and named["matches_expected"] is False
    assert identity.pin_check(altered) == [_lock_pin_line(named, layer["sha256"])]
    assert f"{RUNTIME_LOCK_DOCUMENT} {entry}" in identity.pin_check(altered)[0]
    rows = {row["name"]: row for row in identity.identity_records(altered)}
    assert rows[named["name"]]["expected_sha256"] == other and rows[named["name"]]["matches_expected"] is False


def test_lock_links_hold_every_hop_to_the_bytes_it_names(base_root, scratch_tmp_root):
    # every link of every lock chain matches the bytes at its source, the snapshot copy's baseline copy and the published file; a lock document that lists other bytes for either is named with its hop, document, entry and both digests
    if base_root.source != base.SOURCE_IN_TREE:
        pytest.skip(f"base under test comes from R2P_BASE_ROOT={base_root.path}; this test edits a copy of the in-tree base")
    settings = {"scene_source": identity.GROUP1_SCENE_SOURCE, "group1_scene_mode": "jwst"}
    profile = base.run_probe(base_root, "profile")
    effective = profile["runtime_assets"]["locked_paths"]["group2_factory"]
    clean = identity.input_identity(base_root, profile, settings, effective)
    holders = [clean["scene"]["pointers"][0]["links"]] + [ref["provenance"]["links"] for ref in clean["scene"]["references"] if "provenance" in ref]
    checked = [link for links in holders for link in links]
    assert checked and all(link["status"] == identity.LINK_MATCH and link["detected_sha256"] == link["expected_sha256"] == identity.sha256_file(link["source"]) for link in checked)
    pointer = clean["scene"]["pointers"][0]
    first, second = pointer["chain"]
    assert [first["document"], second["document"]] == [RUNTIME_LOCK_DOCUMENT, BASELINE_LOCK_DOCUMENT]
    assert pointer["links"][0]["source"] == first["source"] and pointer["links"][0]["listed_sha256"] == second["sha256"] == first["source_sha256"]
    assert pointer["links"][1]["source"] == second["source"] == pointer["resolved_path"] and pointer["links"][1]["listed_sha256"] == ""
    # the edited baseline entry lists the bytes of the runtime snapshot copy and names the published bytes of the baseline copy as its source, both real digests of other files
    listed, source = first["sha256"], second["sha256"]
    assert listed != second["sha256"] and source != second["source_sha256"]

    def edit(doc):
        """We make the baseline entry of the snapshot scene list other bytes for itself and for its published source."""
        target = next(item for item in doc["files"] if item.get("path") == second["path"])
        target["sha256"], target["source_sha256"] = listed, source

    copied, probed = _base_copy_with_lock_edit(base_root, scratch_tmp_root, BASELINE_LOCK_DOCUMENT, edit)
    altered = identity.input_identity(copied, probed, settings, effective)
    path = pointer["pointer_path"]
    published = identity.sha256_file(second["source"])
    assert identity.pin_check(altered) == [
        f"lock_link: {path} hop 0 source {first['source']} sha256 detected {second['sha256']} expected {first['source_sha256']} per {first['document']} entry {first['path']}, and {second['document']} entry {second['path']} lists {listed}",
        f"lock_link: {path} hop 1 source {second['source']} sha256 detected {published} expected {source} per {second['document']} entry {second['path']}",
    ]


def test_config_set_edits_are_held_to_the_resolved_config(case):
    # the base's own validator applies --set edits to the scene mode and spp after the flags, so identity refuses to hash the flag values when the resolved config or an exact edit shows other values, and accepts edits that leave them alone
    profile, settings, effective = case["profile"], case["settings"], case["effective"]
    mode = settings["group1_scene_mode"]
    other_mode = next(name for name in sorted(profile["scene_files"]) if name != mode)
    half_spp = int(settings["pt_spp"]) // 2
    edits = [["capture.pt_spp", half_spp], ["group1_scene_mode", other_mode]]
    extra = [token for field, value in edits for token in (base.SET_FLAG, f"{field}={json.dumps(value)}")]
    verdicts = base.run_probe(case["root"], "validate", {"argvs": {"planned": case["argv"], "edited": case["argv"] + extra}})["results"]
    planned, edited = verdicts["planned"], verdicts["edited"]
    assert planned["ok"] is True and edited["ok"] is True, (planned.get("error"), edited.get("error"))
    assert identity._config_value(edited["config"], identity.CONFIG_PATHS["group1_scene_mode"], "test") == other_mode
    assert identity._config_value(edited["config"], identity.CONFIG_PATHS["pt_spp"], "test") == half_spp
    with_edits = {**settings, pairs.CONFIG_SET_KEY: edits}
    for config, source in ((edited["config"], identity.SOURCE_RESOLVED_CONFIG), (None, identity.SOURCE_CONFIG_SET)):
        with pytest.raises(ValueError, match=rf"config\.group1_scene_mode='{other_mode}' \(from {source}.*settings group1_scene_mode='{mode}'"):
            identity.input_identity(case["root"], profile, with_edits, effective, case["requested"], config=config)
        with pytest.raises(ValueError, match=rf"config\.capture\.pt_spp={half_spp} \(from {source}.*settings pt_spp={settings['pt_spp']}"):
            identity.renderer_settings(with_edits, effective, profile, config=config)
    # the planned argv resolves to the values we hash, so the identity and the renderer digest stand with the resolved config held beside them
    ident = identity.input_identity(case["root"], profile, settings, effective, case["requested"], config=planned["config"])
    assert _pin_names(identity.pin_check(ident)) == case["drift"] and ident["config_check"]["config_given"] is True
    assert {name: (entry["source"], entry["detected"]) for name, entry in ident["config_check"]["fields"].items()} == {name: (identity.SOURCE_RESOLVED_CONFIG, settings[name]) for name in identity.SCENE_CONFIG_SETTINGS}
    rs = identity.renderer_settings(settings, effective, profile, config=planned["config"])
    assert rs["digest"] == RENDERER_DIGEST and rs["config_check"]["fields"]["resolution"]["detected"] == [settings["resolution_w"], settings["resolution_h"]]
    # an edit that leaves every value we read alone needs no resolved config; a parent edit we cannot judge without it is refused, and accepted once the resolved config shows the values
    untouched = {**settings, pairs.CONFIG_SET_KEY: [["capture.archive", True]]}
    assert identity.renderer_settings(untouched, effective, profile)["config_check"]["edits"] == ["capture.archive=true"]
    parent = {**settings, pairs.CONFIG_SET_KEY: [["capture", planned["config"]["capture"]]]}
    with pytest.raises(ValueError, match=r"touch config\.capture\.pt_spp.*cannot tell"):
        identity.renderer_settings(parent, effective, profile)
    assert identity.renderer_settings(parent, effective, profile, config=planned["config"])["digest"] == RENDERER_DIGEST


def test_scene_references_leave_only_bare_mdl_names_to_the_search_paths(tmp_path):
    # a bare MDL module name absent beside its layer is a search path, while an anchored name, a present file and a missing layer stay relative so a missing file is still named
    layer = tmp_path / "layer.usda"
    (tmp_path / "present.mdl").write_text("mdl 1.0;\n", encoding="utf-8")
    layer.write_text("#usda 1.0\n(\n    subLayers = [\n        @layers/missing.usda@\n    ]\n)\n@OmniPBR.mdl@\n@./OmniSurface.mdl@\n@present.mdl@\n", encoding="utf-8")
    forms = {ref["reference"]: (ref["form"], ref["path"]) for ref in identity.scene_references(layer, {})}
    assert forms == {
        "layers/missing.usda": (identity.FORM_RELATIVE, (tmp_path / "layers" / "missing.usda").as_posix()),
        "OmniPBR.mdl": (identity.FORM_SEARCH_PATH, "OmniPBR.mdl"),
        "./OmniSurface.mdl": (identity.FORM_RELATIVE, (tmp_path / "OmniSurface.mdl").as_posix()),
        "present.mdl": (identity.FORM_RELATIVE, (tmp_path / "present.mdl").as_posix()),
    }
    assert identity.is_text_usd(layer) and not identity.is_text_usd(tmp_path / "present.mdl")
    crate = tmp_path / "crate.usd"
    crate.write_bytes(identity.CRATE_MAGIC + b"\x00")
    assert not identity.is_text_usd(crate) and not identity.is_text_usd(tmp_path / "absent.usda")


def test_other_scene_sources_compose_no_group1_entry(case):
    # every scene source the base parser offers besides group1 composes no group1 entry, so the scene block and its summary columns stay empty while the pins still check
    flag = case["profile"]["flags"].get(SCENE_SOURCE_FLAG)
    assert flag and identity.GROUP1_SCENE_SOURCE in flag["choices"], flag
    others = [choice for choice in flag["choices"] if choice != identity.GROUP1_SCENE_SOURCE]
    assert others, flag
    for choice in others:
        ident = _identity(case, scene_source=choice)
        scene = ident["scene"]
        assert scene["main_entry"] == "" and scene["entry_files"] == [] and scene["references"] == [] and scene["pointers"] == [], choice
        assert ident["scene_entry_sha256"] == ident["scene_resolved_version_path"] == ident["scene_resolved_manifest_sha256"] == "", choice
        assert not any(record["name"].startswith((identity.RECORD_SCENE_ENTRY_PREFIX, identity.RECORD_SCENE_REFERENCE_PREFIX, identity.RECORD_SCENE_LAYER_PREFIX)) for record in ident["records"]), choice
        assert _pin_names(identity.pin_check(ident)) == case["drift"], choice
        # the inspector visual still loads, so its chain is still held to the bytes it names
        links = ident["inspector_asset_provenance"]["links"]
        assert len(links) == len(ident["inspector_asset_provenance"]["chain"]) and all(link["status"] == identity.LINK_MATCH for link in links), choice
        if links:
            broken = copy.deepcopy(ident)
            broken["inspector_asset_provenance"]["links"][-1]["status"] = identity.LINK_MISMATCH
            assert len(identity.pin_check(broken)) == 1 and identity.pin_check(broken)[0].startswith(f"lock_link: {ident['inspector_asset_provenance']['start_path']} hop {len(links) - 1} "), choice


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


def test_input_identity_feeds_cli_consumer(case):
    # the real cli consumer reads our records list into identity_records rows and our flat summary values into the pair_manifest columns; a renamed helper fails here, never skips
    from r2p_harness import cli
    for helper in ("identity_rows_from", "identity_summary", "IDENTITY_SUMMARY_COLUMNS"):
        assert hasattr(cli, helper), f"cli consumer lacks {helper}; its identity reader moved and this contract test must follow it"
    ident = _identity(case)
    doc = {"inputs": ident}
    assert cli.identity_rows_from(doc) == identity.identity_records(ident)
    assert tuple(cli.IDENTITY_SUMMARY_COLUMNS) == identity.SUMMARY_KEYS
    assert cli.identity_summary(doc) == {key: ident[key] for key in identity.SUMMARY_KEYS}


def test_renderer_settings_read_the_effective_factory_and_the_probed_capture_module(case):
    # denoiser False and max_bounces 4 come from replicator.py at the effective root, capture_strategy viewport and multi_gpu False from the capture module the probe located, each with a line that points at the literal
    profile, settings, effective = case["profile"], case["settings"], case["effective"]
    capture = Path(profile["files"]["capture"])
    rs = identity.renderer_settings(settings, effective, profile)
    values = rs["settings"]
    replicator_lines = (Path(effective) / identity.FACTORY_REPLICATOR).read_text(encoding="utf-8").splitlines()
    capture_lines = capture.read_text(encoding="utf-8").splitlines()
    assert values["pt_max_bounces"]["value"] == 4 and values["pt_denoiser"]["value"] is False
    for name, literal in (("pt_max_bounces", "4"), ("pt_denoiser", "False"), ("pt_spp_factory_default", "128")):
        line = values[name]["line"]
        assert replicator_lines[line - 1].strip().rstrip(",") == literal, (name, line, replicator_lines[line - 1])
        assert values[name]["evidence"] == f"{Path(effective) / identity.FACTORY_REPLICATOR}:{line}" and values[name]["source"] == identity.SOURCE_CODE
    for name, fragment in (("capture_strategy", 'self.capture_strategy = "viewport"'), ("multi_gpu", '"/renderer/multiGpu/enabled", False')):
        line = values[name]["line"]
        assert fragment in capture_lines[line - 1], (name, line, capture_lines[line - 1])
        assert values[name]["evidence"] == f"{capture}:{line}" and values[name]["source"] == identity.SOURCE_CODE
    assert rs["capture_module_path"] == capture.as_posix() and rs["capture_module_sha256"] == identity.sha256_file(capture)
    assert values["realtime_renderer"]["value"] == pairs.RENDERER_CODE_NAMES["rasterized"]
    assert values["pathtraced_renderer"]["value"] == pairs.RENDERER_CODE_NAMES["path_traced"]
    assert values["pt_spp"] == {"value": int(settings["pt_spp"]), "source": identity.SOURCE_KNOB, "evidence": "R2P_PT_SPP", "line": None}
    assert rs["unknown"] == [] and rs["tokens_match_arm_labels"] is True
    assert rs["digest"] == identity.renderer_settings_digest(rs) == RENDERER_DIGEST
    assert identity.renderer_settings({**settings, "pt_spp": int(settings["pt_spp"]) * 2}, effective, profile)["digest"] != rs["digest"]
    without_capture = {**profile, "files": {role: path for role, path in profile["files"].items() if role != "capture"}}
    with pytest.raises(ValueError, match="files.capture"):
        identity.renderer_settings(settings, effective, without_capture)


def test_renderer_settings_marks_missing_constants_unknown(tmp_path):
    # Factory and capture sources without the expected literals yield unknown entries with no guessed value, the line numbers follow the text, and a missing source file is refused
    factory_root = tmp_path / "factory_root"
    replicator = factory_root / identity.FACTORY_REPLICATOR
    replicator.parent.mkdir(parents=True)
    replicator.write_text('x = 1\nself.pathtracing_max_bounces = int(\n    pathtraced_cfg.get(\n        "max_bounces",\n        6\n    )\n)\n', encoding="utf-8")
    capture = tmp_path / "capture_module.py"
    capture.write_text("y = 2\n", encoding="utf-8")
    profile = {"files": {"capture": capture.as_posix()}}
    settings = {"pt_spp": 128, "resolution_w": 2464, "resolution_h": 2056}
    rs = identity.renderer_settings(settings, factory_root, profile)
    assert rs["settings"]["pt_max_bounces"] == {"value": 6, "source": identity.SOURCE_CODE, "evidence": f"{replicator}:5", "line": 5}
    assert rs["settings"]["pt_denoiser"]["value"] is None and rs["settings"]["pt_denoiser"]["source"] == identity.SOURCE_UNKNOWN
    assert set(rs["unknown"]) == {"realtime_renderer", "pathtraced_renderer", "pt_spp_factory_default", "pt_denoiser", "capture_strategy", "multi_gpu"}
    for name in ("capture_strategy", "multi_gpu"):
        assert rs["settings"][name]["value"] is None and rs["settings"][name]["evidence"].startswith(f"{capture}: no match")
    assert rs["tokens_match_arm_labels"] is False
    capture.write_text('z = 3\n    self.capture_strategy = "annotator"\n    self.settings.set("/renderer/multiGpu/enabled", True)\n', encoding="utf-8")
    live = identity.renderer_settings(settings, factory_root, profile)
    assert live["settings"]["capture_strategy"] == {"value": "annotator", "source": identity.SOURCE_CODE, "evidence": f"{capture}:2", "line": 2}
    assert live["settings"]["multi_gpu"] == {"value": True, "source": identity.SOURCE_CODE, "evidence": f"{capture}:3", "line": 3}
    assert live["digest"] != rs["digest"]
    with pytest.raises(FileNotFoundError, match="factory root"):
        identity.renderer_settings(settings, tmp_path / "absent", profile)
    with pytest.raises(FileNotFoundError, match="files.capture"):
        identity.renderer_settings(settings, factory_root, {"files": {"capture": (tmp_path / "absent.py").as_posix()}})
    with pytest.raises(ValueError, match="pt_spp"):
        identity.renderer_settings({"resolution_w": 1, "resolution_h": 1}, factory_root, profile)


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
    # a directory outside any repository yields commit and subtree none and no exception; a missing directory is refused
    ident = identity.git_identity(tmp_path)
    assert ident["commit"] == "none" and ident["branch"] == "none" and ident["subtree"] == "none"
    assert ident["dirty"] is False and ident["is_repository"] is False
    assert ident["status_porcelain"] == "" and ident["status_prefix"] == ""
    assert identity.NOT_A_REPOSITORY in ident["git_error"]
    with pytest.raises(FileNotFoundError):
        identity.git_identity(tmp_path / "absent")


@needs_git
def test_git_identity_status_and_subtree_are_scoped_to_the_directory(tmp_path):
    # an uncommitted edit elsewhere leaves the queried subtree clean, each directory reports its own tree id at HEAD, and a directory never committed reports subtree none with git's reason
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
    assert subtree["subtree"] == _git(tmp_path, "rev-parse", "HEAD:a").strip() and root["subtree"] == _git(tmp_path, "rev-parse", "HEAD:").strip()
    assert subtree["subtree"] != root["subtree"]
    assert Path(subtree["toplevel"]).resolve() == tmp_path.resolve()
    (tmp_path / "a" / "keep.txt").write_text("changed\n", encoding="utf-8")
    assert identity.git_identity(tmp_path / "a")["dirty"] is True
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "new.txt").write_text("new\n", encoding="utf-8")
    untracked = identity.git_identity(tmp_path / "c")
    assert untracked["subtree"] == "none" and any(phrase in untracked["subtree_note"] for phrase in identity.NOT_IN_HEAD)


def test_git_identity_refuses_an_unreadable_repository(tmp_path, monkeypatch):
    # a git failure other than not-a-repository or a tree absent at HEAD is refused with its message instead of being recorded as commit none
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



@needs_git
def test_harness_identity_is_scoped_to_the_package(tmp_path):
    # the harness identity hashes every module, the schema and the job script, scopes its status and tree id to this package so base edits never mark it dirty, marks dirty only run-shaping changes, and refuses a repository that does not hold the package
    ident = identity.harness_identity(HARNESS_REPO)
    package = Path(identity.__file__).resolve().parent
    script = package.parent.parent / identity.JOB_SCRIPT
    assert ident["package_dir"] == package.as_posix() and ident["repo_dir"] == package.as_posix()
    assert ident["module_sha256"]["identity.py"] == identity.sha256_file(identity.__file__)
    assert ident["module_sha256"]["base.py"] == identity.sha256_file(package / "base.py")
    assert schema.SCHEMA_PATH.name in ident["module_sha256"] and ident["schema_version"] == schema.SCHEMA_VERSION
    assert script.is_file() and ident["job_script"]["path"] == script.as_posix() and ident["job_script"]["sha256"] == identity.sha256_file(script)
    expected_repository = (HARNESS_REPO / ".git").exists()
    assert ident["is_repository"] is expected_repository, (HARNESS_REPO, ident["git_error"])
    assert isinstance(ident["dirty"], bool) and isinstance(ident["dirty_any"], bool) and ident["python"].startswith("3.")
    if expected_repository:
        toplevel = Path(ident["toplevel"])
        prefix = _relative(package, toplevel).as_posix() + "/"
        assert ident["status_prefix"] == prefix and ident["harness_repo"] == HARNESS_REPO.resolve().as_posix()
        assert all(path.startswith(prefix) for path in _porcelain_paths(ident["status_porcelain"])), ident["status_porcelain"]
        runtime = [path[len(prefix):] for path in _porcelain_paths(ident["runtime_status_porcelain"])]
        assert all(("/" not in path and path.endswith(".py")) or path.startswith("schemas/") for path in runtime), ident["runtime_status_porcelain"]
        assert ident["job_script"]["status_porcelain"] == _git_out(toplevel, "status", "--porcelain", "--", _relative(script, toplevel).as_posix()) + ("\n" if ident["job_script"]["status_porcelain"] else "")
        assert ident["dirty"] == (bool(ident["runtime_status_porcelain"].strip()) or ident["job_script"]["dirty"])
        assert ident["dirty_any"] == (bool(ident["status_porcelain"].strip()) or ident["job_script"]["dirty"])
        assert ident["subtree"] == _git_out(toplevel, "rev-parse", f"HEAD:{prefix}") and len(ident["commit"]) == 40
    assert identity.harness_identity()["harness_repo"] == ""
    with pytest.raises(ValueError, match="not inside the given repository"):
        identity.harness_identity(tmp_path)


@needs_git
def test_run_scope_marks_only_run_shaping_changes_dirty(tmp_path):
    # in a real git repository laid out like ours, an edit to README.md or tests/ leaves the run clean while an edit to a module, the schema or the job script, or a new module, marks it dirty; a job script outside the repository is hashed with a note
    repo = tmp_path / "repo"
    package = repo / "autonomous" / "src" / "pkg"
    script = repo / "autonomous" / identity.JOB_SCRIPT
    files = {
        package / "mod.py": "x = 1\n", package / "README.md": "doc\n", package / "tests" / "test_mod.py": "def test_mod():\n    pass\n",
        package / "schemas" / "records.json": "{}\n", script: "#!/bin/bash\necho run\n",
    }
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    clean = identity.run_scope(package, script)
    assert clean["dirty"] is False and clean["dirty_any"] is False and clean["runtime_status_porcelain"] == "" and clean["job_script"]["status_porcelain"] == ""
    assert clean["job_script"]["sha256"] == identity.sha256_file(script) and clean["job_script"]["note"] == "" and clean["status_prefix"] == "autonomous/src/pkg/"
    (package / "README.md").write_text("edited\n", encoding="utf-8")
    (package / "tests" / "test_mod.py").write_text("edited\n", encoding="utf-8")
    (package / "tests" / "test_new.py").write_text("new\n", encoding="utf-8")
    docs = identity.run_scope(package, script)
    assert docs["dirty"] is False and docs["dirty_any"] is True and docs["runtime_status_porcelain"] == ""
    assert sorted(_porcelain_paths(docs["status_porcelain"])) == ["autonomous/src/pkg/README.md", "autonomous/src/pkg/tests/test_mod.py", "autonomous/src/pkg/tests/test_new.py"]
    for path, text in ((package / "mod.py", "x = 2\n"), (package / "schemas" / "records.json", "{\"v\": 2}\n"), (package / "new_module.py", "y = 1\n"), (script, "#!/bin/bash\necho edited\n")):
        original = path.read_text(encoding="utf-8") if path.exists() else None
        path.write_text(text, encoding="utf-8")
        scope = identity.run_scope(package, script)
        assert scope["dirty"] is True and scope["dirty_any"] is True, path
        named = _porcelain_paths(scope["job_script"]["status_porcelain"] if path == script else scope["runtime_status_porcelain"])
        assert named == [path.relative_to(repo).as_posix()], (path, named)
        assert scope["job_script"]["dirty"] is (path == script)
        if original is None:
            path.unlink()
        else:
            path.write_text(original, encoding="utf-8")
    assert identity.run_scope(package, script)["dirty"] is False
    outside = tmp_path / "outside.sbatch"
    outside.write_text("#!/bin/bash\n", encoding="utf-8")
    elsewhere = identity.run_scope(package, outside)
    assert elsewhere["job_script"]["sha256"] == identity.sha256_file(outside) and "outside the repository" in elsewhere["job_script"]["note"] and elsewhere["dirty"] is False
    absent = identity.run_scope(package, repo / "autonomous" / "sbatch" / "absent.sbatch")
    assert absent["job_script"]["sha256"] == "" and "absent" in absent["job_script"]["note"]


@needs_pointer
def test_resolve_scene_pointer_real_legacy_pointer():
    # the legacy pointer resolves to a published version directory with a manifest digest, and the current pointer is read beside it
    record = identity.resolve_scene_pointer(LEGACY_POINTER)
    assert record["pointer_sha256"] == identity.sha256_file(LEGACY_POINTER)
    assert record["pointer_bytes"] == LEGACY_POINTER.stat().st_size
    assert record["resolution_method"] in (identity.METHOD_TEXT, identity.METHOD_CRATE), record["resolution_method"]
    assert record["resolution_note"] and len(record["sublayers"]) >= 1 and record["resolved_layers"][0]["sha256"]
    version = Path(record["version_path"])
    assert (version / identity.PUBLICATION_MANIFEST).is_file()
    assert record["manifest_sha256"] == identity.sha256_file(version / identity.PUBLICATION_MANIFEST)
    assert record["resolved_is_current"] in (True, False)
    if version.name == "v1_1":
        assert record["manifest_sha256"] == V1_1_MANIFEST_SHA
    # without lock documents the scene_pointer entry point takes the same legacy route and adds an empty chain
    pointer = identity.scene_pointer(LEGACY_POINTER, [])
    assert pointer["chain"] == [] and pointer["version_path"] == record["version_path"] and pointer["resolution_method"] == record["resolution_method"]


@needs_pointer
def test_resolve_scene_pointer_matches_pxr_oracle():
    # the module resolves the crate pointer without any USD runtime; where pxr is importable in the test interpreter it serves only as the oracle for the sublayer list
    sdf = pytest.importorskip("pxr.Sdf")
    layer = sdf.Layer.FindOrOpen(LEGACY_POINTER.as_posix())
    assert layer is not None
    oracle = [Path(str(sub)).as_posix() for sub in layer.subLayerPaths]
    record = identity.resolve_scene_pointer(LEGACY_POINTER)
    assert LEGACY_POINTER.read_bytes().startswith(identity.CRATE_MAGIC)
    assert record["resolution_method"] == identity.METHOD_CRATE and "alias" in record["resolution_note"]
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


def test_identity_records_refuses_duplicate_names():
    # the identity_records table keys on name, so repeated names are refused by the schema
    ident = {"records": [
        {"name": "same", "path": "/a", "sha256": "a" * 64, "bytes": 1, "expected_sha256": "", "matches_expected": "", "source": "s"},
        {"name": "same", "path": "/b", "sha256": "b" * 64, "bytes": 2, "expected_sha256": "", "matches_expected": "", "source": "s"},
    ]}
    with pytest.raises(ValueError, match="duplicate key"):
        identity.identity_records(ident)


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


@pytest.mark.parametrize("umask_bits, expected_mode", [(0o002, 0o664), (0o022, 0o644)])
def test_write_identity_honors_the_umask(tmp_path, umask_bits, expected_mode):
    # identity.json is created under the umask instead of mkstemp's owner-only 0600, so teammates can read an attempt
    ident = {"schema_version": schema.SCHEMA_VERSION, "records": [], "scene_entry_sha256": ""}
    previous = os.umask(umask_bits)
    try:
        path = identity.write_identity(tmp_path / "identity.json", ident)
    finally:
        os.umask(previous)
    assert path.stat().st_mode & 0o777 == expected_mode, oct(path.stat().st_mode & 0o777)
    assert identity.load_identity(path) == ident
    assert not list(tmp_path.glob(".identity.json.*"))


def test_renderer_settings_digest_capture_dimensions_only_off_neutral(tmp_path):
    # the path-traced wait and render profile join the digest only when the plan departs from neutral, so every plan at the neutral pins keeps its digest; a plan that predates them records them as not planned, and a base that resolved another value is refused
    factory_root = tmp_path / "factory_root"
    (factory_root / identity.FACTORY_REPLICATOR).parent.mkdir(parents=True)
    (factory_root / identity.FACTORY_REPLICATOR).write_text("x = 1\n", encoding="utf-8")
    capture = tmp_path / "capture_module.py"
    capture.write_text("y = 2\n", encoding="utf-8")
    # an off-neutral render profile reads its switches from the base's render_profiles.py beside the capture module
    shutil.copyfile(Path(__file__).resolve().parents[2] / "jwst_code" / "interface" / "group2" / base.RENDER_PROFILE_MODULE, tmp_path / base.RENDER_PROFILE_MODULE)
    profile = {"files": {"capture": capture.as_posix()}}
    settings = {"pt_spp": 128, "resolution_w": 2464, "resolution_h": 2056}
    defaults = {key: {"offered": True, "value": neutral} for key, _path, neutral in base.CONFIG_DIMENSIONS}
    neutral, _ = base.resolve_dimensions(defaults, [], "test")
    bare = identity.renderer_settings(settings, factory_root, profile)
    pinned = identity.renderer_settings(settings, factory_root, profile, dimensions=neutral)
    assert pinned["digest"] == bare["digest"] and all(key not in pinned["settings"] for key in base.RENDER_DIMENSION_KEYS)
    assert {key: entry["source"] for key, entry in bare["capture_dimensions"].items()} == {key: identity.SOURCE_NOT_PLANNED for key in base.RENDER_DIMENSION_KEYS}
    assert {key: (entry["value"], entry["planned"]) for key, entry in pinned["capture_dimensions"].items()} == {"capture_pt_wait": ("frames", True), "capture_render_profile": ("legacy", True)}
    edits = [["capture.pt_wait", "converged"], ["capture.render_profile", "production_v1"]]
    asked, problems = base.resolve_dimensions(defaults, edits, "test")
    assert problems == {} and asked["non_neutral"] == ["capture_pt_wait", "capture_render_profile"]
    resolved = {"capture": {"pt_spp": 128, "resolution": [2464, 2056], "pt_wait": "converged", "render_profile": "production_v1"}}
    departed = identity.renderer_settings(settings, factory_root, profile, config=resolved, dimensions=asked)
    assert departed["digest"] != bare["digest"]
    assert departed["settings"]["capture_render_profile"]["value"] == "production_v1" and departed["settings"]["capture_pt_wait"]["source"] == base.DIMENSION_SOURCE_CONFIG_SET
    with pytest.raises(ValueError, match=r"config\.capture\.render_profile='legacy'.*planned 'production_v1'"):
        identity.renderer_settings(settings, factory_root, profile, config={"capture": {**resolved["capture"], "render_profile": "legacy"}}, dimensions=asked)


def test_renderer_settings_take_a_render_profiles_switches_over_the_factory_default(tmp_path):
    # production_v1 writes the OptiX denoiser on, the firefly filter off and auto exposure off after the Factory's settings, so the identity records the values the base's render_profiles.py declares, keeps the Factory denoiser as superseded and digests them; legacy leaves the Factory's value, and a profile without patterns records its denoiser unknown
    in_tree = Path(__file__).resolve().parents[2] / "jwst_code" / "interface" / "group2" / base.RENDER_PROFILE_MODULE
    factory_root = tmp_path / "factory_root"
    (factory_root / identity.FACTORY_REPLICATOR).parent.mkdir(parents=True)
    (factory_root / identity.FACTORY_REPLICATOR).write_text('denoise = pathtraced_cfg.get("denoiser", False)\n', encoding="utf-8")
    capture = tmp_path / "capture_module.py"
    capture.write_text("y = 2\n", encoding="utf-8")
    profile = {"files": {"capture": capture.as_posix()}}
    settings = {"pt_spp": 128, "resolution_w": 2464, "resolution_h": 2056}
    defaults = {key: {"offered": True, "value": neutral} for key, _path, neutral in base.CONFIG_DIMENSIONS}
    asked, problems = base.resolve_dimensions(defaults, [["capture.render_profile", "production_v1"]], "test")
    assert problems == {}
    with pytest.raises(FileNotFoundError, match="beside the capture module is not a file"):
        identity.renderer_settings(settings, factory_root, profile, dimensions=asked)
    shutil.copyfile(in_tree, tmp_path / base.RENDER_PROFILE_MODULE)
    legacy = identity.renderer_settings(settings, factory_root, profile)
    assert legacy["settings"]["pt_denoiser"]["value"] is False and legacy["superseded"] == {}
    chosen = identity.renderer_settings(settings, factory_root, profile, dimensions=asked)
    values = chosen["settings"]
    assert values["pt_denoiser"]["value"] is True and values["pt_denoiser"]["evidence"].startswith(f"{tmp_path / base.RENDER_PROFILE_MODULE}:")
    assert chosen["superseded"]["pt_denoiser"]["value"] is False and chosen["superseded"]["pt_denoiser"]["source"] == identity.SOURCE_CODE
    assert values["pt_firefly_filter"]["value"] is False and values["auto_exposure"]["value"] is False
    assert len(values["exposure_manifest_sha256"]["value"]) == 64 and values["exposure_manifest_sha256"]["value"] in in_tree.read_text(encoding="utf-8")
    assert not set(base.RENDER_PROFILE_PATTERNS["production_v1"]) & set(chosen["unknown"]) and chosen["digest"] != legacy["digest"]
    other, _ = base.resolve_dimensions(defaults, [["capture.render_profile", "production_v9"]], "test")
    unknown = identity.renderer_settings(settings, factory_root, profile, dimensions=other)
    assert unknown["settings"]["pt_denoiser"]["source"] == identity.SOURCE_UNKNOWN and "pt_denoiser" in unknown["unknown"]


def test_only_a_profile_that_reads_an_exposure_record_adds_identity_inputs(tmp_path):
    # the planned profile comes from the resolved config when given and from an exact R2P_CONFIG_SET edit otherwise; legacy adds no record, production_v1 names the version folder, record and pinned manifest digest the base declares
    in_tree = Path(__file__).resolve().parents[2] / "jwst_code" / "interface" / "group2" / base.RENDER_PROFILE_MODULE
    capture = tmp_path / "capture_module.py"
    capture.write_text("y = 2\n", encoding="utf-8")
    assert identity.planned_render_profile({}, None) == base.RENDER_PROFILE_NEUTRAL
    assert identity.planned_render_profile({"config_set": [["capture.render_profile", "production_v1"]]}, None) == "production_v1"
    assert identity.planned_render_profile({"config_set": [["capture.render_profile", "production_v1"]]}, {"capture": {"render_profile": "legacy"}}) == "legacy"
    assert identity.planned_render_profile({}, {"capture": {}}) == base.RENDER_PROFILE_NEUTRAL
    assert identity.render_profile_exposure(capture, base.RENDER_PROFILE_NEUTRAL) is None
    with pytest.raises(FileNotFoundError, match="beside the capture module is not a file"):
        identity.render_profile_exposure(capture, "production_v1")
    shutil.copyfile(in_tree, tmp_path / base.RENDER_PROFILE_MODULE)
    found = identity.render_profile_exposure(capture, "production_v1")
    text = in_tree.read_text(encoding="utf-8")
    assert found["record"].name == found["record_name"] == "lighting_exposure_v1.json" and found["manifest"].name == "PUBLICATION_MANIFEST.csv"
    assert f'"{found["record"].parent.as_posix()}"' in text and found["manifest_sha256"] in text
    (tmp_path / base.RENDER_PROFILE_MODULE).write_text("EXPOSURE_FILE = \"x.json\"\n", encoding="utf-8")
    with pytest.raises(ValueError, match="names no \\['version_dir', 'manifest', 'manifest_sha256'\\]"):
        identity.render_profile_exposure(capture, "production_v1")
