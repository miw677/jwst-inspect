"""We test the base adapter and its probe against the real in-tree base, the GitLab base when R2P_TEST_OLD_BASE_ROOT names it, the real v1 and v1.1 run outputs and a real Git LFS pointer from history, writing no launcher output."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from r2p_harness import base
from r2p_harness.knobs import knob_str

# an acceptance value the in-tree base moves with every merge, so the tests read it from the live probe and hold it to a real run of the same head instead of freezing it
PROBED = "read from the live probe"
# the shapes the probed recorder and run-config version strings take on every base so far
SCHEMA_PATTERNS = {"telemetry": r"jwst-telemetry-v\d+", "episodes": r"jwst-episode-metrics-v\d+", "config_schema": r"jwst-run-config-v\d+"}
# change plan W01 acceptance values per base, each traceable to the base's recorder, run config, adapter and lock modules; the GitLab base e62cbf7 is a fixed commit, so its values stay literal
EXPECTED = {
    "in_tree": {
        "session_close_supported": True,
        "telemetry": PROBED,
        "episodes": PROBED,
        # jwst_eval composes the published JWST v3 in place under Group 1's evaluation lighting (interface/published_assets.json)
        "scene_modes": ["jwst", "jwst_eval", "roman", "solar"],
        "config_schema": PROBED,
        "survey_mode": PROBED,
        "u2_handoff": False,
        "optional_pins": ["--no-u2-handoff"],
        "runtime_assets": True,
        "provenance_documents": ["interface/group1/asset_lock.json", "interface/runtime_assets.json"],
        "storage_accepted": {"group2_capture": True, "auto_capture": True},
        "factory_root_rewritten": True,
        "config_set_accepted": True,
        "close_refusal_text": "The interactive session has ended",
        "device_resolver": "_resolve_flight_device",
        "device_without_flag": "cpu",
        "missing_config_fields": [],
        "session_role": True,
        # G launchers/run_autonomous.py:319-344: the run-config defaults carry survey_mode, whose default the probe reads, and the parser offers every condition flag
        "capabilities": {"survey_mode_offered": True, "survey_mode_base_default": PROBED, "condition_flags_offered": ["--observation-delay-steps", "--command-delay-steps", "--relative-motion", "--cw-mean-motion-radps", "--cw-orbit-period-s", "--published-thrusters", "--no-published-thrusters"]},
    },
    "old": {
        "session_close_supported": False,
        "telemetry": ("jwst-telemetry-v6", 72),
        "episodes": ("jwst-episode-metrics-v7", 45),
        "scene_modes": ["jwst", "solar"],
        "config_schema": "jwst-run-config-v7",
        "survey_mode": None,
        "u2_handoff": None,
        "optional_pins": [],
        "runtime_assets": False,
        "provenance_documents": [],
        "storage_accepted": {"group2_capture": True, "auto_capture": False},
        "factory_root_rewritten": False,
        "config_set_accepted": False,
        "close_refusal_text": "invalid choice",
        "device_resolver": None,
        "device_without_flag": "cuda:0",
        "missing_config_fields": ["survey_mode", "inspection_target", "u2_handoff"],
        "session_role": False,
        "capabilities": {"survey_mode_offered": False, "survey_mode_base_default": None, "condition_flags_offered": []},
    },
}
# O interface/dashboard/dashboard_config.py:306: of the run-config dimensions the GitLab base offers only capture.archive, at its neutral True; the in-tree base offers all of them
OLD_OFFERED_DIMENSIONS = ("capture_archive",)
LOCKED_NAMES = ("jwst", "roman", "inspector", "inspector_spec", "starmap")
# O interface/dashboard/dashboard_config.py:61 / N interface/run_config.py:79
SEED_RANGE = [0, 2147483647]
# a file every base tree holds, removed from a copy to show tree_diff names it
LFS_RELATIVE = "interface/group1/group1_scene/jwst_scene.usda"
# the commit whose stored blobs the LFS pointer test reads; Git keeps the pointer of an LFS-tracked file as the blob and the smudge filter replaces it only on checkout
LFS_REVISION = "HEAD"
# git check-attr -z prints path, attribute and value separated by NUL; the .gitattributes filter value of an LFS-tracked path is lfs
LFS_ATTRIBUTE = "filter"
LFS_FILTER_VALUE = "lfs"
# capture gating per launch mode found by the base's own validator on both bases (F/compat_evidence/dry_validate_modes.out)
CAPTURE_BY_MODE = {"livestream": True, "viz_kit": True, "headless_cameras": False}
# the published JWST v2 version the lock chain must reach (change plan W05 acceptance)
PUBLISHED_JWST_VERSION = "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2"
PUBLISHED_JWST_MANIFEST_PREFIX = "9724a2b0c4fb"
DIRECTIONAL_SET = 'survey_mode="directional"'
UNKNOWN_FIELD_TEXT = "Unknown configuration field"
PATH_FLAGS = ("--out-dir", "--group2-storage-root", "--group2-retention-root")
FACTORY_FLAG = "--group2-factory-root"
SEED_FLAG = "--seed"
SCENE_FLAG = "--scene-source"
V1_ARMS = ("rasterized", "path_traced")
HEX64 = 64
DEVICE_FLAG = "--device"
# appended to one module of a scratch copy of the base so the real probe meets a candidate that exists but breaks inside its own import
BROKEN_SOURCE = "\ndef r2p_review_broken(:\n"
# appended to the storage module of a scratch copy: one attribute the harness relies on and one it only records
DROPPED_STORAGE_ATTRS = ("REQUIRED_CAPTURE_FIELDS", "CAPTURE_CADENCES")


def _probed(expected, detected, kind: str, probed_value):
    """We hold DETECTED to a literal acceptance value, or, for a PROBED one, to the live probe's PROBED_VALUE in the shape SCHEMA_PATTERNS names for KIND."""
    if expected != PROBED:
        assert detected == expected, (kind, detected, expected)
        return
    assert detected == probed_value, (kind, detected, probed_value)
    if kind in SCHEMA_PATTERNS:
        assert isinstance(detected, str) and re.fullmatch(SCHEMA_PATTERNS[kind], detected), (kind, detected)


def _metrics(arm_root: Path) -> Path:
    """We return the one launcher metrics directory under an arm root."""
    found = sorted((arm_root / "run").glob("*/metrics"))
    assert len(found) == 1, f"expected one metrics directory under {arm_root / 'run'}, detected {[p.as_posix() for p in found]}"
    return found[0]


def _header(path: Path) -> list[str]:
    """We read the header row of a launcher CSV table."""
    with open(path, newline="", encoding="utf-8") as fh:
        return next(csv.reader(fh))


def _rows(path: Path) -> list[dict]:
    """We read every row of a launcher CSV table as strings."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _flatten(value, prefix: str = "") -> dict:
    """We flatten a JSON value into dotted key paths so two manifests compare key by key."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    if isinstance(value, list):
        out = {}
        for index, item in enumerate(value):
            out.update(_flatten(item, f"{prefix}[{index}]"))
        return out
    return {prefix: value}


def _strings(value):
    """We yield every string key and value inside a JSON value."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def _snapshot(*directories: Path) -> dict:
    """We record size, mtime and sha256 of every file directly inside DIRECTORIES so a later comparison shows any write."""
    out = {}
    for directory in directories:
        for path in sorted(directory.iterdir()):
            if path.is_file():
                stat = path.stat()
                out[path.as_posix()] = (stat.st_size, stat.st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
    return out


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    """We run one read-only git command in ROOT."""
    return subprocess.run(["git", "-C", root.as_posix(), *args], capture_output=True, check=False)


def _clean_scopes() -> list[tuple[Path, str]]:
    """We name the git scopes that must stay unchanged: the in-tree base subtree and, when configured, the whole GitLab clone."""
    scopes = [(base.HARNESS_SRC / base.IN_TREE_BASE_NAME, ".")]
    old = knob_str("R2P_TEST_OLD_BASE_ROOT", "")
    if old:
        top = _git(Path(old), "rev-parse", "--show-toplevel")
        if top.returncode == 0:
            scopes.append((Path(top.stdout.decode().strip()), ":/"))
    return scopes


def _porcelain() -> dict:
    """We read git status --porcelain for every scope of _clean_scopes."""
    out = {}
    for root, pathspec in _clean_scopes():
        result = _git(root, "status", "--porcelain", "--", pathspec)
        out[root.as_posix()] = result.stdout.decode() if result.returncode == 0 else f"git status failed: {result.stderr.decode()}"
    return out


@pytest.fixture(scope="module", autouse=True)
def bases_stay_clean():
    """We require every base clone under test to show the same git status after this module as before it, which the plan expects to be empty."""
    before = _porcelain()
    print(f"bases_stay_clean before={before}", flush=True)
    yield
    after = _porcelain()
    print(f"bases_stay_clean after={after}", flush=True)
    assert after == before, f"git status changed during the base tests: before {before}, after {after}"
    assert all(not text for text in after.values()), f"git status --porcelain is not empty in a base clone: {after}"


@pytest.fixture(scope="module")
def case(request) -> dict:
    """We bundle one base under test with its real probe profile and the acceptance values that apply to it."""
    label = request.param
    if label == "old":
        root = request.getfixturevalue("old_base_root")
    else:
        root = request.getfixturevalue("base_root")
        if root.source != base.SOURCE_IN_TREE:
            pytest.skip(f"base under test comes from R2P_BASE_ROOT={root.path}, not the in-tree base, so the in-tree acceptance values do not apply")
    profile = base.run_probe(root, "profile")
    print(f"case label={label} base_root={root.path} profile_digest={base.profile_digest(profile)[:16]} elapsed_s={profile['elapsed_s']}", flush=True)
    return {"label": label, "root": root, "profile": profile, "expected": EXPECTED[label]}


def pytest_generate_tests(metafunc):
    """We run every test that takes the case fixture once on the in-tree base and once on the GitLab base."""
    if "case" in metafunc.fixturenames:
        metafunc.parametrize("case", ["in_tree", "old"], indirect=True, scope="module")


@pytest.fixture(scope="module")
def v1_settings(v1_arm_roots) -> dict:
    """We read the scenario settings the v1 proof attempt planned and ran with."""
    plan = json.loads((v1_arm_roots["rasterized"].parents[2] / "plan.json").read_text(encoding="utf-8"))
    return plan["settings"]


@pytest.fixture(scope="module")
def v1_argv(v1_arm_roots) -> list[str]:
    """We read the launcher arguments the v1 rasterized arm really ran with."""
    doc = json.loads((v1_arm_roots["rasterized"] / "launcher.argv.json").read_text(encoding="utf-8"))
    return base.launcher_args(doc["argv"])


def test_contract_tables_are_consistent():
    """We check the base fact tables are well formed: unique flags, required roles with candidates, roles covering the v1 digest columns and disjoint environment lists."""
    flags = [flag for _source, flag in base.LAUNCH_FLAGS]
    assert len(flags) == len(set(flags)), f"LAUNCH_FLAGS repeats a flag: {flags}"
    assert all(flag.startswith("--") for flag in flags)
    for role, spec in base.ROLES.items():
        assert spec["modules"], f"role {role} has no candidate module"
        assert isinstance(spec["optional"], bool), f"role {role} optional flag is {spec['optional']!r}"
    assert base.ROLES["run_config"]["modules"] == ("interface.run_config", "interface.dashboard.dashboard_config")
    assert [name for name, spec in base.ROLES.items() if spec["optional"]] == ["runtime_assets", "asset_baseline", "session"]
    for role, spec in base.ROLES.items():
        assert not set(spec.get("attrs", ())) & set(spec.get("info_attrs", ())), f"role {role} lists an attribute as both required and informational"
    assert set(base.CONFIG_FIELDS) <= set(base.MANIFEST_FIELDS) and set(base.REQUIRED_CONFIG_FIELDS) <= set(base.CONFIG_FIELDS)
    assert all(base.MANIFEST_FIELDS[name][0] == base.MANIFEST_CONFIG_KEY for name in base.CONFIG_FIELDS)
    assert base.ROLES["launcher"]["device_resolver"] and base.ROLES["runtime_assets"]["inventory_key"]
    assert len(base.ACTION_ROLES) == 6 and len(base.STATE_ROLES) == 13
    assert set(base.TELEMETRY_ROLES) == {*base.TELEMETRY_KEY_ROLES, *base.ACTION_ROLES, *base.STATE_ROLES}
    assert set(base.EPISODE_ROLES) == {"episode_id", "episode_status", "termination_reason"}
    assert not set(base.SCRUBBED_ENV) & (set(base.BASE_READ_ENV) | set(base.KIT_EULA_ENV))
    assert base.SCRUBBED_ENV == (*base.APP_LAUNCHER_ENV, *base.OUTPUT_ROOT_ENV, *base.SCENE_ENV) and len(set(base.SCRUBBED_ENV)) == len(base.SCRUBBED_ENV)
    assert set(base.ROLES["storage"]["guard_kwargs"]) == {"save_mode", "keep_episodes"} and base.ROLES["storage"]["guard_retention_kwarg"]
    assert all(base.MANIFEST_FIELDS[name][0] != base.MANIFEST_CONFIG_KEY for name in ("run_id", "arguments_out_dir"))
    assert base.HARNESS_SET_PINS == ("continuous=true",) and base.OPTIONAL_PINS == ("--no-u2-handoff",)
    assert base.STORAGE_DIR_CANDIDATES[0] == "group2_capture"
    assert set(base.LAUNCH_MODE_FLAGS) == set(CAPTURE_BY_MODE)


def test_resolve_base_root_defaults_to_the_in_tree_base(monkeypatch, base_root):
    """We resolve the in-tree base when R2P_BASE_ROOT is unset, whatever INSPECTION_ROOT or HOME say."""
    monkeypatch.delenv("R2P_BASE_ROOT", raising=False)
    # a member shell that exports another clone through INSPECTION_ROOT must not move the harness (B10)
    monkeypatch.setenv("INSPECTION_ROOT", base.HARNESS_SRC.as_posix())
    resolved = base.resolve_base_root()
    assert resolved.source == base.SOURCE_IN_TREE
    assert resolved.path == (base.HARNESS_SRC / base.IN_TREE_BASE_NAME).resolve()
    assert base.resolve_base_root(planned=resolved.path.as_posix()) == resolved


def test_resolve_base_root_from_the_knob_and_its_refusals(monkeypatch, base_root):
    """We take R2P_BASE_ROOT when set, refuse a directory without the launcher module and refuse a root that differs from the planned one."""
    monkeypatch.setenv("R2P_BASE_ROOT", base_root.path.as_posix())
    resolved = base.resolve_base_root()
    assert resolved.source == base.SOURCE_KNOB and resolved.path == base_root.path
    with pytest.raises(ValueError, match="differs from the planned"):
        base.resolve_base_root(planned=base.HARNESS_SRC.as_posix())
    monkeypatch.setenv("R2P_BASE_ROOT", base.HARNESS_SRC.as_posix())
    with pytest.raises(FileNotFoundError, match="launcher module"):
        base.resolve_base_root()
    with pytest.raises(ValueError, match="source"):
        base.base_root_from(base_root.path, "elsewhere")


def test_interpreter_resolves_and_refuses(monkeypatch, base_root):
    """We find the Isaac Lab interpreter under the default root and refuse a root that has none."""
    assert base.interpreter().is_file()
    monkeypatch.setenv("R2P_ISAACLAB_ROOT", base.HARNESS_SRC.as_posix())
    with pytest.raises(FileNotFoundError, match="Isaac Lab interpreter missing"):
        base.interpreter()


def test_child_env_scrubs_the_member_shell(monkeypatch, base_root):
    """We keep a member's launch-mode and scene variables away from the child, set the Kit acceptance variables, put the base root first on PYTHONPATH and record what we did."""
    for name in base.SCRUBBED_ENV:
        monkeypatch.delenv(name, raising=False)
    exported = {"ENABLE_CAMERAS": "1", "LIVESTREAM": "2", "GROUP1_SCENE_USD": base_root.path.as_posix(), "JWST_OUTPUT_ROOT": base.HARNESS_SRC.as_posix()}
    for name, value in exported.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("KIT_PORTABLE_ROOT", base.HARNESS_SRC.as_posix())
    env, subset = base.child_env(base_root)
    assert not set(base.SCRUBBED_ENV) & set(env)
    assert subset["scrubbed"] == sorted(exported)
    assert all(env[name] == value for name, value in base.KIT_EULA_ENV.items())
    assert env["PYTHONPATH"].split(os.pathsep)[0] == base_root.path.as_posix()
    assert subset["inherited"] == {"KIT_PORTABLE_ROOT": base.HARNESS_SRC.as_posix()}
    assert subset["set"]["PYTHONPATH"] == env["PYTHONPATH"]


def test_tree_digest_is_stable_location_independent_and_names_changes(case, scratch_tmp_root):
    """We digest the base twice with the same result, match its tracked and ignored file inventory, get the same digest from a copy and name a removed file."""
    root = case["root"].path
    first, second = base.tree_digest(root), base.tree_digest(root)
    assert first == second
    assert len(first["sha256"]) == HEX64 and first["files"] > 0 and first["bytes"] > 0
    if not _git(root, "status", "--porcelain", "--", ".").stdout:
        tracked = set(_git(root, "ls-files", "-z").stdout.decode().split("\0")) - {""}
        ignored = set(_git(root, "ls-files", "--others", "--ignored", "--exclude-standard", "-z")
                      .stdout.decode().split("\0")) - {""}
        # A clean Git checkout may still hold ignored run files; tree_digest intentionally includes them.
        expected = {relative for relative in tracked | ignored
                    if not any(part in base.TREE_SKIP_DIRS for part in Path(relative).parts[:-1])
                    and not relative.endswith(base.TREE_SKIP_SUFFIXES)}
        assert set(first[base.TREE_ENTRIES_KEY]) == expected, (
            f"digest inventory differs under {root}: "
            f"{set(first[base.TREE_ENTRIES_KEY]) ^ expected}"
        )
    copy = scratch_tmp_root / "base_copy"
    shutil.copytree(root, copy, symlinks=True, ignore=shutil.ignore_patterns(*base.TREE_SKIP_DIRS, *(f"*{suffix}" for suffix in base.TREE_SKIP_SUFFIXES)))
    copied = base.tree_digest(copy)
    assert copied["sha256"] == first["sha256"] and base.tree_diff(first, copied) == []
    (copy / LFS_RELATIVE).unlink()
    assert base.tree_diff(first, base.tree_digest(copy)) == [LFS_RELATIVE]
    # a summary without the per-file entries, as tree_digest keeps it or as the plan's base block names it, cannot name differing paths, so it is refused on either side
    summary = {key: value for key, value in first.items() if key != base.TREE_ENTRIES_KEY}
    plan_block = {"tree_sha256": first["sha256"], "tree_files": first["files"]}
    for bad in (summary, plan_block):
        for planned, current in ((bad, copied), (copied, bad)):
            with pytest.raises(ValueError, match=f"no '{base.TREE_ENTRIES_KEY}' mapping") as refused:
                base.tree_diff(planned, current)
            assert repr(sorted(bad)) in str(refused.value)


def _lfs_pointer_blob(root: Path) -> tuple[str, bytes, str]:
    """We read the stored blob of a Git LFS tracked file from the repository that holds ROOT, choosing the tracked paths through .gitattributes with git check-attr, preferring one under ROOT, and return its path relative to ROOT, its bytes and the repository path, skipping by name when the repository holds none."""
    if shutil.which("git") is None:
        pytest.skip("git not on PATH, so no stored LFS pointer can be read")
    top = _git(root, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        pytest.skip(f"real artifact absent: {root} is not inside a git clone ({top.stderr.decode().strip()})")
    repo = Path(top.stdout.decode().strip())
    prefix = Path(os.path.realpath(root)).relative_to(Path(os.path.realpath(repo))).as_posix()
    listed = _git(repo, "ls-tree", "-r", "-z", "--name-only", LFS_REVISION)
    paths = [path for path in listed.stdout.decode().split("\0") if path]
    checked = subprocess.run(["git", "-C", repo.as_posix(), "check-attr", "-z", "--stdin", LFS_ATTRIBUTE], input="".join(f"{path}\0" for path in paths).encode(), capture_output=True, check=False)
    fields = checked.stdout.decode().split("\0")
    tracked = [fields[index] for index in range(0, len(fields) - 2, 3) if fields[index + 2] == LFS_FILTER_VALUE]
    # a path under the base lands in the copy at its own place, and any other tracked path at its repository path inside the copy
    ordered = sorted(tracked, key=lambda path: (not path.startswith(f"{prefix}/"), path))
    print(f"lfs pointer search repo={repo} revision={LFS_REVISION} files={len(paths)} lfs_tracked={len(tracked)} under_base={sum(1 for path in tracked if path.startswith(prefix + '/'))}", flush=True)
    for path in ordered:
        blob = _git(repo, "cat-file", "blob", f"{LFS_REVISION}:{path}")
        if blob.returncode == 0 and blob.stdout.startswith(base.LFS_POINTER_PREFIX):
            relative = path[len(prefix) + 1:] if path.startswith(f"{prefix}/") else path
            return relative, blob.stdout, path
    pytest.skip(f"real artifact absent: none of the {len(tracked)} LFS-tracked paths at {LFS_REVISION} in {repo} stores a blob opening with {base.LFS_POINTER_PREFIX!r}")


def test_tree_digest_refuses_a_real_lfs_pointer(base_root, scratch_tmp_root):
    """We refuse a base tree that holds a real LFS pointer, the stored blob of an LFS-tracked file of this repository written where its content belongs, naming the file."""
    relative, pointer, repo_path = _lfs_pointer_blob(base_root.path)
    print(f"lfs pointer blob {LFS_REVISION}:{repo_path} bytes={len(pointer)} placed_at={relative}", flush=True)
    copy = scratch_tmp_root / "base_with_lfs_pointer"
    shutil.copytree(base_root.path, copy, symlinks=True, ignore=shutil.ignore_patterns(*base.TREE_SKIP_DIRS))
    (copy / relative).parent.mkdir(parents=True, exist_ok=True)
    (copy / relative).write_bytes(pointer)
    with pytest.raises(ValueError, match="Git LFS pointers") as refused:
        base.tree_digest(copy)
    assert relative in str(refused.value)


def test_profile_reports_the_acceptance_values(case):
    """We find every required role, the session capability, the recorder schemas and widths, four valid pins, the scene modes and the lock inventory each base really has."""
    profile, expected = case["profile"], case["expected"]
    assert profile["contract_version"] == base.BASE_CONTRACT_VERSION and profile["mode"] == "profile"
    assert profile["errors"] == {} and profile["outside_root"] == {}
    assert profile["failed_imports"] == {} and profile["missing_attrs"] == {}
    assert profile["app_launcher_args"] is True
    assert all(profile["modules"][role] for role, spec in base.ROLES.items() if not spec["optional"])
    # an absent role names no module, so a consumer never mistakes a missing or broken candidate for a loaded one
    assert all(profile["modules"][role] is None for role in profile["absent"]), {role: profile["modules"][role] for role in profile["absent"]}
    assert profile["session_close_supported"] is expected["session_close_supported"]
    assert profile["launcher"]["device_resolver"] == expected["device_resolver"]
    if expected["session_role"]:
        assert base.SESSION_CLOSE_COMMAND in profile["session"]["SESSION_COMMANDS"] and profile["session"]["SESSION_OPEN"]
    else:
        assert profile["session"] is None and "session" in profile["absent"]
    recorder = profile["recorder"]
    for kind, version_attr, columns_attr, roles in (("telemetry", "TELEMETRY_SCHEMA_VERSION", "TELEMETRY_CSV_COLUMNS", base.TELEMETRY_ROLES), ("episodes", "EPISODE_METRICS_SCHEMA_VERSION", "EPISODE_CSV_COLUMNS", base.EPISODE_ROLES)):
        columns = recorder[columns_attr]
        # every column list is unique and carries every role the harness reads; its version and width are held to a real run by test_profile_columns_match_the_real_run_on_that_base
        assert len(columns) == len(set(columns)) and set(roles) <= set(columns), (kind, sorted(set(roles) - set(columns)))
        if expected[kind] == PROBED:
            _probed(PROBED, recorder[version_attr], kind, recorder[version_attr])
        else:
            assert (recorder[version_attr], len(columns)) == expected[kind]
    pins = profile["capture_pins"]
    assert sorted(pins) == sorted(base.ROLES["capture"]["attrs"])
    assert all(isinstance(value, str) and (len(value) == HEX64 and set(value) <= set("0123456789abcdef") or os.path.isabs(value)) for value in pins.values()), pins
    assert sorted(profile["scene_files"]) == expected["scene_modes"]
    assert all(Path(entry).is_file() for entry in profile["scene_files"].values())
    assert all(profile["inspector"][field] for field in base.ROLES["inspector"]["profile_fields"])
    _probed(expected["config_schema"], profile["run_config"]["VERSION"], "config_schema", profile["run_config"]["VERSION"])
    defaults = profile[base.RUN_CONFIG_DEFAULTS_SECTION]
    capabilities = base.condition_capabilities(profile)
    dimension_defaults = capabilities.pop("dimension_defaults")
    wanted = dict(expected["capabilities"])
    if wanted["survey_mode_base_default"] == PROBED:
        wanted["survey_mode_base_default"] = defaults[base.SURVEY_MODE_FIELD]
        assert isinstance(defaults[base.SURVEY_MODE_FIELD], str) and defaults[base.SURVEY_MODE_FIELD]
    assert capabilities == wanted
    # the probe reads every run-config dimension from the base's own defaults; each one a base offers defaults to the neutral value the harness pins, which doctor and plan rely on
    offered = [key for key in base.DIMENSION_KEYS if dimension_defaults[key]["offered"]]
    assert offered == (list(base.DIMENSION_KEYS) if case["label"] == "in_tree" else list(OLD_OFFERED_DIMENSIONS)), offered
    assert all(dimension_defaults[key]["value"] == base.DIMENSION_NEUTRAL[key] for key in offered), dimension_defaults
    assert (base.SURVEY_MODE_FIELD in defaults["fields"]) is expected["capabilities"]["survey_mode_offered"] and {"seed", "episodes", "capture"} <= set(defaults["fields"])
    # both run-config modules import the mission dataclass; only the in-tree one offers the relative-motion translation the probe's condition stage calls
    assert defaults["conditions_call"] is bool(expected["capabilities"]["condition_flags_offered"]) and defaults["mission_class"] is True
    if expected["runtime_assets"]:
        locked = profile["runtime_assets"]["locked_paths"]
        assert set(LOCKED_NAMES) <= set(locked), sorted(locked)
        assert all(Path(path).exists() for path in locked.values()), {name: path for name, path in locked.items() if not Path(path).exists()}
        assert profile["asset_baseline"] is not None
    else:
        assert profile["runtime_assets"] is None and profile["asset_baseline"] is None
        assert sorted(profile["absent"]) == ["asset_baseline", "runtime_assets", "session"]


def test_manifest_base_root_and_base_relative_paths_on_real_manifests(v1_arm_roots, probe_arm_roots):
    """We read the base root each real arm's manifest records through its --scene-usd default, express its scene entry relative to that root, and match it by suffix against the same relative path, from two different clones."""
    roots = {}
    for label, arm_root in (("v1", v1_arm_roots["rasterized"]), ("v11", probe_arm_roots["livestream"])):
        manifest = json.loads((_metrics(arm_root) / base.MANIFEST_FILE).read_text(encoding="utf-8"))
        recorded = base.manifest_base_root(manifest)
        entry = base.manifest_field(manifest, "scene_source_usd")
        assert recorded and Path(base.manifest_field(manifest, "arguments_scene_usd")) == Path(recorded).joinpath(*base.BASE_ROOT_ANCHOR)
        relative, root = base.base_relative(entry, ["", "/data/shared/assets", recorded])
        assert (relative, root) == (LFS_RELATIVE, recorded)
        assert base.path_suffix_matches(entry, relative) and not base.path_suffix_matches(entry, relative.replace("jwst", "roman"))
        roots[label] = recorded
    # the two runs flew from different clones, which is why the cross-checks compare base-relative paths
    assert roots["v1"] != roots["v11"]
    assert base.manifest_base_root({"arguments": {"scene_usd": "/elsewhere/scene.usd"}}) is None and base.manifest_base_root({}) is None
    assert base.base_relative("relative/path", ["/x"]) == (None, None)


def test_condition_checks_on_real_manifests(v1_arm_roots, probe_arm_roots):
    """We judge the survey mode and condition fields real manifests record against directional, neutral conditions: the v1.1 probe flew regions, neither base writes the delay or motion fields, both fly without the valve model, and a survey pin passed to the GitLab base, which records no survey, is missing rather than accepted."""
    offered = {"survey_mode_offered": True, "survey_mode_base_default": "regions", "condition_flags_offered": []}
    inherent = {"survey_mode_offered": False, "survey_mode_base_default": None, "condition_flags_offered": []}
    for label, arm_root, capabilities, survey in (("v1", v1_arm_roots["rasterized"], inherent, base.CONDITION_NOT_RECORDED), ("v1_pinned", v1_arm_roots["rasterized"], offered, base.CONDITION_MISSING), ("v11", probe_arm_roots["livestream"], offered, base.CONDITION_DIFFERS)):
        neutral, problems = base.resolve_conditions(capabilities, base.SURVEY_MODE_INHERENT, dict(base.CONDITION_NEUTRAL), "/x")
        assert problems == {} and base.condition_argv(neutral) == []
        manifest = json.loads((_metrics(arm_root) / base.MANIFEST_FILE).read_text(encoding="utf-8"))
        checks = base.condition_checks(manifest, neutral)
        assert checks[base.SURVEY_MODE_FIELD]["status"] == survey, (label, checks)
        assert checks["published_thrusters"] == {"field": "mission.thruster_model", "planned": False, "detected": None, "rule": "present", "passed": False, "status": base.CONDITION_MATCHED}
        assert all(checks[key]["status"] == base.CONDITION_NOT_RECORDED for key in ("observation_delay_steps", "command_delay_steps", "relative_motion")), (label, checks)
        assert (checks[base.SURVEY_MODE_FIELD]["status"] in base.CONDITION_FAILING) is (label != "v1")


def test_profile_columns_match_the_real_run_on_that_base(case, v1_arm_roots, v13_arm_roots):
    """We match the probed column lists against the headers of the real run each base wrote: the job 26417 livestream probe of this head on the in-tree base (R2P_TEST_V13_ATTEMPT) and the v1 proof on the GitLab base."""
    arm_root = v13_arm_roots["rasterized"] if case["label"] == "in_tree" else v1_arm_roots["rasterized"]
    outputs = base.output_map(_metrics(arm_root), require=("manifest", "telemetry", "episodes"))
    manifest = json.loads(outputs["manifest"].read_text(encoding="utf-8"))
    recorder = case["profile"]["recorder"]
    assert _header(outputs["telemetry"]) == recorder["TELEMETRY_CSV_COLUMNS"]
    assert _header(outputs["episodes"]) == recorder["EPISODE_CSV_COLUMNS"]
    assert manifest["telemetry_schema"] == recorder["TELEMETRY_SCHEMA_VERSION"]
    assert manifest["episode_schema"] == recorder["EPISODE_METRICS_SCHEMA_VERSION"]
    # the run-config version and survey default this base probes are the ones the real run on it recorded, so a merge that moves either fails here until a new probe attempt is flown
    assert base.manifest_field(manifest, "config_schema") == case["profile"]["run_config"]["VERSION"]
    if case["label"] == "in_tree":
        assert base.manifest_field(manifest, "survey_mode") == base.condition_capabilities(case["profile"])["survey_mode_base_default"]


def test_profile_digest_is_stable_across_probe_runs(case):
    """We get the same profile digest from a second probe run of the same base, timings and run records excluded."""
    again = base.run_probe(case["root"], "profile")
    assert base.profile_digest(again) == base.profile_digest(case["profile"])


def test_seed_range_save_intervals_and_optional_pins(case):
    """We read the seed range, the archive intervals and the optional pins each base offers."""
    profile, expected = case["profile"], case["expected"]
    assert base.seed_range(profile) == SEED_RANGE
    assert base.save_intervals(profile) == {0: None, 1: 1, 2: 10, 3: 100}
    assert base.optional_pins(profile) == expected["optional_pins"]
    with pytest.raises(ValueError, match="RUN_INTEGER_RANGES"):
        base.seed_range({**profile, "run_config": {"RUN_INTEGER_RANGES": []}})


def test_check_profile_passes_the_v1_scenario_in_every_launch_mode(case, v1_settings):
    """We find no failing item for the v1 scenario settings in any launch mode, only absent optional items on the GitLab base."""
    for mode in CAPTURE_BY_MODE:
        findings = base.check_profile(case["profile"], v1_settings, mode)
        failed = [finding.as_dict() for finding in findings if finding.status == "fail"]
        assert failed == [], f"{case['label']} {mode}: {failed}"
        assert {finding.status for finding in findings} <= {"pass", "absent", "warn"}
    absent = sorted(finding.item for finding in base.check_profile(case["profile"], v1_settings, "livestream") if finding.status == "absent")
    if case["label"] == "old":
        # the GitLab base offers none of the condition flags and only one run-config dimension, so each neutral value it lacks is recorded as not offered rather than failed
        conditions = [f"condition:{key}" for key in base.CONDITION_KEYS]
        dimensions = [f"dimension:{key}" for key in base.DIMENSION_KEYS if key not in OLD_OFFERED_DIMENSIONS]
        assert absent == sorted(["asset_baseline", "optional_pin:--no-u2-handoff", "role:asset_baseline", "role:runtime_assets", "role:session", "runtime_assets", "session_close", *conditions, *dimensions])
    else:
        assert absent == []
        statuses = {finding.item: finding.status for finding in base.check_profile(case["profile"], v1_settings, "livestream")}
        assert statuses["session_close"] == statuses[f"flag:{base.CONTROL_DIR_FLAG}"] == "pass"


def test_check_profile_names_each_failure_with_detected_and_expected(case, v1_settings):
    """We fail an unknown launch mode, a scene mode the base lacks, out-of-range values and a save mode the storage refuses, each with what was detected and expected."""
    profile = case["profile"]

    def failing(settings, mode="livestream"):
        """We map each failing item to its detected and expected values."""
        return {finding.item: (finding.detected, finding.expected) for finding in base.check_profile(profile, settings, mode) if finding.status == "fail"}

    assert "launch_mode" in failing(v1_settings, "headless")
    roman = failing({**v1_settings, "group1_scene_mode": "roman"})
    if "roman" in case["expected"]["scene_modes"]:
        assert "scene_mode" not in roman
    else:
        assert roman["scene_mode"] == ("roman", case["expected"]["scene_modes"])
    ranges = {row[0]: [row[1], row[2]] for row in profile["run_config"]["RUN_INTEGER_RANGES"]}
    too_many = ranges["episodes"][1] + 1
    assert failing({**v1_settings, "episodes": too_many})["range:episodes"] == (too_many, ranges["episodes"])
    assert failing({**v1_settings, "capture_every": v1_settings["capture_every"] + 1})["range:capture_every"][1] == profile["run_config"]["CADENCES"]
    assert failing({**v1_settings, "save_mode": max(base.save_intervals(profile)) + 1})["storage:save_mode"][1] == sorted(base.save_intervals(profile))
    assert failing({**v1_settings, "save_mode": 0})["storage:save_mode"][0] is None


def test_check_profile_refuses_a_capture_cadence_the_save_mode_does_not_archive(case, v1_settings):
    """We fail a capture cadence that is not a multiple of the save mode's archive interval, as job 26476 flew (every 50 steps under save mode 3, interval 100) and collect then refused, and pass the same cadence under a save mode that archives every captured step."""
    profile = case["profile"]
    intervals = {mode: interval for mode, interval in base.save_intervals(profile).items() if interval}
    cadences = sorted(int(value) for value in profile["run_config"]["CADENCES"])
    uncovered = [(cadence, mode) for cadence in cadences for mode, interval in sorted(intervals.items()) if cadence % interval]
    if not uncovered:
        pytest.skip(f"{case['label']}: every offered cadence {cadences} is a multiple of every archive interval {intervals}")
    cadence, mode = uncovered[0]
    statuses = {finding.item: finding for finding in base.check_profile(profile, {**v1_settings, "capture_every": cadence, "save_mode": mode}, "livestream")}
    assert statuses["storage:archive_covers_capture"].status == "fail" and f"capture_every={cadence}" in statuses["storage:archive_covers_capture"].detected
    covering = [other for other, interval in sorted(intervals.items()) if cadence % interval == 0]
    assert covering, f"no save mode archives every {cadence}th step among {intervals}"
    passed = {finding.item: finding.status for finding in base.check_profile(profile, {**v1_settings, "capture_every": cadence, "save_mode": covering[0]}, "livestream")}
    assert passed["storage:archive_covers_capture"] == "pass"


def test_check_profile_fails_a_session_base_that_cannot_be_closed(case, v1_settings):
    """We fail a base that keeps a session but no longer offers the close command or the control-dir flag, and leave a base without a session module absent."""
    profile = case["profile"]

    def status(changed, item):
        """We return the status of one item for the profile with CHANGED keys replaced."""
        return {finding.item: finding.status for finding in base.check_profile({**profile, **changed}, v1_settings, "livestream")}.get(item)

    if not case["expected"]["session_role"]:
        assert status({}, "session_close") == "absent" and status({}, f"flag:{base.CONTROL_DIR_FLAG}") is None
        return
    # the real profile relabelled in memory: the close command renamed away while the session module stays
    flags = {flag: spec for flag, spec in profile["flags"].items()}
    flags[base.COMMAND_FLAG] = {**flags[base.COMMAND_FLAG], "choices": [choice for choice in flags[base.COMMAND_FLAG]["choices"] if choice != base.SESSION_CLOSE_COMMAND]}
    assert status({"flags": flags, "session_close_supported": False}, "session_close") == "fail"
    session = {**profile["session"], "SESSION_COMMANDS": [command for command in profile["session"]["SESSION_COMMANDS"] if command != base.SESSION_CLOSE_COMMAND]}
    assert status({"session": session}, "session_close") == "fail"
    without_control_dir = {flag: spec for flag, spec in profile["flags"].items() if flag != base.CONTROL_DIR_FLAG}
    assert status({"flags": without_control_dir}, f"flag:{base.CONTROL_DIR_FLAG}") == "fail"


def test_check_profile_fails_a_missing_locked_runtime_asset(case, v1_settings, scratch_tmp_root):
    """We fail, before any allocation, a pinned runtime asset whose path is gone, naming it with the path detected and the presence expected."""
    profile = case["profile"]
    if not case["expected"]["runtime_assets"]:
        statuses = {finding.item: finding.status for finding in base.check_profile(profile, v1_settings, "livestream")}
        assert statuses["runtime_assets"] == "absent" and not any(item.startswith("runtime_asset:") for item in statuses)
        return
    locked = profile["runtime_assets"]["locked_paths"]
    passing = {finding.item: finding for finding in base.check_profile(profile, v1_settings, "livestream")}
    assert all(passing[f"runtime_asset:{name}"].status == "pass" for name in locked) and passing["runtime_assets"].status == "pass"
    # a published version composed in place is checked as a version root, not as a snapshot path
    published = (profile["runtime_assets"].get("published") or {}).get("entries") or {}
    assert published and all(passing[f"runtime_asset:{name}"].expected == "an existing root of the pinned published version" for name in published)
    assert all(passing[f"runtime_asset:{name}"].expected == "an existing path in the pinned snapshot" for name in locked if name not in published)
    # the real profile relabelled in memory: one entry the planned jwst scene never references now points where nothing exists
    gone = (scratch_tmp_root / "pruned_snapshot" / Path(locked["roman"]).name).as_posix()
    relabelled = {**profile, "runtime_assets": {**profile["runtime_assets"], "locked_paths": {**locked, "roman": gone}}}
    findings = {finding.item: finding for finding in base.check_profile(relabelled, v1_settings, "livestream")}
    assert findings["runtime_asset:roman"].status == "fail" and findings["runtime_asset:roman"].detected == f"absent {gone}", findings["runtime_asset:roman"].as_dict()
    assert findings["runtime_assets"].status == "fail" and findings["runtime_assets"].detected["missing"] == ["roman"]
    assert [item for item, finding in findings.items() if finding.status == "fail"] == ["runtime_asset:roman", "runtime_assets"]


def test_profile_names_a_module_that_breaks_on_import(case, v1_settings, scratch_tmp_root):
    """We break one module in a scratch copy of the base and find its role recorded with no module, its import error named in a failing finding, and the launcher failing through the same cascade."""
    profile = case["profile"]
    target = "runtime_assets" if profile["files"].get("runtime_assets") else "scenes"
    copy = scratch_tmp_root / "base_broken_import"
    shutil.copytree(case["root"].path, copy, symlinks=True, ignore=shutil.ignore_patterns(*base.TREE_SKIP_DIRS))
    broken = copy / Path(profile["files"][target]).relative_to(case["root"].path.resolve())
    with open(broken, "a", encoding="utf-8") as fh:
        fh.write(BROKEN_SOURCE)
    probed = base.run_probe(copy, "profile")
    assert probed["modules"][target] is None and probed["failed_imports"][target] == profile["modules"][target]
    assert "SyntaxError" in probed["absent"][target] and broken.name in probed["absent"][target]
    assert all(probed["modules"][role] is None for role in probed["absent"]) and set(probed["failed_imports"]) <= set(probed["absent"])
    findings = {finding.item: finding for finding in base.check_profile(probed, v1_settings, "livestream")}
    for role in (target, "launcher"):
        finding = findings[f"role:{role}"]
        assert finding.status == "fail" and "SyntaxError" in str(finding.detected), finding.as_dict()
    if base.ROLES[target]["optional"]:
        # a broken optional module is a defect of the base, never the absent shape of an older base
        assert findings[target].status == "fail", findings[target].as_dict()


def test_profile_reads_attributes_one_at_a_time(case, v1_settings, scratch_tmp_root):
    """We drop one required and one informational storage attribute in a scratch copy and find each named by itself while the rest of the storage section is still read."""
    profile = case["profile"]
    copy = scratch_tmp_root / "base_dropped_attrs"
    shutil.copytree(case["root"].path, copy, symlinks=True, ignore=shutil.ignore_patterns(*base.TREE_SKIP_DIRS))
    storage = copy / Path(profile["files"]["storage"]).relative_to(case["root"].path.resolve())
    with open(storage, "a", encoding="utf-8") as fh:
        fh.write("".join(f"\ndel {name}\n" for name in DROPPED_STORAGE_ATTRS))
    probed = base.run_probe(copy, "profile")
    assert probed["missing_attrs"] == {"storage": list(DROPPED_STORAGE_ATTRS)} and probed["errors"] == {}
    assert probed["storage"]["SAVE_INTERVALS"] == profile["storage"]["SAVE_INTERVALS"] and probed["storage"]["RGB_FIELDS"] == profile["storage"]["RGB_FIELDS"]
    statuses = {finding.item: finding.status for finding in base.check_profile(probed, v1_settings, "livestream")}
    required, informational = DROPPED_STORAGE_ATTRS
    assert statuses[f"attr:storage.{required}"] == "fail" and statuses[f"attr:storage.{informational}"] == "warn"
    assert statuses["storage:freeze_check"] == "fail" and statuses["storage:save_mode"] == statuses["storage:rgb_fields"] == "pass"
    assert "probe_error:storage" not in statuses


def test_dry_validation_gates_capture_by_launch_mode(case, v1_settings, v1_argv, scratch_tmp_root):
    """We let each base's own validator judge the v1 argv in every launch mode: capture on for livestream and viz_kit, off for headless_cameras, and no run directory created."""
    profile, expected = case["profile"], case["expected"]
    head, tail = v1_argv[:v1_argv.index(SCENE_FLAG)], list(v1_argv[v1_argv.index(SCENE_FLAG):])
    run_id = tail[tail.index("--run-id") + 1]
    # validation must not create the run directory run_arm later requires to be absent (change plan Check 6)
    absent_root = scratch_tmp_root / "absent_arm" / "run"
    planned = {"--out-dir": absent_root / run_id / "metrics", "--group2-storage-root": absent_root / run_id / base.STORAGE_DIR_CANDIDATES[0], "--group2-retention-root": absent_root}
    for flag in PATH_FLAGS:
        tail[tail.index(flag) + 1] = planned[flag].as_posix()
    harness_values = {"harness.device": v1_settings["device"], "harness.kit_args": head[head.index("--kit_args") + 1]}
    pins = [item for pin in base.HARNESS_SET_PINS for item in (base.SET_FLAG, pin)] + base.optional_pins(profile)
    argvs = {}
    for mode, flags in base.LAUNCH_MODE_FLAGS.items():
        mode_head = []
        for value, flag in flags:
            mode_head += [flag] if value is None else [flag, harness_values.get(value, value)]
        argvs[mode] = mode_head + tail + pins
    over = list(argvs["livestream"])
    over[over.index(SEED_FLAG) + 1] = str(SEED_RANGE[1] + 1)
    argvs["seed_over_range"] = over
    argvs["directional"] = argvs["livestream"] + [base.SET_FLAG, DIRECTIONAL_SET]
    argvs["unknown_flag"] = argvs["livestream"] + ["--r2p-no-such-flag"]
    # an empty R2P_DEVICE omits the flag, so the launcher's own device step decides (DEC-8)
    no_device = list(argvs["livestream"])
    del no_device[no_device.index(DEVICE_FLAG):no_device.index(DEVICE_FLAG) + 2]
    argvs["no_device"] = no_device
    result = base.run_probe(case["root"], "validate", {"argvs": argvs})
    verdicts = result["results"]
    for mode, capture in CAPTURE_BY_MODE.items():
        verdict = verdicts[mode]
        assert verdict["ok"] is True, f"{case['label']} {mode}: {verdict['error']}"
        assert verdict["stream"] is capture and verdict["capture_enabled"] is capture, (mode, verdict["stream"], verdict["capture_enabled"])
        assert verdict["seed"] == int(argvs[mode][argvs[mode].index(SEED_FLAG) + 1]) and verdict["continuous"] is True
        _probed(expected["config_schema"], verdict["config_schema"], "config_schema", profile["run_config"]["VERSION"])
        # with no survey edit the validator resolves the base's own default, which the profile read from the same run-config module
        _probed(expected["survey_mode"], verdict["survey_mode"], "survey_mode", (profile[base.RUN_CONFIG_DEFAULTS_SECTION] or {}).get(base.SURVEY_MODE_FIELD))
        assert verdict["u2_handoff"] == expected["u2_handoff"]
        alias = tail[tail.index(FACTORY_FLAG) + 1]
        assert (verdict["factory_root_effective"] != alias) is expected["factory_root_rewritten"], (alias, verdict["factory_root_effective"])
        assert len(verdict["config_sha256"]) == HEX64
        assert verdict["missing_fields"] == expected["missing_config_fields"]
        assert verdict["device_parsed"] == verdict["device_effective"] == v1_settings["device"] and verdict["device_resolver"] == expected["device_resolver"]
    unpinned = verdicts["no_device"]
    assert unpinned["ok"] is True and unpinned["device_resolver"] == expected["device_resolver"]
    assert unpinned["device_effective"] == expected["device_without_flag"], (unpinned["device_parsed"], unpinned["device_effective"])
    refused = verdicts["seed_over_range"]
    assert refused["ok"] is False and refused["stage"] == "apply" and refused["launcher_refusal"] is True
    assert f"between {SEED_RANGE[0]} and {SEED_RANGE[1]}" in refused["error"]
    directional = verdicts["directional"]
    if expected["config_set_accepted"]:
        assert directional["ok"] is True and directional["survey_mode"] == "directional"
    else:
        assert directional["ok"] is False and UNKNOWN_FIELD_TEXT in directional["error"]
    unknown = verdicts["unknown_flag"]
    assert unknown["ok"] is False and unknown["stage"] == "parse" and "--r2p-no-such-flag" in unknown["error"]
    assert not absent_root.exists(), f"the base validator created {sorted(p.as_posix() for p in absent_root.rglob('*'))}"


def test_storage_probe_picks_group2_capture(case, v1_settings, scratch_tmp_root):
    """We let each base's own storage guard judge the candidate folder names and pick group2_capture on both, leaving the scratch folder empty."""
    payload = {"scratch": scratch_tmp_root.as_posix(), "save_mode": v1_settings["save_mode"], "keep_episodes": v1_settings["keep_episodes"]}
    result = base.run_probe(case["root"], "storage", payload)
    accepted = {name: verdict["accepted"] for name, verdict in result["results"].items()}
    assert accepted == case["expected"]["storage_accepted"]
    assert result["chosen"] == base.storage_choice(result) == "group2_capture"
    assert all(verdict["error"] for verdict in result["results"].values() if not verdict["accepted"])
    assert list(scratch_tmp_root.iterdir()) == []
    with pytest.raises(ValueError, match="accepted none"):
        base.storage_choice({"candidates": list(accepted), "results": {name: {"accepted": False} for name in accepted}})


def test_run_probe_refuses_bad_requests_loudly(base_root, scratch_tmp_root):
    """We refuse an unknown mode and a missing payload before starting anything, and turn a real probe refusal into an error carrying its own text."""
    with pytest.raises(ValueError, match="probe mode"):
        base.run_probe(base_root, "launch")
    with pytest.raises(ValueError, match="needs a payload"):
        base.run_probe(base_root, "validate")
    with pytest.raises(RuntimeError, match="non-empty argvs"):
        base.run_probe(base_root, "validate", {"argvs": {}})
    with pytest.raises(RuntimeError, match="existing scratch directory"):
        base.run_probe(base_root, "storage", {"scratch": (scratch_tmp_root / "absent").as_posix()})


def test_output_map_resolves_both_capture_folder_names(v1_arm_roots, probe_arm_roots):
    """We locate every output of the v1 arms (group2_capture_<hex>) and the v1.1 livestream arm (capture_<hex>) through their own manifests."""
    arms = {f"v1_{arm}": v1_arm_roots[arm] for arm in V1_ARMS}
    arms["v11_livestream"] = probe_arm_roots["livestream"]
    for label, arm_root in arms.items():
        metrics = _metrics(arm_root)
        outputs = base.output_map(metrics, require=("status", "manifest", "telemetry", "episodes", "gate", "capture_stream", "image_root"))
        assert outputs["missing"] == [], (label, outputs["missing"], outputs["notes"])
        assert {outputs["found"][name] for name in ("telemetry", "episodes", "gate", "capture_stream")} == {"manifest"}, (label, outputs["found"])
        assert outputs["capture_stream"].parent == metrics and outputs["frames"].is_file() and outputs["transitions"].is_file()
        assert outputs["image_root"].is_dir() and outputs["image_root"].parent == metrics.parent
        assert outputs["run_id"] == outputs["manifest_run_id"] == metrics.parent.name
        expected_prefix = "capture_" if label.startswith("v11") else "group2_capture_"
        assert outputs["capture_stream"].name.startswith(expected_prefix) and outputs["capture_stream"].name != "capture_status.json"


def test_output_map_reports_capture_disabled_and_missing_metrics(probe_arm_roots, scratch_tmp_root):
    """We report the headless arm's capture as disabled by the base, refuse it when the stream is required and report an absent metrics directory."""
    outputs = base.output_map(_metrics(probe_arm_roots["headless_cameras"]))
    assert outputs["found"]["capture_stream"] == "capture_disabled" and outputs["capture_stream"] is None and outputs["frames"] is None
    assert outputs["telemetry"].is_file() and outputs["episodes"].is_file()
    with pytest.raises(FileNotFoundError, match="capture_disabled"):
        base.output_map(_metrics(probe_arm_roots["headless_cameras"]), require=("capture_stream",))
    absent = base.output_map(scratch_tmp_root / "run" / "absent" / "metrics")
    assert absent["status"] is None and set(absent["missing"]) >= {"status", "manifest", "telemetry", "capture_stream"}


def test_output_map_follows_a_moved_attempt(probe_arm_roots, scratch_tmp_root):
    """We find the outputs of a relocated copy of a real metrics directory by basename and say where the recorded paths pointed."""
    metrics = _metrics(probe_arm_roots["livestream"])
    moved = scratch_tmp_root / "run" / metrics.parent.name / "metrics"
    shutil.copytree(metrics, moved)
    outputs = base.output_map(moved, require=("telemetry", "episodes", "capture_stream"))
    assert outputs["telemetry"] == moved / outputs["telemetry"].name and outputs["found"]["telemetry"] == "basename"
    assert outputs["capture_stream"].parent == moved and outputs["found"]["capture_stream"] == "basename"
    assert outputs["found"]["image_root"].startswith("manifest_outside")
    assert any(metrics.parent.as_posix() in note for note in outputs["notes"])


def test_resolve_roles_and_header_digest_on_real_headers(v1_arm_roots, probe_arm_roots):
    """We map every role on the real v1 and v1.1 headers, digest each header and refuse a missing, ambiguous or repeated column."""
    headers = {
        "v1": (_header(base.output_map(_metrics(v1_arm_roots["rasterized"]))["telemetry"]), _header(base.output_map(_metrics(v1_arm_roots["rasterized"]))["episodes"])),
        "v11": (_header(base.output_map(_metrics(probe_arm_roots["livestream"]))["telemetry"]), _header(base.output_map(_metrics(probe_arm_roots["livestream"]))["episodes"])),
    }
    for telemetry, episodes in headers.values():
        assert base.resolve_roles(telemetry, base.TELEMETRY_ROLES) == {role: role for role in base.TELEMETRY_ROLES}
        assert base.resolve_roles(episodes, base.EPISODE_ROLES) == {role: role for role in base.EPISODE_ROLES}
    v1_header, v11_header = headers["v1"][0], headers["v11"][0]
    assert base.header_sha256(v1_header) == hashlib.sha256(json.dumps(v1_header, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert base.header_sha256(v1_header) != base.header_sha256(v11_header)
    assert base.header_sha256(list(v11_header)) == base.header_sha256(tuple(v11_header))
    with pytest.raises(ValueError, match="seed"):
        base.resolve_roles([column for column in v11_header if column != "seed"], base.TELEMETRY_ROLES)
    with pytest.raises(ValueError, match="ambiguous"):
        base.resolve_roles(v11_header, {"step": ("step", "seed")})
    with pytest.raises(ValueError, match="repeats"):
        base.resolve_roles(v11_header + ["step"], base.TELEMETRY_ROLES)


def test_harness_columns_rename_aliases_and_reserved_names_on_a_real_header(probe_arm_roots):
    """We carry the real v1.1 header verbatim, write a role alias under its role name and a column a harness prefix column takes under the launcher prefix, and refuse a mapping that writes one name twice."""
    header = _header(base.output_map(_metrics(probe_arm_roots["livestream"]))["telemetry"])
    prefix = ("pair_id", "arm", "mode", "action_digest", "state_digest")
    assert base.harness_header(header, base.TELEMETRY_ROLES, prefix) == header
    # a role table whose step role names only control_mode stands for a recorder that renamed the step column to it
    aliased = {**base.TELEMETRY_ROLES, "step": ("control_mode",)}
    renamed = base.harness_columns([column for column in header if column != "step"], aliased, prefix)
    assert renamed["control_mode"] == "step" and sum(1 for name in renamed.values() if name == "step") == 1
    reserved = base.harness_columns(header, base.TELEMETRY_ROLES, (*prefix, "control_mode"))
    assert reserved["control_mode"] == f"{base.LAUNCHER_COLUMN_PREFIX}control_mode"
    with pytest.raises(ValueError, match="twice or onto the harness prefix"):
        base.harness_columns(header, aliased, prefix)


def test_control_ownership_on_real_telemetry(v1_arm_roots, probe_arm_roots):
    """We find both v1.1 arms flown automatically under attached manual controls, the v1 arm not recorded, and name the first manual step or missing columns."""
    for route in ("livestream", "headless_cameras"):
        outputs = base.output_map(_metrics(probe_arm_roots[route]))
        manifest = json.loads(outputs["manifest"].read_text(encoding="utf-8"))
        rows = _rows(outputs["telemetry"])
        verdict = base.control_ownership(manifest, _header(outputs["telemetry"]), rows)
        assert verdict["status"] == base.CONTROL_AUTOMATIC and verdict["details"]["rows"] == len(rows) > 0, (route, verdict)
    v1 = base.output_map(_metrics(v1_arm_roots["rasterized"]))
    v1_manifest = json.loads(v1["manifest"].read_text(encoding="utf-8"))
    assert base.control_ownership(v1_manifest, _header(v1["telemetry"]), _rows(v1["telemetry"]))["status"] == base.CONTROL_NOT_RECORDED
    live = base.output_map(_metrics(probe_arm_roots["livestream"]))
    live_manifest = json.loads(live["manifest"].read_text(encoding="utf-8"))
    rows = _rows(live["telemetry"])
    # one real row relabelled in memory exercises the refusal branch of this pure function; the run-level proof is the W14 guard probe
    flipped = dict(rows[len(rows) // 2], control_mode="manual")
    verdict = base.control_ownership(live_manifest, _header(live["telemetry"]), rows[: len(rows) // 2] + [flipped] + rows[len(rows) // 2 + 1:])
    assert verdict["status"] == base.CONTROL_VIOLATED and verdict["details"]["first_violation"]["step"] == flipped["step"]
    assert verdict["details"]["violating_rows"] == {"control_mode": 1}
    missing = base.control_ownership(live_manifest, _header(v1["telemetry"]), _rows(v1["telemetry"]))
    assert missing["status"] == base.CONTROL_VIOLATED and missing["details"]["missing_columns"] == list(base.CONTROL_OWNERSHIP)


def test_flight_done_reads_the_real_session_files(v1_arm_roots, probe_arm_roots):
    """We read the closed session of the v1.1 livestream arm as not awaiting a close, and the unlinked headless and v1 arms as done at their terminal status."""
    live = _metrics(probe_arm_roots["livestream"])
    session = base.session_state(live)
    assert session["linked"] is True and session["state"] == "closed" and session["close_requested"] is True and session["start_pending"] is False
    assert Path(session["directory"]) == live.parent.resolve()
    done, reason = base.flight_done(live)
    assert done is False and "'closed'" in reason
    for metrics in (_metrics(probe_arm_roots["headless_cameras"]), _metrics(v1_arm_roots["rasterized"])):
        assert base.session_state(metrics)["linked"] is False
        done, reason = base.flight_done(metrics)
        assert done is True and base.SESSION_LINK_FILE in reason


def test_session_state_refuses_a_link_outside_the_run_folder(probe_arm_roots, scratch_tmp_root):
    """We refuse, as the base does, a session link that names a directory outside the copied flight's run folder."""
    metrics = _metrics(probe_arm_roots["livestream"])
    moved = scratch_tmp_root / "run" / metrics.parent.name / "metrics"
    shutil.copytree(metrics, moved)
    with pytest.raises(ValueError, match="sibling run directory"):
        base.session_state(moved)


def test_close_session_refusal_on_the_base_under_test_leaves_evidence_unchanged(case, v1_arm_roots, probe_arm_roots, scratch_tmp_root):
    """We send the base's own close command to a real finished flight: the in-tree base refuses an ended session and the GitLab base has no such command, and no evidence file changes."""
    arm_root = probe_arm_roots["livestream"] if case["label"] == "in_tree" else v1_arm_roots["rasterized"]
    metrics = _metrics(arm_root)
    # the command is real and state-changing, so we send it only when the base must refuse it: an ended session, or a base whose parser has no such command and an unlinked flight
    session = base.session_state(metrics)
    if case["profile"]["session_close_supported"]:
        open_states = (case["profile"].get("session") or {}).get("SESSION_OPEN") or []
        if not open_states or not session["linked"] or session["state"] in open_states:
            pytest.skip(f"retained evidence not safe to send {base.SESSION_CLOSE_COMMAND}: linked={session['linked']} state={session['state']!r} open_states={open_states}")
    elif session["linked"]:
        pytest.skip(f"retained evidence not safe to send {base.SESSION_CLOSE_COMMAND}: base offers no such command but the flight links a session at {session['directory']}")
    before = _snapshot(metrics, metrics.parent)
    env, _subset = base.child_env(case["root"])
    record = base.close_session(case["root"], metrics, env, scratch_tmp_root / "close_session.log")
    assert record["exit_status"] != 0 and record["outcome"] == "refused" and record["stalled"] is False, record
    assert any(case["expected"]["close_refusal_text"] in line for line in record["output_tail"]), record["output_tail"]
    assert record["argv"][-4:] == [base.COMMAND_FLAG, base.SESSION_CLOSE_COMMAND, base.CONTROL_DIR_FLAG, metrics.as_posix()]
    assert (scratch_tmp_root / "close_session.log").stat().st_size > 0
    assert _snapshot(metrics, metrics.parent) == before


def test_poll_and_progress_print_knobs_default_override_and_refusal(monkeypatch):
    # every wait loop reads the poll and its print cadence here, with the documented defaults, and refuses values the loops cannot use
    monkeypatch.delenv(base.POLL_KNOB, raising=False)
    monkeypatch.delenv(base.PROGRESS_PRINT_KNOB, raising=False)
    assert base.poll_interval_s() == base.POLL_DEFAULT_S == 10.0
    assert base.progress_print_interval_s() == base.PROGRESS_PRINT_DEFAULT_S == 10.0
    monkeypatch.setenv(base.POLL_KNOB, "0.5")
    monkeypatch.setenv(base.PROGRESS_PRINT_KNOB, "0")
    assert base.poll_interval_s() == 0.5 and base.progress_print_interval_s() == 0.0
    monkeypatch.setenv(base.POLL_KNOB, "0")
    with pytest.raises(ValueError, match="R2P_POLL_S=0.0 must be positive"):
        base.poll_interval_s()
    monkeypatch.setenv(base.PROGRESS_PRINT_KNOB, "-1")
    with pytest.raises(ValueError, match="R2P_PROGRESS_PRINT_S=-1.0 must be non-negative"):
        base.progress_print_interval_s()


def test_supervised_run_paces_its_progress_line_apart_from_the_poll(monkeypatch, scratch_tmp_root, capsys):
    # a real short process: a short poll wakes the wait often while the progress line keeps its own cadence, and a cadence of zero prints at every poll
    monkeypatch.setenv(base.POLL_KNOB, "0.1")
    monkeypatch.setenv(base.PROGRESS_PRINT_KNOB, "60")
    argv = ["sleep", "1.5"]
    paced = base._supervised_run(argv, scratch_tmp_root, dict(os.environ), scratch_tmp_root / "paced.log", 30.0, "cadence_probe")
    paced_lines = capsys.readouterr().out.count("cadence_probe progress ")
    monkeypatch.setenv(base.PROGRESS_PRINT_KNOB, "0")
    every = base._supervised_run(argv, scratch_tmp_root, dict(os.environ), scratch_tmp_root / "every.log", 30.0, "cadence_probe")
    every_lines = capsys.readouterr().out.count("cadence_probe progress ")
    print(f"supervised cadence paced_lines={paced_lines} every_lines={every_lines} paced_elapsed_s={paced['elapsed_s']} every_elapsed_s={every['elapsed_s']}", flush=True)
    assert paced["exit_status"] == every["exit_status"] == 0 and paced["poll_s"] == every["poll_s"] == 0.1 and not paced["stalled"]
    assert paced_lines == 1 and every_lines >= 5


def test_normalize_manifest_equalizes_the_v1_arms(v1_arm_roots, scratch_tmp_root):
    """We find the two v1 arm manifests differing only in per-arm paths, ids and the timestamp, and equal after normalization, also through a symlinked arm root."""
    raw, normalized = {}, {}
    for arm in V1_ARMS:
        outputs = base.output_map(_metrics(v1_arm_roots[arm]), require=("manifest", "capture_stream"))
        manifest = json.loads(outputs["manifest"].read_text(encoding="utf-8"))
        raw[arm] = _flatten(manifest)
        doc = base.normalize_manifest(manifest, v1_arm_roots[arm], outputs["run_id"], outputs["capture_stream"].name)
        normalized[arm] = _flatten(doc)
        assert not [text for text in _strings(doc) if v1_arm_roots[arm].as_posix() in text or outputs["run_id"] in text]
        link = scratch_tmp_root / f"linked_{arm}"
        link.symlink_to(v1_arm_roots[arm], target_is_directory=True)
        assert base.normalize_manifest(manifest, link, outputs["run_id"], outputs["capture_stream"].name) == doc
    keys = set(raw["rasterized"]) | set(raw["path_traced"])
    differing = sorted(key for key in keys if raw["rasterized"].get(key) != raw["path_traced"].get(key))
    assert "created_at" in differing and "run_id" in differing and len(differing) > 2, differing
    assert not any(key.startswith(tuple(".".join(path) for path in base.VOLATILE_MANIFEST_KEYS)) for key in normalized["rasterized"])
    assert normalized["rasterized"] == normalized["path_traced"]
    for bad in (None, ""):
        with pytest.raises(ValueError, match="run_id detected"):
            base.normalize_manifest(manifest, v1_arm_roots["path_traced"], bad, outputs["capture_stream"].name)


def test_provenance_maps_and_published_version(case):
    """We find the lock documents by shape and follow the in-tree base's locked JWST scene through them to the current published v2 version."""
    root, expected = case["root"], case["expected"]
    maps = base.provenance_maps(root)
    assert sorted(entry["document"] for entry in maps) == expected["provenance_documents"]
    if not expected["runtime_assets"]:
        return
    assert all(entry["files"] and len(entry["sha256"]) == HEX64 for entry in maps)
    locked = case["profile"]["runtime_assets"]["locked_paths"]
    record = base.published_version(locked["jwst"], maps)
    # snapshot to g3_assets through runtime_assets.json, then to the shared version through asset_lock.json
    assert record["resolution_method"] == base.METHOD_LOCK_CHAIN and len(record["chain"]) == len(maps), record
    assert [hop["document"] for hop in record["chain"]] == expected["provenance_documents"][::-1] and record["resolution_note"]
    assert record["version_path"] == PUBLISHED_JWST_VERSION
    # the lock stays pinned to v2 while Digital Twin may move its current pointer, so we compare with the pointer as it stands rather than require v2 to be current
    pointer = Path(PUBLISHED_JWST_VERSION).parent.parent / base.CURRENT_POINTER
    assert record["current_version_path"] == os.path.realpath(pointer)
    assert record["resolved_is_current"] is (os.path.realpath(pointer) == os.path.realpath(record["version_path"]))
    assert record["manifest_sha256"].startswith(PUBLISHED_JWST_MANIFEST_PREFIX)
    assert record["manifest_sha256"] == hashlib.sha256(Path(record["manifest_path"]).read_bytes()).hexdigest()
    starmap = base.published_version(locked["starmap"], maps)
    assert starmap["resolution_method"] == base.METHOD_UNRESOLVED and starmap["version_path"] == "" and starmap["resolution_note"]
    # every external entry of a lock document keeps its own sha256 beside its path
    assert all(sorted(entry["external_sha256"]) == entry["external_files"] for entry in maps)
    assert any(entry["external_sha256"] for entry in maps)
    # the jwst_eval mode's published root is read in place: no lock hop, its own version folder and manifest, held to the base's pin
    pins = case["profile"]["runtime_assets"]["published"]["entries"]
    for name, pin in pins.items():
        direct = base.published_version(locked[name], maps)
        assert direct["resolution_method"] == base.METHOD_LOCK_CHAIN and direct["chain"] == [], direct
        assert direct["version_path"] == pin["version"] and direct["manifest_sha256"] == pin["manifest_sha256"], (direct, pin)
        assert Path(locked[name]) == Path(pin["path"]) and Path(pin["path"]).parent == Path(pin["version"])


def test_launcher_args_and_manifest_fields(v1_arm_roots, probe_arm_roots):
    """We strip the interpreter head from a real argv, refuse a bare module name and read named manifest fields that one base writes and the other lacks."""
    doc = json.loads((v1_arm_roots["rasterized"] / "launcher.argv.json").read_text(encoding="utf-8"))
    arguments = base.launcher_args(doc["argv"])
    assert arguments[0].startswith("--") and base.LAUNCHER_MODULE not in arguments
    assert base.launcher_args(arguments) == arguments
    with pytest.raises(ValueError, match="without a preceding -m"):
        base.launcher_args([doc["argv"][0], base.LAUNCHER_MODULE, *arguments])
    v11 = json.loads(base.output_map(_metrics(probe_arm_roots["livestream"]))["manifest"].read_text(encoding="utf-8"))
    v1 = json.loads(base.output_map(_metrics(v1_arm_roots["rasterized"]))["manifest"].read_text(encoding="utf-8"))
    assert base.manifest_field(v11, "simulation_device") == "cuda:0" and base.manifest_field(v1, "simulation_device") is None
    assert base.manifest_field(v11, "stream") is True and base.manifest_field(v11, "capture_enabled") is True
    assert base.manifest_field(v11, "manual_controls") is not None and base.manifest_field(v1, "manual_controls") is None
    with pytest.raises(KeyError, match="not one of"):
        base.manifest_field(v11, "no_such_field")


# the 8000-step gate flight jwst-050 of qualification ebe2849 (/data/groups/autonomous/runs/qualify/ebe2849): its time to the coverage target and its duration, the row a stop at the target ends on
JWST_050_TIME_S = "594.0000088512897"
JWST_050_DURATION_S = "800.000011920929"
JWST_050_STOP_STEP = "5940"


def _episode_row(episode, reason, steps, duration, reached) -> dict:
    """We write one episodes.csv row in the columns the stop rule reads, as the recorder writes them."""
    return {"episode_id": episode, "termination_reason": reason, "steps": steps, "duration_s": duration, "time_to_coverage_target_s": reached}


def test_the_stop_dimension_is_one_non_render_dimension_at_neutral_off():
    """We hold the stop to one top-level run-config dimension, neutral off and outside the render digest, ending on the termination name the in-tree base defines, with the episode columns it reads in the in-tree recorder."""
    assert base.DIMENSION_PATHS[base.STOP_DIMENSION_KEY] == base.STOP_DIMENSION_KEY == "stop_on_coverage_target"
    assert base.DIMENSION_NEUTRAL[base.STOP_DIMENSION_KEY] is False and base.DIMENSION_KEYS[-1] == base.STOP_DIMENSION_KEY
    assert base.STOP_DIMENSION_KEY not in base.RENDER_DIMENSION_KEYS and base.STOP_DIMENSION_KEY not in base.CONDITION_KEYS
    in_tree = base.HARNESS_SRC / base.IN_TREE_BASE_NAME
    definitions = (in_tree / "autonomous" / "environment" / "definitions.py").read_text(encoding="utf-8")
    assert re.search(rf'TerminationCode\.MISSION_SUCCESS:\s*"{base.STOP_END_REASON}"', definitions), "the in-tree base no longer names MISSION_SUCCESS mission_success"
    recorder = (in_tree / "autonomous" / "evaluation" / "recorder.py").read_text(encoding="utf-8")
    groups = recorder[recorder.index("EPISODE_CSV_GROUPS = ("):recorder.index("EPISODE_CSV_COLUMNS")]
    assert all(f'"{column}"' in groups for column in base.STOP_EPISODE_ROLES), sorted(column for column in base.STOP_EPISODE_ROLES if f'"{column}"' not in groups)


def test_stop_on_target_reads_only_a_planned_true():
    """We read the stop as on only when the plan's dimensions record pins the value True; a plan built before the dimension, a missing record and any other value fly the whole budget."""
    defaults = {key: {"offered": True, "value": neutral} for key, _path, neutral in base.CONFIG_DIMENSIONS}
    neutral, problems = base.resolve_dimensions(defaults, [], "test")
    asked, asked_problems = base.resolve_dimensions(defaults, [["stop_on_coverage_target", True]], "test")
    assert problems == asked_problems == {} and asked["non_neutral"] == [base.STOP_DIMENSION_KEY]
    assert base.stop_on_target(asked) is True and base.stop_on_target(neutral) is False
    predated = {"items": {key: entry for key, entry in asked["items"].items() if key != base.STOP_DIMENSION_KEY}, "non_neutral": []}
    assert base.stop_on_target(predated) is False and base.stop_on_target(None) is False and base.stop_on_target({}) is False
    texted = {"items": {base.STOP_DIMENSION_KEY: {**asked["items"][base.STOP_DIMENSION_KEY], "value": "true"}}}
    assert base.stop_on_target(texted) is False


def test_flown_steps_holds_each_episode_to_the_stop_rule(capsys):
    """We give every episode row of a plan with the stop off its whole budget and name a mission_success end as a departure; with the stop on, a mission_success end inside the budget with a finite time no later than its duration flies its own steps, any other end is held to max_steps, and a row that breaks the rule is named and held to max_steps."""
    timeout = _episode_row("1", "timeout", "8000", JWST_050_DURATION_S, JWST_050_TIME_S)
    stopped = _episode_row("2", base.STOP_END_REASON, JWST_050_STOP_STEP, JWST_050_TIME_S, JWST_050_TIME_S)
    keepout = _episode_row("3", "keepout_violation", "4000", "400.0000059604645", "nan")
    flown, problems = base.flown_steps([timeout, stopped, keepout], 8000, True)
    assert flown == {1: 8000, 2: 5940, 3: 8000} and problems == []
    assert "flown_steps stop_on=True max_steps=8000 episodes=3 stopped={2: 5940} problems=0" in capsys.readouterr().out
    off, off_problems = base.flown_steps([timeout, stopped], 8000, False)
    assert off == {1: 8000, 2: 8000} and off_problems == ["episode 2 ended mission_success at steps '5940' although the plan pins stop_on_coverage_target off, so the base stopped a flight the plan asked to fly its whole 8000 steps"]
    for row, fragment in (
        (_episode_row("2", base.STOP_END_REASON, "8000", JWST_050_DURATION_S, JWST_050_DURATION_S), "at steps 8000, expected 1 .. 7999: a target reached on the last step of the budget ends as timeout"),
        (_episode_row("2", base.STOP_END_REASON, "0", "0.0", "0.0"), "at steps 0, expected 1 .. 7999"),
        (_episode_row("2", base.STOP_END_REASON, JWST_050_STOP_STEP, JWST_050_TIME_S, "nan"), "with time_to_coverage_target_s 'nan' and duration_s '594.0000088512897', expected a finite time no later than the duration"),
        (_episode_row("2", base.STOP_END_REASON, JWST_050_STOP_STEP, "590.0", JWST_050_TIME_S), "expected a finite time no later than the duration"),
        (_episode_row("2", base.STOP_END_REASON, "5940.5", JWST_050_TIME_S, JWST_050_TIME_S), "with steps '5940.5', expected an integer"),
        (_episode_row("x", base.STOP_END_REASON, JWST_050_STOP_STEP, JWST_050_TIME_S, JWST_050_TIME_S), "episode row with episode_id 'x', expected an integer"),
    ):
        flown, problems = base.flown_steps([timeout, row], 8000, True)
        assert len(problems) == 1 and fragment in problems[0], (fragment, problems)
        assert flown.get(2, 8000) == 8000 and flown[1] == 8000
    repeated, problems = base.flown_steps([stopped, stopped], 8000, True)
    assert repeated == {2: 5940} and problems == ["episode 2 has more than one episode row"]
    assert base.flown_steps([], 8000, True) == ({}, []) and base.flown_steps(None, 8000, False) == ({}, [])
