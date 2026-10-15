"""We test the atomic writers, the CSV rules, the sha256 manifest and the package README against temporary directories."""

from __future__ import annotations

import csv
import getpass
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

import pytest

from r2p_harness import base, export, identity, pairs, schema

SCENARIO_KNOBS = [
    "R2P_SCENE_SOURCE", "R2P_GROUP1_SCENE_MODE", "R2P_CONTROLLER", "R2P_CHECKPOINT", "R2P_EPISODES", "R2P_MAX_STEPS",
    "R2P_ABORT_EVERY", "R2P_ABORT_TRIGGER_STEP", "R2P_DISPLAY_SPEED", "R2P_CAPTURE_EVERY", "R2P_RESOLUTION", "R2P_PT_SPP",
    "R2P_SAVE_MODE", "R2P_KEEP_EPISODES", "R2P_DEVICE", "R2P_RUN_ROOT", "JWST_PROJECT_SEED", "R2P_SEED_MAX", "R2P_CONFIG_SET",
    # the survey pin and the condition flags of version 1.2
    "R2P_SURVEY_MODE", "R2P_OBSERVATION_DELAY_STEPS", "R2P_COMMAND_DELAY_STEPS", "R2P_RELATIVE_MOTION", "R2P_CW_MEAN_MOTION_RADPS", "R2P_CW_ORBIT_PERIOD_S", "R2P_PUBLISHED_THRUSTERS",
]
# a scratch-shaped attempt root that build_plan accepts without creating anything on disk
ATTEMPT = Path(f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/r2p_20261004T000000Z_deadbeef")
# the storage guard probe behind the plan base block runs only in a real folder under the member's scratch
SCRATCH_TEST_BASE = ATTEMPT.parent / "_pytest"
PROFILE_FILE = "base_profile.json"


@pytest.fixture(autouse=True)
def clean_knobs(monkeypatch):
    """We clear every scenario knob so the plan used by the README test comes from the documented defaults."""
    for name in SCENARIO_KNOBS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def plan_block(base_root) -> dict:
    """We compose the plan base block once from the real base: tree digest, profile, storage guard verdict and git record."""
    with pytest.MonkeyPatch.context() as mp:
        for name in SCENARIO_KNOBS:
            mp.delenv(name, raising=False)
        settings = pairs.scenario_settings()
    scratch = SCRATCH_TEST_BASE / f"export_{uuid.uuid4().hex[:8]}"
    scratch.mkdir(parents=True)
    try:
        storage = base.run_probe(base_root, "storage", {"scratch": scratch.as_posix(), "save_mode": settings["save_mode"], "keep_episodes": settings["keep_episodes"]})
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return pairs.base_block(base_root, base.tree_digest(base_root), base.run_probe(base_root, "profile"), storage, identity.git_identity(base_root.path), PROFILE_FILE)


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    """We read a CSV header and its rows as dicts of strings."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames), rows


def test_write_csv_orders_columns_fills_missing_and_renders_booleans(tmp_path):
    # the header follows the given column order, missing keys become empty strings, booleans become true or false
    path = tmp_path / "sub" / "t.csv"
    rows = [
        {"b": True, "a": "x", "c": 3},
        {"a": "y", "c": None},
        {"a": "z", "b": False, "c": 1.5},
    ]
    written = export.write_csv(path, rows, ["a", "b", "c"])
    assert written == path and path.is_file()
    header, read = _read_csv(path)
    assert header == ["a", "b", "c"]
    assert read == [
        {"a": "x", "b": "true", "c": "3"},
        {"a": "y", "b": "", "c": ""},
        {"a": "z", "b": "false", "c": "1.5"},
    ]
    assert not list(path.parent.glob(".t.csv.*.tmp"))
    assert path.read_text(encoding="utf-8").endswith("\n") and "\r\n" not in path.read_text(encoding="utf-8")


def test_write_csv_refuses_unknown_key_and_bad_columns(tmp_path):
    # a key outside the columns is refused by name before any file is written
    path = tmp_path / "t.csv"
    with pytest.raises(ValueError, match=r"keys outside the columns: \['zzz'\]"):
        export.write_csv(path, [{"a": 1, "zzz": 2}], ["a", "b"])
    assert not path.exists()
    with pytest.raises(ValueError, match="non-empty and unique"):
        export.write_csv(path, [], ["a", "a"])
    with pytest.raises(ValueError, match="must be a dict"):
        export.write_csv(path, [["a"]], ["a"])
    with pytest.raises(ValueError, match="must be a list"):
        export.write_csv(path, {"a": 1}, ["a"])


def test_write_csv_encodes_containers_as_canonical_json(tmp_path):
    # list and dict cells become compact sorted JSON so a reader can parse them back
    path = tmp_path / "t.csv"
    export.write_csv(path, [{"a": ["x", "y"], "b": {"k": 1, "a": 2}}], ["a", "b"])
    _, rows = _read_csv(path)
    assert json.loads(rows[0]["a"]) == ["x", "y"]
    assert rows[0]["b"] == '{"a":2,"k":1}'


def test_atomic_write_json_sorted_indent_and_replace(tmp_path):
    # the JSON is indented by two with sorted keys, ends with a newline, and overwriting leaves no temporary file
    path = tmp_path / "d.json"
    export.atomic_write_json(path, {"b": 1, "a": {"z": True, "y": None}})
    text = path.read_text(encoding="utf-8")
    assert text == '{\n  "a": {\n    "y": null,\n    "z": true\n  },\n  "b": 1\n}\n'
    export.atomic_write_json(path, {"only": 2})
    assert json.loads(path.read_text(encoding="utf-8")) == {"only": 2}
    assert not list(tmp_path.glob(".d.json.*.tmp"))
    with pytest.raises(ValueError, match="not JSON serializable"):
        export.atomic_write_json(tmp_path / "bad.json", {"p": Path("/x")})
    assert not (tmp_path / "bad.json").exists()


def test_atomic_write_text_and_forbidden_targets(tmp_path):
    # text round-trips byte for byte and a forbidden tree is refused before any write
    path = tmp_path / "n" / "t.txt"
    export.atomic_write_text(path, "hello\nworld\n")
    assert path.read_text(encoding="utf-8") == "hello\nworld\n"
    with pytest.raises(ValueError, match="refuses"):
        export.atomic_write_text(Path("/data/shared/agent_logs/never.txt"), "x")
    with pytest.raises(ValueError, match="refuses"):
        export.atomic_write_json(Path("/data/groups/autonomous/records/never.json"), {})
    with pytest.raises(ValueError, match="expected str"):
        export.atomic_write_text(tmp_path / "t2.txt", b"bytes")


def test_write_manifest_lists_every_file_with_sha256_and_excludes_itself(tmp_path):
    # every file under exports, nested ones included, appears once with its sha256 and byte count, sorted by path
    exports = tmp_path / "exports"
    (exports / "nested").mkdir(parents=True)
    contents = {"b.csv": b"x,y\n1,2\n", "a.json": b'{"k": 1}\n', "nested/deep.txt": b"deep" * 1000, ".hidden": b"h"}
    for relative, data in contents.items():
        (exports / relative).write_bytes(data)
    manifest = export.write_manifest(exports)
    assert manifest == exports / "MANIFEST.sha256.csv"
    header, rows = _read_csv(manifest)
    assert header == ["relative_path", "sha256", "bytes"]
    assert [row["relative_path"] for row in rows] == sorted(contents)
    for row in rows:
        data = contents[row["relative_path"]]
        assert row["sha256"] == hashlib.sha256(data).hexdigest()
        assert int(row["bytes"]) == len(data)
    assert "MANIFEST.sha256.csv" not in {row["relative_path"] for row in rows}
    again = export.write_manifest(exports)
    assert _read_csv(again)[1] == rows


def test_write_manifest_refuses_empty_dir_stray_tmp_and_missing_dir(tmp_path):
    # an empty exports directory, a stray temporary file and a missing directory are refused loudly
    exports = tmp_path / "exports"
    exports.mkdir()
    with pytest.raises(ValueError, match="no files under"):
        export.write_manifest(exports)
    (exports / "ok.txt").write_text("ok", encoding="utf-8")
    (exports / ".ok.txt.abc.tmp").write_text("partial", encoding="utf-8")
    with pytest.raises(ValueError, match="stray temporary file"):
        export.write_manifest(exports)
    with pytest.raises(FileNotFoundError):
        export.write_manifest(tmp_path / "absent")


@pytest.mark.parametrize("umask_bits, expected_mode", [(0o002, 0o664), (0o022, 0o644), (0o077, 0o600)])
def test_atomic_writers_honor_the_umask(tmp_path, umask_bits, expected_mode):
    # every writer creates its file under the process umask, so a package under the team run folder (umask 002) is group-readable instead of owner-only
    previous = os.umask(umask_bits)
    try:
        text = export.atomic_write_text(tmp_path / "t.txt", "x\n")
        doc = export.atomic_write_json(tmp_path / "d.json", {"k": 1})
        table = export.write_csv(tmp_path / "t.csv", [{"a": 1}], ["a"])
    finally:
        os.umask(previous)
    for path in (text, doc, table):
        assert path.stat().st_mode & 0o777 == expected_mode, (path, oct(path.stat().st_mode & 0o777))
    assert not list(tmp_path.glob(".*.tmp"))


def test_sha256_file_matches_hashlib(tmp_path):
    # the file digest equals hashlib over the same bytes
    path = tmp_path / "blob.bin"
    data = bytes(range(256)) * 4097
    path.write_bytes(data)
    assert export.sha256_file(path) == hashlib.sha256(data).hexdigest()


def test_write_package_readme_reads_numbers_from_plan_and_report(tmp_path, plan_block):
    # the README names attempt, scenario, pair count, modes, commits, validation overall and files, and lists every export
    plan = pairs.build_plan("jwst_nominal", 2, "scripted", ATTEMPT, {}, plan_block)
    attempt = tmp_path / "attempt"
    exports = attempt / "exports"
    exports.mkdir(parents=True)
    export.atomic_write_json(attempt / "identity.json", {
        "base_identity": {"commit": "0b4135aa1a75bd9540bc547c014ce988bd220ee8", "branch": "main", "dirty": True, "status_porcelain": " M x"},
        "harness_identity": {"commit": "abcdef0123456789", "branch": "jwei/g3-08", "dirty": False, "status_porcelain": ""},
    })
    export.write_csv(exports / "step_records.csv", [{"pair_id": plan["pairs"][0]["pair_id"], "arm": "rasterized", "mode": "closed_loop_null"}], ["pair_id", "arm", "mode"])
    export.write_csv(exports / "frame_records.csv", [{"pair_id": plan["pairs"][0]["pair_id"], "arm": "rasterized", "mode": "replay"}], ["pair_id", "arm", "mode"])
    export.write_csv(exports / "seed_records.csv", [{"pair_id": plan["pairs"][0]["pair_id"], "stream": "faults"}], ["pair_id", "stream"])
    validation = {
        "attempt_id": plan["attempt_id"],
        "schema_version": schema.SCHEMA_VERSION,
        "checks": [
            {"name": "schema_valid", "status": "pass", "details": "8 tables validated", "evidence": []},
            {"name": "truth_firewall", "status": "not_applicable", "details": "declared oracle track: state-only policy", "evidence": []},
        ],
        "overall": "pass",
    }
    readme = export.write_package_readme(exports, plan, validation)
    text = readme.read_text(encoding="utf-8")
    assert readme == exports / "README.md"
    assert text.startswith(f"# R2P Attempt {plan['attempt_id']}\n")
    assert "## Contents" in text and "## Attempt" in text and "## Provenance" in text and "## Validation" in text and "## Files" in text
    assert f"`{plan['scenario_id']}`" in text and plan["scenario_digest"] in text
    assert "2 pair(s) and 4 arm run(s)" in text
    assert "`closed_loop_null`, `replay`" in text
    assert "0b4135aa1a75bd9540bc547c014ce988bd220ee8" in text and "dirty: true" in text
    assert "abcdef0123456789" in text and "dirty: false" in text
    assert "**Overall:** pass over 2 check(s)" in text
    assert "**schema_valid:** pass. 8 tables validated" in text
    assert "**truth_firewall:** not_applicable." in text
    for name in ("frame_records.csv", "seed_records.csv", "step_records.csv"):
        assert f"- `{name}`" in text
    assert "`MANIFEST.sha256.csv` lists" in text
    assert "\t" not in text and "\u2014" not in text
    assert "We produced this package" in text
    # the package can be published, so it names neither the attempt root nor any private tree, and the identity source is the file beside exports/
    assert plan["attempt_root"] not in text and attempt.as_posix() not in text and tmp_path.as_posix() not in text
    assert f"/home/{getpass.getuser()}" not in text and f"/data/scratch/{getpass.getuser()}" not in text
    assert "**Identity source:** `identity.json` in the attempt root beside `exports/` (present)." in text


def test_write_package_readme_without_identity_names_unavailable(tmp_path, plan_block):
    # with no identity.json beside the exports the commits read unavailable rather than an invented value, and the plan mode is the only mode
    plan = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, plan_block)
    exports = tmp_path / "attempt" / "exports"
    exports.mkdir(parents=True)
    validation = {"attempt_id": plan["attempt_id"], "schema_version": schema.SCHEMA_VERSION, "checks": [], "overall": "fail"}
    text = export.write_package_readme(exports, plan, validation).read_text(encoding="utf-8")
    assert "**Base code commit:** `unavailable`; dirty: unavailable." in text
    assert "**Identity source:** `identity.json` in the attempt root beside `exports/` (absent at README time)." in text
    assert tmp_path.as_posix() not in text
    assert "**Modes exported:** `closed_loop_null`." in text
    assert "**Overall:** fail over 0 check(s)" in text
    with pytest.raises(ValueError, match="validation report lacks 'overall'"):
        export.write_package_readme(exports, plan, {"checks": []})
    with pytest.raises(ValueError, match="plan lacks 'pairs'"):
        export.write_package_readme(exports, {k: v for k, v in plan.items() if k != "pairs"}, validation)
