"""We test the step, hash, explanation, field group and frame divergence functions against the real probe runs and harness attempts on disk, skipping every test whose real artifact is absent."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from r2p_harness import divergence, records, schema

PAIR = "0123456789abcdef"
ARM = "rasterized"
R2_SETTINGS = {"resolution_w": 2464, "resolution_h": 2056, "pt_spp": 128}
# agent3.md (determinism) section 1 verified: four same-configuration group1 runs hash to one value over their data rows
GROUP1_DATA_SHA = "d9cd3e19ed31222678210a2b5dbfeb0a557afbcef8925fc03e9d9d58613fdf7f"
# agent3.md section 6 cites the prefix 9f56e0e835213f63 for the latest-code run; the full value was computed on this file with tail -n +2 and sha256sum
R2_DATA_SHA = "9f56e0e835213f637ce4d58fdd5703bd8d84bd1f518eca47226b667dc98f82eb"
# agent3.md section 2.1 verified: the simple-scene versus group1-scene pair over 300 rows and 72 columns
DIFFERENT_SCENE_FIRST_COLUMNS = {
    "standoff_error_m", "camera_pointing_error_deg", "camera_aligned",
    "commanded_torque_x_normalized", "commanded_torque_y_normalized", "commanded_torque_z_normalized", "commanded_force_y_normalized",
}
DIFFERENT_SCENE_COLUMN_COUNT = 38
DIFFERENT_SCENE_STEPS = 300
STANDOFF_MAX_DIFF = 2.39528
POINTING_MAX_DIFF = 5.32675
REPORTED_DIFF_TOLERANCE = 1e-4
FIRST_STEP_BY_COLUMN = {"standoff_error_m": 1, "quaternion_y": 2, "quaternion_w": 3, "linear_velocity_x_mps": 4, "position_x_m": 181, "phase": 272}
# agent3.md section 2.1: at a tolerance above every numeric difference only the two text columns still differ
TEXT_ONLY_TOLERANCE = 10.0
TEXT_DIFFERING_COLUMNS = {"camera_aligned", "phase"}
# RGB-only means of the latest run's step 0 images, measured earlier on these exact files (tests/test_records.py)
R2_STEP0_MEAN_RT = 29.6
R2_STEP0_MEAN_PT = 33.2
MEAN_TOLERANCE = 0.5
needs_shell_hash = pytest.mark.skipif(shutil.which("sha256sum") is None or shutil.which("tail") is None, reason="tail or sha256sum not on PATH")
# the v1 proof arms (old base, job 10451) and the v1.1 probe routes (new base, jobs 11103 and 11109) come from the shared conftest fixtures
V11_LIVESTREAM, V11_HEADLESS = "livestream", "headless_cameras"
V6_TELEMETRY_SCHEMA = "jwst-telemetry-v6"
V11_TELEMETRY_SCHEMA = "jwst-telemetry-v11"
V6_COLUMN_COUNT = 72
V11_COLUMN_COUNT = 86
# the v1 rule lives in these module names; the v1 proof's own commit supplies their values
V1_RULE_NAMES = ("OBSERVATION_PREFIXES", "TIMING_COLUMNS", "ACTION_PREFIXES", "classify_column")
REGION_COVERAGE_SUFFIX = "_coverage_fraction"
# v11 additions the plan keeps in other: control ownership, manual recovery and safety (N recorder.py:91-92,108-112)
V11_OTHER_ADDITIONS = (
    "control_mode", "manual_assisted", "manual_steps", "automatic_steps",
    "recovery_state", "recovery_id", "recovery_event", "recovery_failure",
    "collision_detected", "collision_monitor_available", "safety_failed",
)


@pytest.fixture(autouse=True)
def clean_knobs(monkeypatch):
    """We clear the divergence and image knobs so every test starts from the documented defaults."""
    for name in ("R2P_DIVERGENCE_TOLERANCE", "R2P_IMAGE_STATS", "R2P_SATURATION_LEVEL"):
        monkeypatch.delenv(name, raising=False)


def _telemetry(run_root: Path) -> Path:
    """We name the flat-layout telemetry of a probe run and skip when it is absent."""
    path = run_root / "metrics" / "telemetry.csv"
    if not path.is_file():
        pytest.skip(f"real telemetry absent: {path}")
    return path


def _shell_data_sha(path: Path) -> str:
    """We compute the data-row digest with tail and sha256sum so the test shares no code with the module."""
    out = subprocess.run(f"tail -n +2 {path.as_posix()} | sha256sum", shell=True, capture_output=True, text=True, check=True).stdout
    return out.split()[0]


def _arm_telemetry(arm_root: Path) -> tuple[Path, dict]:
    """We find the one telemetry file of a real harness arm root with its run manifest."""
    found = sorted(arm_root.glob("run/*/metrics/telemetry.csv"))
    assert len(found) == 1, f"expected one telemetry under {arm_root}, detected {[path.as_posix() for path in found]}"
    manifest = json.loads((found[0].parent / "manifest.json").read_text(encoding="utf-8"))
    return found[0], manifest


def _header(path: Path) -> list[str]:
    """We return the launcher header of a real telemetry file in column order."""
    return list(records.read_csv_rows(path)[0])


def _v1_classifier(v1_arm_root: Path):
    """We rebuild classify_column exactly as the v1 proof ran it, from the harness commit its identity recorded or, when that commit lives only in another forge, from any commit of this clone whose module bytes hash to the digest the identity recorded."""
    # arm root is <attempt>/pairs/<pair_id>/<arm>, and identity.json sits at the attempt root
    identity_path = v1_arm_root.parents[2] / "identity.json"
    if not identity_path.is_file():
        pytest.skip(f"real v1 identity absent: {identity_path}")
    if shutil.which("git") is None:
        pytest.skip("git not on PATH")
    module = Path(divergence.__file__).resolve()
    harness = json.loads(identity_path.read_text(encoding="utf-8"))["harness_identity"]
    commit, recorded = harness["commit"], harness["module_sha256"][module.name]
    top = subprocess.run(["git", "-C", module.parent.as_posix(), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if top.returncode != 0:
        pytest.skip(f"harness source is not in a git clone: {top.stderr.strip()}")
    relative = module.relative_to(Path(top.stdout.strip()).resolve()).as_posix()
    shown = subprocess.run(["git", "-C", top.stdout.strip(), "show", f"{commit}:{relative}"], capture_output=True)
    if shown.returncode != 0:
        # the recorded commit names the forge v1 ran from; the same bytes reached this clone under another commit, found by the digest the v1 identity recorded
        listed = subprocess.run(["git", "-C", top.stdout.strip(), "log", "--all", "--format=%H", "--", relative], capture_output=True, text=True)
        candidates = listed.stdout.split()
        print(f"v1 harness commit {commit} absent from this clone; searching {len(candidates)} commits that touch {relative} for sha256 {recorded}", flush=True)
        for candidate in candidates:
            blob = subprocess.run(["git", "-C", top.stdout.strip(), "show", f"{candidate}:{relative}"], capture_output=True)
            if blob.returncode == 0 and hashlib.sha256(blob.stdout).hexdigest() == recorded:
                shown, commit = blob, candidate
                print(f"v1 harness source found at commit {candidate}: {relative} hashes to the recorded {recorded}", flush=True)
                break
        else:
            pytest.skip(f"v1 harness source absent: neither the recorded commit nor any of the {len(candidates)} commits of this clone that touch {relative} holds a module hashing to the recorded {recorded}")
    digest = hashlib.sha256(shown.stdout).hexdigest()
    assert digest == recorded, f"{commit}:{relative} hashes to {digest} but the v1 identity recorded {recorded}"
    tree = ast.parse(shown.stdout.decode("utf-8"), filename=f"{commit}:{relative}")
    kept = [
        node for node in tree.body
        if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in V1_RULE_NAMES for t in node.targets))
        or (isinstance(node, ast.FunctionDef) and node.name in V1_RULE_NAMES)
    ]
    defined = sorted(node.name if isinstance(node, ast.FunctionDef) else node.targets[0].id for node in kept)
    assert defined == sorted(V1_RULE_NAMES), f"{commit}:{relative} defines {defined}, expected {sorted(V1_RULE_NAMES)}"
    namespace: dict = {}
    exec(compile(ast.Module(body=kept, type_ignores=[]), f"{commit}:{relative}", "exec"), namespace)
    return commit, namespace["classify_column"]


@pytest.fixture
def different_scene_rows(simple_nocapture_run_root, old_group1_run_roots):
    """We read the simple-scene and group1-scene telemetry rows that agent3.md section 2.1 compares."""
    rows_a = records.read_csv_rows(_telemetry(simple_nocapture_run_root))
    rows_b = records.read_csv_rows(_telemetry(old_group1_run_roots[1]))
    return rows_a, rows_b


def test_compare_steps_identical_run_detects_nothing(latest_run_root):
    # a run compared against itself matches every step and every column at zero tolerance
    rows = records.read_csv_rows(_telemetry(latest_run_root))
    result = divergence.compare_steps(rows, rows, 0.0)
    assert result["steps_compared"] == len(rows) == DIFFERENT_SCENE_STEPS
    assert result["divergence_detected"] is False
    assert result["first_divergence_step"] is None and result["first_divergence_episode_id"] is None
    assert result["differing_columns_at_first"] == []
    assert result["differing_column_count"] == 0
    assert result["max_abs_diff_overall"] == 0.0 and result["max_abs_diff_column"] is None
    assert result["explanation"] == divergence.NO_DIVERGENCE_EXPLANATION
    assert result["details"]["first_differing_step_by_column"] == {}
    assert result["details"]["unmatched"] == {"a_only": 0, "b_only": 0, "first_a_only": None, "first_b_only": None}
    assert result["details"]["columns_compared"] == len(rows[0]) - len(divergence.KEY_COLUMNS)


def test_compare_steps_different_scene_pair(different_scene_rows):
    # the simple versus group1 scene pair diverges at step 1 in the mission-contract columns, 38 columns in all
    rows_a, rows_b = different_scene_rows
    result = divergence.compare_steps(rows_a, rows_b, 0.0)
    assert result["steps_compared"] == DIFFERENT_SCENE_STEPS
    assert result["divergence_detected"] is True
    assert result["first_divergence_step"] == 1 and result["first_divergence_episode_id"] == 1
    assert set(result["differing_columns_at_first"]) == DIFFERENT_SCENE_FIRST_COLUMNS
    assert "standoff_error_m" in result["differing_columns_at_first"]
    assert result["differing_column_count"] == DIFFERENT_SCENE_COLUMN_COUNT
    by_column = result["details"]["max_abs_diff_by_column"]
    assert by_column["standoff_error_m"] == pytest.approx(STANDOFF_MAX_DIFF, abs=REPORTED_DIFF_TOLERANCE)
    assert result["max_abs_diff_column"] == "camera_pointing_error_deg"
    assert result["max_abs_diff_overall"] == pytest.approx(POINTING_MAX_DIFF, abs=REPORTED_DIFF_TOLERANCE)
    first_steps = result["details"]["first_differing_step_by_column"]
    for column, step in FIRST_STEP_BY_COLUMN.items():
        assert first_steps[column] == step, column
    assert len(first_steps) == DIFFERENT_SCENE_COLUMN_COUNT
    assert result["details"]["differing_rows_by_column"]["standoff_error_m"] == DIFFERENT_SCENE_STEPS
    assert result["details"]["non_numeric_differing_cells"] > 0
    explanation = result["explanation"]
    assert explanation.startswith("At step 1 ")
    assert "observation fields" in explanation and "action fields" in explanation
    assert "standoff_error_m" in explanation and "timing fields agree" in explanation


def test_compare_steps_tolerance_hides_numeric_differences_but_not_text(different_scene_rows):
    # a tolerance above every numeric gap leaves only the text columns, and the numeric maxima are still measured
    rows_a, rows_b = different_scene_rows
    result = divergence.compare_steps(rows_a, rows_b, TEXT_ONLY_TOLERANCE)
    assert result["divergence_detected"] is True and result["first_divergence_step"] == 1
    assert result["differing_columns_at_first"] == ["camera_aligned"]
    assert result["differing_column_count"] == len(TEXT_DIFFERING_COLUMNS)
    assert set(result["details"]["first_differing_step_by_column"]) == TEXT_DIFFERING_COLUMNS
    assert result["max_abs_diff_overall"] == pytest.approx(POINTING_MAX_DIFF, abs=REPORTED_DIFF_TOLERANCE)
    assert result["tolerance"] == TEXT_ONLY_TOLERANCE
    assert "observation fields camera_aligned" in result["explanation"]
    assert "timing, action fields agree" in result["explanation"]


def test_compare_steps_reports_row_presence_divergence(different_scene_rows):
    # rows present in one arm only are a divergence in row presence, dated at the first such step
    rows_a, _ = different_scene_rows
    truncated = [row for row in rows_a if int(row["step"]) <= 150]
    result = divergence.compare_steps(rows_a, truncated, 0.0)
    assert result["steps_compared"] == 150
    assert result["divergence_detected"] is True
    assert result["first_divergence_step"] == 151
    assert result["differing_columns_at_first"] == [divergence.ROW_PRESENCE_COLUMN]
    assert result["differing_column_count"] == 1
    assert result["details"]["unmatched"]["a_only"] == 150 and result["details"]["unmatched"]["first_a_only"] == [1, 151]
    assert "row presence" in result["explanation"]


def test_compare_steps_refusals(different_scene_rows):
    # empty input, a lost column, disjoint keys, a duplicate key and a bad tolerance are refused by name
    rows_a, rows_b = different_scene_rows
    with pytest.raises(ValueError, match="non-empty list"):
        divergence.compare_steps([], rows_b, 0.0)
    narrowed = [dict(row) for row in rows_b]
    for row in narrowed:
        del row["reward"]
    with pytest.raises(ValueError, match="column sets differ"):
        divergence.compare_steps(rows_a, narrowed, 0.0)
    shifted = [{**row, "episode_id": "2"} for row in rows_b]
    with pytest.raises(ValueError, match="no shared"):
        divergence.compare_steps(rows_a, shifted, 0.0)
    with pytest.raises(ValueError, match="duplicate"):
        divergence.compare_steps(rows_a, rows_b + [rows_b[0]], 0.0)
    for bad in (-1.0, float("nan"), float("inf"), True, "x"):
        with pytest.raises(ValueError):
            divergence.compare_steps(rows_a, rows_b, bad)


@needs_shell_hash
def test_telemetry_data_sha256_matches_shell_and_same_configuration_repeats(old_group1_run_roots, latest_run_root):
    # the two older same-configuration runs hash to the same data rows, the latest run differs, and the shell agrees
    q1, c4 = (_telemetry(root) for root in old_group1_run_roots)
    r2 = _telemetry(latest_run_root)
    assert divergence.telemetry_data_sha256(q1) == GROUP1_DATA_SHA
    assert divergence.telemetry_data_sha256(c4) == GROUP1_DATA_SHA
    assert divergence.telemetry_data_sha256(r2) == R2_DATA_SHA
    assert R2_DATA_SHA != GROUP1_DATA_SHA
    assert _shell_data_sha(q1) == GROUP1_DATA_SHA and _shell_data_sha(r2) == R2_DATA_SHA
    # the two same-configuration repeats are identical over the whole file, header included, so the data digest is a strict subset of that fact
    assert q1.read_bytes() == c4.read_bytes()
    assert q1.read_bytes().split(b"\n", 1)[0] == r2.read_bytes().split(b"\n", 1)[0]


def test_telemetry_data_sha256_refusals(tmp_path):
    # a missing file, an empty file and a header-only file are refused instead of hashed to a meaningless value
    with pytest.raises(FileNotFoundError):
        divergence.telemetry_data_sha256(tmp_path / "absent.csv")
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="no header line terminator"):
        divergence.telemetry_data_sha256(empty)
    header_only = tmp_path / "header.csv"
    header_only.write_text("episode_id,step\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header only"):
        divergence.telemetry_data_sha256(header_only)


def test_classify_column_groups():
    # timing wins over prefixes, actions cover commanded and applied, observations cover the state and view columns
    assert divergence.classify_column("step") == "timing" and divergence.classify_column("dt_s") == "timing"
    assert divergence.classify_column("commanded_force_x_normalized") == "action"
    assert divergence.classify_column("applied_torque_z_normalized") == "action"
    for column in ("position_x_m", "quaternion_w", "linear_velocity_y_mps", "angular_velocity_z_radps", "range_m", "standoff_error_m", "coverage_fraction", "new_coverage", "camera_pointing_error_deg", "camera_aligned"):
        assert divergence.classify_column(column) == "observation", column
    assert divergence.classify_column("reward") == "other" and divergence.classify_column("phase") == "other"


def test_classify_column_region_coverage_suffix():
    # per-region coverage columns are observations by suffix, the whole-target coverage columns keep their prefix answer, and the operator and safety additions stay other
    for column in ("mirror_coverage_fraction", "sunshield_coverage_fraction", "unique_coverage_fraction", "coverage_fraction"):
        assert divergence.classify_column(column) == "observation", column
    for column in V11_OTHER_ADDITIONS + ("inspection_target",):
        assert divergence.classify_column(column) == "other", column
    assert divergence.classify_column("sim_time_s") == "timing"
    assert divergence.OBSERVATION_SUFFIXES == (REGION_COVERAGE_SUFFIX,)


def test_classify_column_keeps_v1_group_for_every_v6_name(v1_arm_roots):
    # every column of the real v6 header the v1 proof wrote keeps the group that the v1 proof's own classify_column gave it
    telemetry, manifest = _arm_telemetry(v1_arm_roots[ARM])
    assert manifest["telemetry_schema"] == V6_TELEMETRY_SCHEMA
    header = _header(telemetry)
    assert len(header) == len(set(header)) == V6_COLUMN_COUNT
    commit, v1_classify = _v1_classifier(v1_arm_roots[ARM])
    v1_groups = {column: v1_classify(column) for column in header}
    changed = {column: (group, divergence.classify_column(column)) for column, group in v1_groups.items() if divergence.classify_column(column) != group}
    assert changed == {}, f"v6 columns changed group since harness commit {commit}: {changed}"
    assert set(v1_groups.values()) == set(divergence.FIELD_GROUPS)
    # the suffix rule is the whole change: the v1 rule left region coverage in other
    assert v1_classify("mirror_coverage_fraction") == "other" and divergence.classify_column("mirror_coverage_fraction") == "observation"


def test_classify_column_v11_additions(v1_arm_roots, probe_arm_roots):
    # the real v11 header keeps every v6 column in order; of its additions only region coverage is observation, and control ownership, recovery and safety stay other
    v6_path, _ = _arm_telemetry(v1_arm_roots[ARM])
    v11_path, manifest = _arm_telemetry(probe_arm_roots[V11_LIVESTREAM])
    assert manifest["telemetry_schema"] == V11_TELEMETRY_SCHEMA
    v6, v11 = _header(v6_path), _header(v11_path)
    assert len(v11) == len(set(v11)) == V11_COLUMN_COUNT
    assert [column for column in v11 if column in v6] == v6
    added = [column for column in v11 if column not in v6]
    assert len(added) == V11_COLUMN_COUNT - V6_COLUMN_COUNT
    groups = {column: divergence.classify_column(column) for column in added}
    observed = sorted(column for column, group in groups.items() if group == "observation")
    assert observed and observed == sorted(column for column in added if column.endswith(REGION_COVERAGE_SUFFIX))
    assert "mirror_coverage_fraction" in observed
    assert set(groups.values()) == {"observation", "other"}
    assert set(V11_OTHER_ADDITIONS) <= set(added)
    for column in V11_OTHER_ADDITIONS:
        assert groups[column] == "other", column


def test_compare_steps_real_v11_routes_and_region_coverage_explanation(probe_arm_roots):
    # the livestream and headless routes of one new-base pair agree over all v11 columns, and a changed region coverage or control ownership cell is explained in its group
    live_path, _ = _arm_telemetry(probe_arm_roots[V11_LIVESTREAM])
    head_path, _ = _arm_telemetry(probe_arm_roots[V11_HEADLESS])
    live, head = records.read_csv_rows(live_path), records.read_csv_rows(head_path)
    assert divergence.telemetry_data_sha256(live_path) == divergence.telemetry_data_sha256(head_path)
    same = divergence.compare_steps(live, head, 0.0)
    assert same["divergence_detected"] is False and same["steps_compared"] == len(live) == len(head)
    assert same["details"]["columns_compared"] == V11_COLUMN_COUNT - len(divergence.KEY_COLUMNS)
    assert same["explanation"] == divergence.NO_DIVERGENCE_EXPLANATION
    index = len(head) // 2
    step = int(head[index]["step"])
    coverage = [dict(row) for row in head]
    coverage[index]["mirror_coverage_fraction"] = str(float(coverage[index]["mirror_coverage_fraction"]) + 1.0)
    moved = divergence.compare_steps(live, coverage, 0.0)
    assert moved["first_divergence_step"] == step and moved["differing_columns_at_first"] == ["mirror_coverage_fraction"]
    assert moved["explanation"] == f"At step {step} the arms first differ in observation fields mirror_coverage_fraction; timing, action fields agree."
    ownership = [dict(row) for row in head]
    ownership[index]["control_mode"] = ownership[index]["control_mode"] + "_changed"
    taken = divergence.compare_steps(live, ownership, 0.0)
    assert taken["differing_columns_at_first"] == ["control_mode"] and taken["details"]["non_numeric_differing_cells"] == 1
    assert taken["explanation"] == f"At step {step} the arms first differ in other fields control_mode; observation, timing, action fields agree."


def test_explain_first_divergence(different_scene_rows, latest_run_root):
    # the sentence names the groups and columns that differ at the step, says none when nothing differs, and names row presence
    rows_a, rows_b = different_scene_rows
    assert divergence.explain_first_divergence(rows_a, rows_b, None) == divergence.NO_DIVERGENCE_EXPLANATION
    same = records.read_csv_rows(_telemetry(latest_run_root))
    assert divergence.explain_first_divergence(same, same, 1) == divergence.NO_DIVERGENCE_EXPLANATION
    sentence = divergence.explain_first_divergence(rows_a, rows_b, 1)
    assert sentence.startswith("At step 1 the arms first differ in observation fields ")
    assert " and in action fields " in sentence and sentence.endswith("; timing fields agree.")
    for column in DIFFERENT_SCENE_FIRST_COLUMNS:
        assert column in sentence, column
    later = divergence.explain_first_divergence(rows_a, rows_b, 272)
    assert "other fields phase" in later and "observation fields" in later
    truncated = [row for row in rows_b if int(row["step"]) <= 150]
    presence = divergence.explain_first_divergence(rows_a, truncated, 200)
    assert "exists only in arm a" in presence and "row presence" in presence
    with pytest.raises(ValueError, match="no row has step"):
        divergence.explain_first_divergence(rows_a, truncated, 999)
    with pytest.raises(ValueError):
        divergence.explain_first_divergence(rows_a, rows_b, 1, tolerance=-1.0)


def test_explain_first_divergence_reads_tolerance_knob(different_scene_rows, monkeypatch):
    # with no tolerance argument the knob decides; above every numeric gap only the text column is named
    rows_a, rows_b = different_scene_rows
    monkeypatch.setenv("R2P_DIVERGENCE_TOLERANCE", str(TEXT_ONLY_TOLERANCE))
    sentence = divergence.explain_first_divergence(rows_a, rows_b, 1)
    assert "observation fields camera_aligned" in sentence and "standoff_error_m" not in sentence


def test_divergence_row_from_real_results(different_scene_rows, latest_run_root):
    # a detected and an undetected result each become one schema-valid row in column order
    rows_a, rows_b = different_scene_rows
    sha_a, sha_b = divergence.telemetry_data_sha256(_telemetry(latest_run_root)), GROUP1_DATA_SHA
    detected = divergence.compare_steps(rows_a, rows_b, 0.0)
    row = divergence.divergence_row(PAIR, "closed_loop_null", "rasterized", "path_traced", detected, 0.0, sha_a, sha_b)
    assert list(row) == schema.columns("divergence")
    assert row["divergence_detected"] == "true" and row["first_divergence_step"] == 1
    assert set(row["differing_columns_at_first"].split(divergence.COLUMN_SEPARATOR)) == DIFFERENT_SCENE_FIRST_COLUMNS
    assert row["differing_column_count"] == DIFFERENT_SCENE_COLUMN_COUNT
    assert row["telemetry_sha256_a"] == sha_a and row["telemetry_sha256_b"] == sha_b
    assert row["explanation"] == detected["explanation"]
    same = records.read_csv_rows(_telemetry(latest_run_root))
    clean = divergence.compare_steps(same, same, 0.0)
    quiet = divergence.divergence_row(PAIR, "closed_loop_null", "rasterized", "path_traced", clean, 0.0, sha_a, sha_a)
    assert quiet["divergence_detected"] == "false" and quiet["first_divergence_step"] == "" and quiet["differing_columns_at_first"] == ""
    assert quiet["explanation"] == divergence.NO_DIVERGENCE_EXPLANATION and quiet["max_abs_diff_overall"] == 0.0
    schema.validate_table("divergence", [row])
    with pytest.raises(ValueError, match="16 hex pair_id"):
        divergence.divergence_row("xyz", "closed_loop_null", "rasterized", "path_traced", detected, 0.0, sha_a, sha_b)
    with pytest.raises(ValueError, match="refuses mode"):
        divergence.divergence_row(PAIR, "open_loop", "rasterized", "path_traced", detected, 0.0, sha_a, sha_b)
    with pytest.raises(ValueError, match="arm_a == arm_b"):
        divergence.divergence_row(PAIR, "closed_loop_null", "rasterized", "rasterized", detected, 0.0, sha_a, sha_b)
    with pytest.raises(ValueError, match="64 hex sha_b"):
        divergence.divergence_row(PAIR, "closed_loop_null", "rasterized", "path_traced", detected, 0.0, sha_a, "short")
    with pytest.raises(ValueError, match="tolerance argument"):
        divergence.divergence_row(PAIR, "closed_loop_null", "rasterized", "path_traced", detected, 0.5, sha_a, sha_b)
    with pytest.raises(ValueError, match="explanation is 'none'"):
        divergence.divergence_row(PAIR, "closed_loop_null", "rasterized", "path_traced", detected, 0.0, sha_a, sha_b, explanation=divergence.NO_DIVERGENCE_EXPLANATION)
    with pytest.raises(ValueError, match="no divergence detected but the explanation"):
        divergence.divergence_row(PAIR, "closed_loop_null", "rasterized", "path_traced", clean, 0.0, sha_a, sha_a, explanation="something")


def test_frame_divergence_rows_latest_run(latest_run_root):
    # the three captured steps of the latest run pair their two renderer images into measured, schema-valid rows
    run = records.find_run_dir(latest_run_root)
    frames = records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)
    rows = divergence.frame_divergence_rows(frames, root=latest_run_root)
    assert [row["control_step"] for row in rows] == [0, 100, 200]
    assert all(list(row) == schema.columns("frame_divergence") for row in rows)
    schema.validate_table("frame_divergence", rows)
    by_label = {(r["control_step"], r["renderer_label"]): r for r in frames}
    for row in rows:
        assert row["pair_id"] == PAIR and row["arm"] == ARM and row["episode_id"] == 1
        assert row["rasterized_sha256"] == by_label[(row["control_step"], "rasterized")]["image_sha256"]
        assert row["path_traced_sha256"] == by_label[(row["control_step"], "path_traced")]["image_sha256"]
        assert row["identical_digest"] == "false"
        assert row["mean_abs_pixel_diff"] > 0.0
        assert row["mean_intensity_rasterized"] == pytest.approx(by_label[(row["control_step"], "rasterized")]["mean_intensity"], abs=MEAN_TOLERANCE)
        assert row["mean_intensity_path_traced"] == pytest.approx(by_label[(row["control_step"], "path_traced")]["mean_intensity"], abs=MEAN_TOLERANCE)
    assert rows[0]["mean_intensity_rasterized"] == pytest.approx(R2_STEP0_MEAN_RT, abs=MEAN_TOLERANCE)
    assert rows[0]["mean_intensity_path_traced"] == pytest.approx(R2_STEP0_MEAN_PT, abs=MEAN_TOLERANCE)


def test_frame_divergence_rows_reuse_the_recorded_means_bit_for_bit(latest_run_root, capsys):
    # the frame rows' means are taken as measured, and recomputing them from the decoded RGBA pixels or reading them back as CSV text gives the very same rows
    run = records.find_run_dir(latest_run_root)
    frames = records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)
    capsys.readouterr()
    reused = divergence.frame_divergence_rows(frames, root=latest_run_root)
    assert f"means_reused={2 * len(reused)} " in capsys.readouterr().out
    computed = divergence.frame_divergence_rows([{**row, "mean_intensity": ""} for row in frames], root=latest_run_root)
    assert "means_reused=0 " in capsys.readouterr().out
    from_text = divergence.frame_divergence_rows([{**row, "mean_intensity": str(row["mean_intensity"])} for row in frames], root=latest_run_root)
    assert reused == computed == from_text and len(reused) == 3
    by_label = {(row["control_step"], row["renderer_label"]): row for row in frames}
    assert all(row[f"mean_intensity_{label}"] == by_label[(row["control_step"], label)]["mean_intensity"] for row in computed for label in ("rasterized", "path_traced"))


def test_recorded_mean_is_taken_only_for_rgb_decodes():
    # records measures the first three decoded channels, which equal the RGB conversion only for RGB and RGBA images, and an absent statistic is computed instead
    assert divergence._recorded_mean({"mean_intensity": 12.5}, "RGB") == 12.5
    assert divergence._recorded_mean({"mean_intensity": "12.5"}, "RGBA") == 12.5
    for row, mode in (({"mean_intensity": 12.5}, "L"), ({"mean_intensity": 12.5}, "LA"), ({"mean_intensity": 12.5}, "P"), ({"mean_intensity": ""}, "RGB"), ({}, "RGB"), ({"mean_intensity": None}, "RGB"), ({"mean_intensity": True}, "RGB")):
        assert divergence._recorded_mean(row, mode) is None, (row, mode)


def test_frame_divergence_rows_refusals(latest_run_root):
    # a relative path without a root, a missing renderer row, a tampered digest, a same-mode repeat, a row without its mode and empty input are refused by name
    run = records.find_run_dir(latest_run_root)
    frames = records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)
    with pytest.raises(ValueError, match="needs a root"):
        divergence.frame_divergence_rows(frames)
    with pytest.raises(ValueError, match="lacks renderer rows"):
        divergence.frame_divergence_rows(frames[:-1], root=latest_run_root)
    tampered = copy.deepcopy(frames)
    tampered[0]["image_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="hashes to"):
        divergence.frame_divergence_rows(tampered, root=latest_run_root)
    duplicated = frames + [frames[0]]
    with pytest.raises(ValueError, match="duplicate rasterized row in mode 'replay'"):
        divergence.frame_divergence_rows(duplicated, root=latest_run_root)
    stripped = [{k: v for k, v in row.items() if k != "mode"} for row in frames]
    with pytest.raises(ValueError, match=r"lacks columns \['mode'\]"):
        divergence.frame_divergence_rows(stripped, root=latest_run_root)
    with pytest.raises(ValueError, match="no frame rows"):
        divergence.frame_divergence_rows([], root=latest_run_root)
    with pytest.raises(ValueError, match="lacks columns"):
        divergence.frame_divergence_rows([{"pair_id": PAIR}], root=latest_run_root)


def test_frame_divergence_rows_accepts_both_modes_of_one_arm(latest_run_root):
    # the full frame table of a source arm carries replay and closed_loop_null rows for the same images; they pair into one row per captured step, and a mode whose image differs is refused
    run = records.find_run_dir(latest_run_root)
    replay = records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)
    null = records.frame_records(PAIR, ARM, "closed_loop_null", run, R2_SETTINGS)
    assert {row["mode"] for row in replay} == {"replay"} and {row["mode"] for row in null} == {"closed_loop_null"}
    both = divergence.frame_divergence_rows(replay + null, root=latest_run_root)
    alone = divergence.frame_divergence_rows(replay, root=latest_run_root)
    assert both == alone and [row["control_step"] for row in both] == [0, 100, 200]
    assert divergence.frame_divergence_rows(null + replay, root=latest_run_root) == alone
    disagreeing = copy.deepcopy(null)
    disagreeing[0]["image_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="disagree in \\['image_sha256'\\]"):
        divergence.frame_divergence_rows(replay + disagreeing, root=latest_run_root)
    relocated = copy.deepcopy(null)
    relocated[1]["image_path"] = "elsewhere/" + relocated[1]["image_path"]
    with pytest.raises(ValueError, match="disagree in \\['image_path'\\]"):
        divergence.frame_divergence_rows(replay + relocated, root=latest_run_root)


def test_explain_first_divergence_names_row_presence_across_episodes(latest_run_root):
    # with two episodes the README form without an episode id still reports a row present in one arm only at the step, names the side and episode, and combines with matched field differences
    rows = records.read_csv_rows(_telemetry(latest_run_root))
    episode_two = [{**row, "episode_id": "2"} for row in rows]
    rows_a = rows + episode_two
    rows_b = rows + [row for row in episode_two if int(row["step"]) <= 150]
    result = divergence.compare_steps(rows_a, rows_b, 0.0)
    assert result["first_divergence_step"] == 151 and result["first_divergence_episode_id"] == 2
    assert result["differing_columns_at_first"] == [divergence.ROW_PRESENCE_COLUMN]
    assert "exists only in arm a for episodes [2]" in result["explanation"] and "row presence" in result["explanation"]
    sentence = divergence.explain_first_divergence(rows_a, rows_b, 200)
    assert sentence != divergence.NO_DIVERGENCE_EXPLANATION
    assert sentence == "At step 200 a telemetry row exists only in arm a for episodes [2] (arm a has 600 rows, arm b has 450 rows), so the arms diverge in row presence; the 1 matched row at this step agree in every column."
    sha = divergence.telemetry_data_sha256(_telemetry(latest_run_root))
    row = divergence.divergence_row(PAIR, "closed_loop_null", "rasterized", "path_traced", result, 0.0, sha, sha, explanation=sentence)
    assert row["explanation"] == sentence
    assert divergence.explain_first_divergence(rows_a, rows_b, 200, episode_id=1) == divergence.NO_DIVERGENCE_EXPLANATION
    disjoint_a = [row for row in episode_two if int(row["step"]) == 200] + rows[:5]
    disjoint_b = [row for row in rows if int(row["step"]) == 200] + episode_two[:5]
    disjoint = divergence.explain_first_divergence(disjoint_a, disjoint_b, 200)
    assert "exists only in arm a for episodes [2] and a telemetry row exists only in arm b for episodes [1]" in disjoint
    assert "before any field can be compared" in disjoint and "row presence" in disjoint
    altered = [dict(row) for row in rows]
    altered[199]["reward"] = str(float(altered[199]["reward"]) + 1.0)
    assert altered[199]["step"] == "200"
    combined = divergence.explain_first_divergence(rows_a, altered + [row for row in episode_two if int(row["step"]) <= 150], 200)
    assert "exists only in arm a for episodes [2]" in combined and "row presence; the matched rows differ in other fields reward; observation, timing, action fields agree." in combined
    assert "before any field can be compared" not in combined
    with pytest.raises(ValueError, match="no row has step 999 in episode 2"):
        divergence.explain_first_divergence(rows_a, rows_b, 999, episode_id=2)


def test_divergence_tolerance_knob_and_explanation_phrases(monkeypatch):
    # the one tolerance knob reads its documented default, honors the environment, refuses a bad value, and the phrase table names each differing group
    assert divergence.divergence_tolerance() == divergence.TOLERANCE_DEFAULT == 0.0
    monkeypatch.setenv(divergence.TOLERANCE_KNOB, "0.25")
    assert divergence.divergence_tolerance() == 0.25
    monkeypatch.setenv(divergence.TOLERANCE_KNOB, "-1")
    with pytest.raises(ValueError, match="non-negative"):
        divergence.divergence_tolerance()
    assert divergence.explanation_phrase("observation") == "in observation fields"
    assert divergence.explanation_phrase("other") == "in other fields"
    assert divergence.explanation_phrase(divergence.ROW_PRESENCE_COLUMN) == divergence.ROW_PRESENCE_TEXT == "row presence"
    with pytest.raises(ValueError, match="unknown field group"):
        divergence.explanation_phrase("bogus")
