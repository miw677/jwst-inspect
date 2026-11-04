"""We test record schema v2 against real launcher headers of both bases, real harness outputs and the refusal rules of the validator."""

from __future__ import annotations

import csv
import datetime
import getpass
import importlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

from r2p_harness import base, schema, streams

# real artifacts: the v1 proof attempt on the GitLab base and the v1.1 probes on the in-tree base sit under one output root
OUTPUT_ROOT = Path(os.environ.get("R2P_TEST_OUTPUT_ROOT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness")
V1_ATTEMPT = OUTPUT_ROOT / "r2p_20261004T204910Z_f57f67f2"
V1_PAIR = "d8885337608b48cb"
P_LIVESTREAM = OUTPUT_ROOT / "_probe_v11" / "livestream" / "r2p_20261006T012618Z_a94135a7"
P_HEADLESS = OUTPUT_ROOT / "_probe_v11" / "headless_cameras" / "r2p_20261006T012618Z_5d3f387e"
P_PAIR = "c466740461f28e2c"
# the latest-code capture run on the GitLab base that schema v1 was written from
OLD_RUN = Path(os.environ.get("R2P_TEST_PROBE_ROOT") or f"/data/scratch/{getpass.getuser()}/jwst_output/g3_08_probe") / "patched_latest2" / "R2_factoryroot_20261004T022312Z" / "metrics"
PAIR = "0123456789abcdef"
HEX64 = "ab" * 32
STEP_PREFIX = ["pair_id", "arm", "mode", "action_digest", "state_digest"]
EPISODE_PREFIX = ["pair_id", "arm", "mode"]
PAIR_MANIFEST_V2_COLUMNS = [
    "base_root_source", "base_tree_sha256", "base_profile_digest", "config_schema", "survey_mode", "inspection_target", "continuous",
    "simulation_device", "policy_device", "factory_root_effective", "runtime_assets_manifest_sha256", "telemetry_header_sha256",
    "episode_header_sha256", "effective_conditions_sha256", "lifecycle", "control_ownership",
]
# version 1.2 appends the planned survey mode and the planned condition flags of the plan base block
PAIR_MANIFEST_V12_COLUMNS = [
    "survey_mode_planned", "observation_delay_steps", "command_delay_steps", "relative_motion", "cw_mean_motion_radps", "cw_orbit_period_s", "published_thrusters",
]
# version 1.3 appends the planned value of every run-config dimension of the plan base block
PAIR_MANIFEST_V13_COLUMNS = [
    "capture_option", "capture_semantic_gt", "capture_archive", "inspection_mode", "region_history_enabled", "close_up_trigger_step", "solar_dynamics",
    "scripted_standoff_hold_band_m", "scripted_pointing_rate_feedforward", "scripted_velocity_deadband_mps", "scripted_attitude_deadband_deg", "scripted_angular_rate_deadband_radps",
    "capture_pt_wait", "capture_render_profile",
]
# version 1.5 appends the planned stop_on_coverage_target dimension of the plan base block
PAIR_MANIFEST_V15_COLUMNS = ["stop_on_coverage_target"]


def _metrics(attempt: Path, pair: str, arm: str) -> Path:
    """We name the metrics folder of one arm in the attempt layout of README section 4."""
    return attempt / "pairs" / pair / arm / "run" / f"{pair}_{arm}" / "metrics"


# arm label -> (metrics folder, telemetry column count, episode column count) as the launchers wrote them
REAL_ARMS = {
    "v1_rasterized": (_metrics(V1_ATTEMPT, V1_PAIR, "rasterized"), 72, 45),
    "v1_path_traced": (_metrics(V1_ATTEMPT, V1_PAIR, "path_traced"), 72, 45),
    "p_livestream": (_metrics(P_LIVESTREAM, P_PAIR, "rasterized"), 86, 61),
    "p_headless_cameras": (_metrics(P_HEADLESS, P_PAIR, "rasterized"), 86, 61),
    "old_latest_code": (OLD_RUN, 72, 45),
}


def _require(path: Path) -> Path:
    """We skip the calling test by name when a real artifact is absent instead of fabricating it."""
    if not path.exists():
        pytest.skip(f"real artifact absent: {path}")
    return path


def _header(path: Path) -> list[str]:
    """We read the first line of a CSV as its column list."""
    with open(_require(path), newline="", encoding="utf-8") as fh:
        return next(csv.reader(fh))


def _rows(path: Path) -> list[dict]:
    """We read every data row of a CSV as dicts of strings."""
    with open(_require(path), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _json(path: Path):
    """We read one real JSON document."""
    return json.loads(_require(path).read_text(encoding="utf-8"))


def _step_rows(metrics: Path, limit: int | None = None, arm: str = "rasterized", mode: str = "closed_loop_null") -> tuple[list[str], list[dict]]:
    """We lift real telemetry rows into step_records rows by prefixing the harness columns and keep the launcher header."""
    header = _header(metrics / "telemetry.csv")
    rows = _rows(metrics / "telemetry.csv")[:limit]
    return header, [{"pair_id": PAIR, "arm": arm, "mode": mode, "action_digest": "a" * 16, "state_digest": "b" * 16, **row} for row in rows]


def _episode_rows(metrics: Path, arm: str = "path_traced", mode: str = "closed_loop_null") -> tuple[list[str], list[dict]]:
    """We lift real episode rows into episode_records rows by prefixing the harness columns and keep the launcher header."""
    header = _header(metrics / "episodes.csv")
    return header, [{"pair_id": PAIR, "arm": arm, "mode": mode, **row} for row in _rows(metrics / "episodes.csv")]


def _blank_row(table: str, **values) -> dict:
    """We build a row of empty cells for TABLE and overwrite the given columns."""
    row = {col: "" for col in schema.columns(table)}
    row.update(values)
    return row


def _frames_jsonl(metrics: Path) -> Path:
    """We find the one capture stream folder holding frames.jsonl under a real metrics folder."""
    found = [child / "frames.jsonl" for child in sorted(_require(metrics).iterdir()) if child.is_dir() and (child / "frames.jsonl").is_file()]
    if len(found) != 1:
        pytest.skip(f"expected one capture stream with frames.jsonl under {metrics}, detected {[str(p) for p in found]}")
    return found[0]


def _base_module():
    """We import the base adapter of work item W01, skipping by name only while that module does not exist yet."""
    if importlib.util.find_spec("r2p_harness.base") is None:
        pytest.skip("r2p_harness.base is not present yet (work item W01)")
    return importlib.import_module("r2p_harness.base")


def _plan_v2(pid: str = "0" * 16) -> dict:
    """We build a plan document of the v2 shape with every required key and nested block."""
    return {
        "attempt_id": "r2p_x", "attempt_root": "/x/r2p_x", "created_utc": "2026-10-05T00:00:00Z", "scenario_id": "s",
        "scenario_digest": pid, "policy": {"policy_id": "scripted", "policy_kind": "scripted", "consumes_images": False},
        "mode": "closed_loop_null", "derivation_version": schema.document_versions("plan")["derivation_version"], "schema_version": schema.SCHEMA_VERSION,
        "project_seed": 50, "seed_max": 2147483647, "settings": {"a": 1}, "knob_snapshot": {},
        "base": {
            "contract_version": "r2p-base-contract-v1", "root": "/x/jwst_code", "root_source": "in_tree", "tree_sha256": HEX64, "tree_files": 1,
            "git": {}, "interpreter": "/x/python", "profile_file": "base_profile.json", "profile_digest": "c" * 16, "seed_range": [0, 2147483647],
            "session_close_supported": True, "storage_dir_name": "group2_capture", "save_intervals": {}, "optional_pins": ["--no-u2-handoff"],
            "survey_mode_offered": True, "survey_mode_base_default": "regions", "condition_flags_offered": [], "dimension_defaults": {}, "conditions": {}, "dimensions": {},
            "dry_validation": {"config_schema": "jwst-run-config-v8", "stream": True, "capture_enabled": True, "factory_root_effective": "/x/generation", "survey_mode": "regions", "inspection_target": "whole", "continuous": True, "u2_handoff": False, "dimensions": {}, "config_sha256": HEX64, "arms": []},
        },
        "pairs": [{"pair_id": pid, "pair_index": 0, "launcher_seed": 1, "seeds": {}, "seed_records": [], "arms": [
            {"arm": "rasterized", "renderer_code_name": "RealTimePathTracing", "run_id": f"{pid}_rasterized", "arm_root": "/x/r2p_x/pairs/0/rasterized"},
            {"arm": "path_traced", "renderer_code_name": "PathTracing", "run_id": f"{pid}_path_traced", "arm_root": "/x/r2p_x/pairs/0/path_traced"},
        ]}],
    }


def _receipt(**arm_extra) -> dict:
    """We build a run receipt with every required key and one arm item carrying ARM_EXTRA."""
    receipt = {k: None for k in ["job_identity", "sacct_rows", "workers_requested", "workers_effective", "gpu_summary", "probe_path", "sampler_path", "harness_identity", "base_identity"]}
    receipt.update({"attempt_id": "r2p_x", "arms": [{"pair_id": PAIR, "arm": "rasterized", "run_id": f"{PAIR}_rasterized", "wall_s": 1.0, "exit_status": 0, "max_rss_kib": 1, "gpu_peak_process_mib": 1, "accepted": True, **arm_extra}]})
    return receipt


def test_schema_version_and_file():
    # the module version equals the file version, the file sits beside the module and the v1 file is gone after the rename
    assert schema.SCHEMA_VERSION == "r2p-records-v2"
    assert schema.SCHEMA_PATH.name == "r2p_v2.json" and schema.SCHEMA_PATH.is_file()
    assert not (schema.SCHEMA_PATH.parent / "r2p_v1.json").exists()
    assert schema.load_schema()["schema_version"] == schema.SCHEMA_VERSION


def test_every_table_of_section_seven_is_defined():
    # README section 7 names eight tables and three documents; keys and types sit in the prefix or the required launcher columns
    assert set(schema.tables()) == {"pair_manifest", "seed_records", "identity_records", "step_records", "episode_records", "frame_records", "divergence", "frame_divergence"}
    assert set(schema.documents()) == {"plan", "run_receipt", "validation_report"}
    for table in schema.tables():
        cols = schema.columns(table)
        block = schema.passthrough(table)
        known = set(cols) | set(block["required"] if block else [])
        assert len(cols) == len(set(cols)), table
        assert set(schema.keys(table)) <= known, table
        assert set(schema.types(table)) <= known, table
        assert cols[0] == "pair_id" or table == "identity_records", table
    assert [t for t in schema.tables() if schema.passthrough(t)] == ["step_records", "episode_records"]


def test_key_columns_match_contract():
    # README section 7 keys: mode is part of the step, episode and frame keys because replay and closed_loop_null rows share one table
    assert schema.keys("pair_manifest") == ["pair_id", "arm"]
    assert schema.keys("seed_records") == ["pair_id", "stream"]
    assert schema.keys("identity_records") == ["name"]
    assert schema.keys("step_records") == ["pair_id", "arm", "mode", "episode_id", "step"]
    assert schema.keys("episode_records") == ["pair_id", "arm", "mode", "episode_id"]
    assert schema.keys("frame_records") == ["pair_id", "arm", "mode", "episode_id", "control_step", "renderer_label"]
    assert schema.keys("divergence") == ["pair_id", "arm_a", "arm_b"]
    assert schema.keys("frame_divergence") == ["pair_id", "arm", "episode_id", "control_step"]
    for table in ("step_records", "episode_records", "frame_records"):
        assert "mode" in schema.keys(table), table


def test_typed_columns_cover_identifiers_counts_seeds_and_enums():
    # README section 7 refuses wrong types, so digests, counts, seeds, launch mode, freeze_check and the v2 columns all carry a type
    manifest = schema.types("pair_manifest")
    for column in ("pair_id", "scenario_digest", "renderer_settings_digest"):
        assert manifest[column] == "hex16", column
    for column in ("project_seed", "seed_initial_conditions", "seed_faults", "seed_sensing_noise", "seed_policy_sampling", "launcher_seed", "episodes", "max_steps", "capture_every", "resolution_w", "resolution_h", "pt_spp", "save_mode", "saved_rows", "frame_pairs", "exit_status", "pair_index"):
        assert manifest[column] == "int", column
    for column in ("base_tree_sha256", "runtime_assets_manifest_sha256", "telemetry_header_sha256", "episode_header_sha256", "effective_conditions_sha256"):
        assert manifest[column] == "hex64", column
    assert manifest["continuous"] == "bool"
    assert manifest["lifecycle"] == "lifecycle"
    assert manifest["control_ownership"] == "control_ownership"
    assert manifest["base_root_source"] == "base_root_source"
    assert manifest["launch_mode"] == "launch_mode"
    assert manifest["renderer_code_name"] == "renderer_code_name"
    assert manifest["policy_id"] == "policy_id"
    assert manifest["wall_s"] == "float"
    frame = schema.types("frame_records")
    assert frame["freeze_check"] == "freeze_check"
    assert frame["image_sha256"] == "hex64" and frame["factory_sha256"] == "hex64"
    assert frame["next_action_digest"] == "hex16"
    assert frame["captured_at"] == "timestamp" and frame["capture_kind"] == "capture_kind"
    for column in ("frame_id", "image_bytes", "width", "height", "channels", "samples_per_pixel"):
        assert frame[column] == "int", column
    assert schema.types("divergence")["steps_compared"] == "int"
    assert schema.types("divergence")["telemetry_sha256_a"] == "hex64"
    assert schema.types("frame_divergence")["mean_abs_pixel_diff"] == "float"
    step = schema.types("step_records")
    assert step["action_digest"] == "hex16" and step["episode_id"] == "int" and step["step"] == "int" and step["seed"] == "int"
    assert schema.types("episode_records")["episode_id"] == "int"
    assert schema.enum_values("launch_mode") == ["livestream", "viz_kit", "headless_cameras"]
    assert schema.enum_values("freeze_check") == ["passed", "failed_or_incomplete"]
    assert schema.enum_values("renderer_code_name") == ["RealTimePathTracing", "PathTracing"]
    assert schema.enum_values("lifecycle") == ["exited_after_flight", "session_closed_by_harness", "terminated_by_harness"]
    assert schema.enum_values("control_ownership") == ["automatic", "violated", "not_recorded"]
    assert schema.enum_values("base_root_source") == ["knob", "in_tree"]
    assert schema.enum_values("capture_kind") == ["automatic", "manual"]


def test_seed_records_columns_match_streams():
    # the seed_records table columns are exactly the keys streams.seed_records emits
    assert tuple(schema.columns("seed_records")) == streams.SEED_RECORD_COLUMNS


def test_pair_manifest_and_frame_records_extend_the_real_v1_exports():
    # the v1 columns keep their order and the v2 columns follow them, checked against the real v1 export headers
    manifest = schema.columns("pair_manifest")
    v1_manifest = _header(V1_ATTEMPT / "exports" / "pair_manifest.csv")
    assert manifest[:len(v1_manifest)] == v1_manifest
    assert manifest[len(v1_manifest):] == PAIR_MANIFEST_V2_COLUMNS + PAIR_MANIFEST_V12_COLUMNS + PAIR_MANIFEST_V13_COLUMNS + PAIR_MANIFEST_V15_COLUMNS
    assert PAIR_MANIFEST_V12_COLUMNS[1:] == list(base.CONDITION_KEYS) and PAIR_MANIFEST_V13_COLUMNS + PAIR_MANIFEST_V15_COLUMNS == list(base.DIMENSION_KEYS)
    assert schema.types("pair_manifest")["stop_on_coverage_target"] == "bool"
    frame = schema.columns("frame_records")
    v1_frame = _header(V1_ATTEMPT / "exports" / "frame_records.csv")
    assert frame[:len(v1_frame)] == v1_frame
    assert frame[len(v1_frame):] == ["captured_at", "capture_kind"]


def test_passthrough_blocks_declare_prefix_required_and_digest_columns():
    # step and episode tables declare the harness prefix and a block naming required launcher columns and the pair_manifest digest column
    assert schema.columns("step_records") == STEP_PREFIX
    assert schema.columns("episode_records") == EPISODE_PREFIX
    step = schema.passthrough("step_records")
    episode = schema.passthrough("episode_records")
    assert step["required"][:3] == ["episode_id", "seed", "step"]
    assert len(step["required"]) == 3 + 6 + 13
    assert sum(column.startswith("commanded_") for column in step["required"]) == 6
    assert episode["required"] == ["episode_id", "episode_status", "termination_reason"]
    assert (step["header_digest_table"], step["header_digest_column"], step["schema_column"]) == ("pair_manifest", "telemetry_header_sha256", "telemetry_schema")
    assert (episode["header_digest_table"], episode["header_digest_column"], episode["schema_column"]) == ("pair_manifest", "episode_header_sha256", "episode_schema")
    for table in ("pair_manifest", "seed_records", "identity_records", "frame_records", "divergence", "frame_divergence"):
        assert schema.passthrough(table) is None, table
    step["required"].append("render_ms")
    assert "render_ms" not in schema.passthrough("step_records")["required"]


def test_required_columns_are_in_every_real_header():
    # every required launcher column carries the same name on both bases, so the required list holds for v6 and v11 alike
    required_step = schema.passthrough("step_records")["required"]
    required_episode = schema.passthrough("episode_records")["required"]
    checked = 0
    for label, (metrics, _, _) in REAL_ARMS.items():
        if not metrics.exists():
            continue
        telemetry = _header(metrics / "telemetry.csv")
        episodes = _header(metrics / "episodes.csv")
        assert [c for c in required_step if c not in telemetry] == [], label
        assert [c for c in required_episode if c not in episodes] == [], label
        checked += 1
    if checked == 0:
        pytest.skip(f"no real arm present under {OUTPUT_ROOT} or {OLD_RUN}")


def test_required_columns_match_base_roles():
    # the pass-through tables carry every launcher role under its role name, so the required columns are exactly the role names of the base adapter, and the plan pins its contract version
    base = _base_module()
    for table, roles in (("step_records", base.TELEMETRY_ROLES), ("episode_records", base.EPISODE_ROLES)):
        assert schema.passthrough(table)["required"] == list(roles), table
    assert schema.load_schema()["documents"]["plan"]["enums"]["base.contract_version"] == [base.BASE_CONTRACT_VERSION]
    # the value sets the base declares are listed by the published schema exactly
    for name, values in (("launch_mode", base.LAUNCH_MODE_FLAGS), ("renderer_code_name", base.RENDERER_CODE_NAMES.values()), ("freeze_check", base.FREEZE_CHECK_VALUES), ("capture_kind", base.CAPTURE_KINDS)):
        assert sorted(schema.enum_values(name)) == sorted(values), name


def test_v11_headers_only_add_columns_to_v6():
    # the in-tree base keeps every v6 telemetry and v7 episode column in order and only adds columns, which is why pass-through holds
    v1_metrics, p_metrics = REAL_ARMS["v1_rasterized"][0], REAL_ARMS["p_livestream"][0]
    for name in ("telemetry.csv", "episodes.csv"):
        old, new = _header(v1_metrics / name), _header(p_metrics / name)
        assert [c for c in new if c in old] == old, name
        assert len(new) > len(old), name


@pytest.mark.parametrize("label", sorted(REAL_ARMS))
def test_step_records_accept_real_telemetry_with_its_own_header(label):
    # real telemetry of both bases validates as step_records with its own header given and with the header taken from row 0
    metrics, telemetry_columns, _ = REAL_ARMS[label]
    header, rows = _step_rows(_require(metrics))
    assert len(header) == telemetry_columns
    assert schema.columns("step_records", header) == STEP_PREFIX + header
    assert schema.validate_table("step_records", rows, passthrough=header) == len(rows)
    assert schema.validate_table("step_records", rows) == len(rows)
    assert schema.validate_table("step_records", [], passthrough=header) == 0
    print(f"step_records label={label} launcher_columns={len(header)} rows={len(rows)} source={metrics / 'telemetry.csv'}")


@pytest.mark.parametrize("label", sorted(REAL_ARMS))
def test_episode_records_accept_real_episodes_with_its_own_header(label):
    # real episode summaries of both bases validate as episode_records in one mode and beside their replay relabeling
    metrics, _, episode_columns = REAL_ARMS[label]
    header, rows = _episode_rows(_require(metrics))
    assert len(header) == episode_columns
    assert schema.validate_table("episode_records", rows, passthrough=header) == len(rows)
    replay = [dict(row, mode="replay") for row in rows]
    assert schema.validate_table("episode_records", rows + replay, passthrough=header) == 2 * len(rows)
    with pytest.raises(ValueError, match="duplicate key"):
        schema.validate_table("episode_records", rows + rows, passthrough=header)


def test_validate_table_holds_both_modes_for_one_arm():
    # README section 5: closed_loop_null rows for every step plus the replay relabeling of the capture-step rows share one table under one arm
    header, null_rows = _step_rows(_require(REAL_ARMS["p_livestream"][0]))
    replay_rows = [dict(row, mode="replay") for row in null_rows if int(row["step"]) % 100 == 0]
    assert len(null_rows) == 300 and len(replay_rows) == 3
    assert schema.validate_table("step_records", null_rows + replay_rows, passthrough=header) == 303
    with pytest.raises(ValueError, match="duplicate key"):
        schema.validate_table("step_records", null_rows + [dict(replay_rows[0], mode="closed_loop_null")], passthrough=header)


def test_validate_table_refuses_a_row_without_seed():
    # a row lacking seed is refused whether the header is given, taken from row 0, or itself lacks the required column
    header, rows = _step_rows(_require(REAL_ARMS["p_livestream"][0]), limit=3)
    del rows[1]["seed"]
    with pytest.raises(ValueError, match="row 1: missing column 'seed'"):
        schema.validate_table("step_records", rows, passthrough=header)
    with pytest.raises(ValueError, match="row 1: missing column 'seed'.*taken from row 0"):
        schema.validate_table("step_records", rows)
    for row in rows:
        row.pop("seed", None)
    with pytest.raises(ValueError, match="lacks required columns \\['seed'\\]"):
        schema.validate_table("step_records", rows)
    with pytest.raises(ValueError, match="lacks required columns \\['seed'\\]"):
        schema.validate_table("step_records", rows, passthrough=[c for c in header if c != "seed"])
    episode_header, episode_rows = _episode_rows(_require(REAL_ARMS["v1_rasterized"][0]))
    del episode_rows[0]["termination_reason"]
    with pytest.raises(ValueError, match="row 0: missing column 'termination_reason'"):
        schema.validate_table("episode_records", episode_rows, passthrough=episode_header)


def test_validate_table_refuses_a_column_outside_prefix_and_header():
    # an added column, a v11 column in a v6 row and a v6 row under a v11 header are each refused by name
    v1_header, v1_rows = _step_rows(_require(REAL_ARMS["v1_rasterized"][0]), limit=3)
    p_header, p_rows = _step_rows(_require(REAL_ARMS["p_livestream"][0]), limit=3)
    rows = [dict(row) for row in p_rows]
    rows[2]["render_ms"] = "1"
    with pytest.raises(ValueError, match="row 2: unknown column 'render_ms'"):
        schema.validate_table("step_records", rows, passthrough=p_header)
    with pytest.raises(ValueError, match="row 2: unknown column 'render_ms'.*taken from row 0"):
        schema.validate_table("step_records", rows)
    added = [c for c in p_header if c not in v1_header]
    rows = [dict(row) for row in v1_rows]
    rows[0][added[0]] = p_rows[0][added[0]]
    with pytest.raises(ValueError, match=f"row 0: unknown column '{added[0]}'"):
        schema.validate_table("step_records", rows, passthrough=v1_header)
    with pytest.raises(ValueError, match=f"row 0: missing column '{added[0]}'"):
        schema.validate_table("step_records", v1_rows, passthrough=p_header)
    with pytest.raises(ValueError, match=f"row 3: unknown column '{added[0]}'.*taken from row 0"):
        schema.validate_table("step_records", v1_rows + [dict(row, step=str(1000 + i)) for i, row in enumerate(p_rows)])


def test_launcher_header_refusals_and_split():
    # a repeated column, a prefix clash, a string header and a header for a declared table are refused; a written export splits back
    header, rows = _step_rows(_require(REAL_ARMS["v1_rasterized"][0]), limit=2)
    with pytest.raises(ValueError, match="repeats columns \\['seed'\\]"):
        schema.validate_table("step_records", rows, passthrough=header + ["seed"])
    with pytest.raises(ValueError, match="repeats harness prefix columns \\['mode'\\]"):
        schema.columns("step_records", header + ["mode"])
    with pytest.raises(ValueError, match="must be a sequence of column names"):
        schema.columns("step_records", ",".join(header))
    with pytest.raises(ValueError, match="empty or non-string column names"):
        schema.columns("episode_records", ["episode_id", "episode_status", "termination_reason", ""])
    with pytest.raises(ValueError, match="carries no launcher header"):
        schema.validate_table("divergence", [], passthrough=header)
    with pytest.raises(ValueError, match="carries no launcher header"):
        schema.columns("frame_records", header)
    with pytest.raises(ValueError, match="carries no launcher header"):
        schema.launcher_header("pair_manifest", schema.columns("pair_manifest"))
    written = _header(V1_ATTEMPT / "exports" / "step_records.csv")
    assert schema.launcher_header("step_records", written) == header
    with pytest.raises(ValueError, match="instead of the harness prefix"):
        schema.launcher_header("step_records", header)
    written_episodes = _header(V1_ATTEMPT / "exports" / "episode_records.csv")
    assert schema.launcher_header("episode_records", written_episodes) == _header(REAL_ARMS["v1_rasterized"][0] / "episodes.csv")


def test_real_v1_step_export_validates_as_v2_pass_through():
    # the v1 step export already holds the prefix plus the launcher header verbatim, so its real rows validate under v2 with the split header
    path = V1_ATTEMPT / "exports" / "step_records.csv"
    written = _header(path)
    rows = _rows(path)
    assert schema.validate_table("step_records", rows, passthrough=schema.launcher_header("step_records", written)) == len(rows)
    assert {row["mode"] for row in rows} == {"closed_loop_null", "replay"}


def test_validate_table_refuses_duplicate_key_and_bad_types():
    # a repeated key, a bad pair_id, arm, digest, mode, step or seed and an empty key cell are refused on real v11 rows
    header, base_rows = _step_rows(_require(REAL_ARMS["p_livestream"][0]), limit=3)
    cases = [
        (2, "step", base_rows[1]["step"], "duplicate key"),
        (0, "pair_id", "XYZ", "expects hex16"),
        (0, "arm", "realtime", "expects arm"),
        (0, "step", "1.0", "expects int"),
        (0, "seed", "seed-50", "column 'seed' expects int"),
        (0, "episode_id", "", "key column 'episode_id' is empty"),
        (0, "action_digest", HEX64, "column 'action_digest' expects hex16"),
        (0, "mode", "closed-loop", "expects mode"),
    ]
    for index, column, value, message in cases:
        rows = [dict(row) for row in base_rows]
        rows[index][column] = value
        with pytest.raises(ValueError, match=message):
            schema.validate_table("step_records", rows, passthrough=header)


def test_validate_table_booleans_and_native_types():
    # harness booleans accept true, false and Python bools; True and Yes are refused; native ints accepted
    row = _blank_row("frame_divergence", pair_id=PAIR, arm="rasterized", episode_id=1, control_step=0, identical_digest=False)
    assert schema.validate_table("frame_divergence", [row]) == 1
    row["identical_digest"] = "true"
    assert schema.validate_table("frame_divergence", [row]) == 1
    row["identical_digest"] = "True"
    with pytest.raises(ValueError, match="expects bool"):
        schema.validate_table("frame_divergence", [row])
    row["identical_digest"] = "yes"
    with pytest.raises(ValueError, match="expects bool"):
        schema.validate_table("frame_divergence", [row])
    row["identical_digest"] = ""
    assert schema.validate_table("frame_divergence", [row]) == 1
    row["control_step"] = True
    with pytest.raises(ValueError, match="expects int"):
        schema.validate_table("frame_divergence", [row])


def test_validate_table_hex64_float_and_enum_types():
    # full sha256 cells, float cells and the enumerations accept their forms and refuse the wrong ones
    row = _blank_row("frame_divergence", pair_id=PAIR, arm="rasterized", episode_id=1, control_step=0, rasterized_sha256=HEX64, path_traced_sha256=HEX64, mean_abs_pixel_diff=0.0, mean_intensity_rasterized="12.5", mean_intensity_path_traced="1e-3")
    assert schema.validate_table("frame_divergence", [row]) == 1
    row["rasterized_sha256"] = HEX64[:16]
    with pytest.raises(ValueError, match="column 'rasterized_sha256' expects hex64"):
        schema.validate_table("frame_divergence", [row])
    row["rasterized_sha256"] = HEX64
    row["mean_abs_pixel_diff"] = "PASSED"
    with pytest.raises(ValueError, match="column 'mean_abs_pixel_diff' expects float"):
        schema.validate_table("frame_divergence", [row])
    row["mean_abs_pixel_diff"] = float("nan")
    with pytest.raises(ValueError, match="expects float"):
        schema.validate_table("frame_divergence", [row])
    row["mean_abs_pixel_diff"] = "nan"
    assert schema.validate_table("frame_divergence", [row]) == 1
    row["mean_abs_pixel_diff"] = True
    with pytest.raises(ValueError, match="expects float"):
        schema.validate_table("frame_divergence", [row])
    frame = _blank_row("frame_records", pair_id=PAIR, arm="rasterized", mode="replay", episode_id="1", control_step="100", renderer_label="path_traced", freeze_check="passed", width=2464, height=2056, saturated_fraction="0.25")
    assert schema.validate_table("frame_records", [frame]) == 1
    frame["freeze_check"] = "PASSED"
    with pytest.raises(ValueError, match="column 'freeze_check' expects freeze_check"):
        schema.validate_table("frame_records", [frame])
    frame["freeze_check"] = "failed_or_incomplete"
    frame["saturated_fraction"] = "25%"
    with pytest.raises(ValueError, match="column 'saturated_fraction' expects float"):
        schema.validate_table("frame_records", [frame])


def test_frame_records_accept_real_capture_fields_and_refuse_bad_ones():
    # captured_at and capture_kind from the real in-tree frames.jsonl validate; a stamp without offset and an unknown kind are refused
    frames = [json.loads(line) for line in _frames_jsonl(REAL_ARMS["p_livestream"][0]).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert frames
    rows = []
    for frame in frames:
        for label in ("rasterized", "path_traced"):
            rows.append(_blank_row("frame_records", pair_id=PAIR, arm="rasterized", mode="closed_loop_null", episode_id=frame["episode_id"], control_step=frame["control_step"], frame_id=frame["frame_id"], renderer_label=label, captured_at=frame["captured_at"], capture_kind=frame["capture_kind"]))
    assert schema.validate_table("frame_records", rows) == 2 * len(frames)
    stamp = datetime.datetime.fromisoformat(frames[0]["captured_at"])
    assert stamp.utcoffset() is not None
    for bad in (stamp.replace(tzinfo=None).isoformat(), stamp.date().isoformat(), "yesterday", frames[0]["sim_time_s"]):
        broken = [dict(row) for row in rows]
        broken[0]["captured_at"] = bad
        with pytest.raises(ValueError, match="column 'captured_at' expects timestamp"):
            schema.validate_table("frame_records", broken)
    broken = [dict(row) for row in rows]
    broken[1]["capture_kind"] = "viewer"
    with pytest.raises(ValueError, match="column 'capture_kind' expects capture_kind"):
        schema.validate_table("frame_records", broken)


def test_frame_records_accept_real_v1_rows_with_empty_capture_fields():
    # the real v1 frame export lacks the two capture fields; with them empty, as the GitLab base leaves them, its rows validate
    rows = _rows(V1_ATTEMPT / "exports" / "frame_records.csv")
    with pytest.raises(ValueError, match="missing column 'captured_at'"):
        schema.validate_table("frame_records", rows)
    lifted = [dict(row, captured_at="", capture_kind="") for row in rows]
    assert schema.validate_table("frame_records", lifted) == len(rows)


def test_pair_manifest_v2_columns_and_real_v1_rows():
    # real v1 manifest rows validate with the v2 columns empty, and every v2 column accepts its form and refuses a wrong one
    rows = _rows(V1_ATTEMPT / "exports" / "pair_manifest.csv")
    with pytest.raises(ValueError, match="missing column 'base_root_source'"):
        schema.validate_table("pair_manifest", rows)
    lifted = [dict(row, **{column: "" for column in PAIR_MANIFEST_V2_COLUMNS + PAIR_MANIFEST_V12_COLUMNS + PAIR_MANIFEST_V13_COLUMNS + PAIR_MANIFEST_V15_COLUMNS}) for row in rows]
    assert schema.validate_table("pair_manifest", lifted) == len(rows)
    filled = dict(lifted[0], base_root_source="in_tree", base_tree_sha256=HEX64, base_profile_digest="c" * 16, config_schema="jwst-run-config-v8", continuous=True, telemetry_header_sha256=HEX64, episode_header_sha256=HEX64, effective_conditions_sha256=HEX64, runtime_assets_manifest_sha256=HEX64, lifecycle="session_closed_by_harness", control_ownership="automatic",
                  survey_mode_planned="directional", observation_delay_steps=0, command_delay_steps="5", relative_motion="cw", cw_mean_motion_radps="", cw_orbit_period_s="5554.0", published_thrusters=False,
                  **{key: value for key, value in base.DIMENSION_NEUTRAL.items()})
    assert schema.validate_table("pair_manifest", [filled]) == 1
    for lifecycle in schema.enum_values("lifecycle"):
        assert schema.validate_table("pair_manifest", [dict(filled, lifecycle=lifecycle)]) == 1
    for column, value, message in (("lifecycle", "killed", "expects lifecycle"), ("control_ownership", "manual", "expects control_ownership"), ("base_root_source", "INSPECTION_ROOT", "expects base_root_source"), ("telemetry_header_sha256", "c" * 16, "expects hex64"), ("continuous", "yes", "expects bool"), ("observation_delay_steps", "two", "expects int"), ("cw_orbit_period_s", "long", "expects float"), ("published_thrusters", "yes", "expects bool"), ("stop_on_coverage_target", "yes", "expects bool")):
        with pytest.raises(ValueError, match=f"column '{column}' {message}"):
            schema.validate_table("pair_manifest", [dict(filled, **{column: value})])


def test_validate_table_empty_key_and_unknown_table():
    # an empty key cell is refused even without a type, and an unknown table names the known ones
    row = _blank_row("identity_records")
    with pytest.raises(ValueError, match="key column 'name' is empty"):
        schema.validate_table("identity_records", [row])
    row["name"] = "factory_replicator"
    assert schema.validate_table("identity_records", [row]) == 1
    row["sha256"] = "not-a-hash"
    with pytest.raises(ValueError, match="column 'sha256' expects hex64"):
        schema.validate_table("identity_records", [row])
    with pytest.raises(ValueError, match="unknown table"):
        schema.validate_table("telemetry", [])
    with pytest.raises(ValueError, match="must be a list"):
        schema.validate_table("identity_records", {"name": "x"})
    with pytest.raises(ValueError, match="unknown enum"):
        schema.enum_values("colour")


def test_seed_records_table_accepts_real_plan_seed_records():
    # the seed records a real plan carries validate as a seed_records table and a duplicated stream is refused
    rows = _json(V1_ATTEMPT / "plan.json")["pairs"][0]["seed_records"]
    assert schema.validate_table("seed_records", rows) == 4
    with pytest.raises(ValueError, match="duplicate key"):
        schema.validate_table("seed_records", rows + [rows[0]])


def test_document_versions_match_harness_modules():
    # the plan is checked on the record schema and seed derivation versions this harness writes; the receipt carries no version key
    assert schema.document_versions("plan") == {"schema_version": schema.SCHEMA_VERSION, "derivation_version": streams.DERIVATION_VERSION}
    assert schema.document_versions("validation_report") == {"schema_version": schema.SCHEMA_VERSION}
    assert schema.document_versions("run_receipt") == {}


def test_validate_document_plan_shape():
    # the v2 plan requires seed_max and the base block with its dry validation, never carries mode replay, and obeys the enumerations
    plan = _plan_v2()
    assert schema.validate_document("plan", plan) is plan
    for key in ("seed_max", "base", "schema_version"):
        bad = json.loads(json.dumps(plan))
        del bad[key]
        with pytest.raises(ValueError, match=f"missing required key '{key}'"):
            schema.validate_document("plan", bad)
    for key in ("dry_validation", "storage_dir_name", "session_close_supported", "tree_sha256", "conditions", "survey_mode_offered", "condition_flags_offered", "dimension_defaults", "dimensions"):
        bad = json.loads(json.dumps(plan))
        del bad["base"][key]
        with pytest.raises(ValueError, match=f"base\\[0\\] missing required key '{key}'"):
            schema.validate_document("plan", bad)
    for key in ("arms", "capture_enabled", "factory_root_effective", "dimensions"):
        bad = json.loads(json.dumps(plan))
        del bad["base"]["dry_validation"][key]
        with pytest.raises(ValueError, match=f"base.dry_validation\\[0\\] missing required key '{key}'"):
            schema.validate_document("plan", bad)
    bad = json.loads(json.dumps(plan))
    bad["base"]["dry_validation"] = [bad["base"]["dry_validation"]]
    with pytest.raises(ValueError, match="key 'base.dry_validation' expects an object"):
        schema.validate_document("plan", bad)
    bad = json.loads(json.dumps(plan))
    bad["base"] = "in_tree"
    with pytest.raises(ValueError, match="key 'base' expects an object"):
        schema.validate_document("plan", bad)
    bad = json.loads(json.dumps(plan))
    bad["base"]["root_source"] = "INSPECTION_ROOT"
    with pytest.raises(ValueError, match="base\\[0\\].root_source is 'INSPECTION_ROOT', allowed \\['knob', 'in_tree'\\]"):
        schema.validate_document("plan", bad)
    bad = json.loads(json.dumps(plan))
    bad["base"]["contract_version"] = "r2p-base-contract-v0"
    with pytest.raises(ValueError, match="base\\[0\\].contract_version is 'r2p-base-contract-v0'"):
        schema.validate_document("plan", bad)
    bad = json.loads(json.dumps(plan))
    bad["mode"] = "replay"
    with pytest.raises(ValueError, match="key 'mode' is 'replay', allowed \\['closed_loop_null', 'closed_loop'\\]"):
        schema.validate_document("plan", bad)
    bad["mode"] = "closed_loop"
    assert schema.validate_document("plan", bad) is bad
    bad = json.loads(json.dumps(plan))
    bad["pairs"][0]["arms"][0]["arm"] = "realtime"
    with pytest.raises(ValueError, match="pairs.arms\\[0\\].arm is 'realtime'"):
        schema.validate_document("plan", bad)
    bad = json.loads(json.dumps(plan))
    bad["pairs"][0]["arms"][1]["renderer_code_name"] = "Iray"
    with pytest.raises(ValueError, match="renderer_code_name is 'Iray'"):
        schema.validate_document("plan", bad)
    bad = json.loads(json.dumps(plan))
    bad["policy"]["policy_id"] = "random"
    with pytest.raises(ValueError, match="policy\\[0\\].policy_id is 'random', allowed \\['scripted', 'bc', 'ppo', 'scripted_gated_dwell', 'ppo_nbv'\\]"):
        schema.validate_document("plan", bad)


def test_validate_document_refuses_foreign_versions_first():
    # a plan of another schema or derivation version is refused before any shape check, naming each differing version
    plan = _plan_v2()
    bad = dict(plan, derivation_version="r2p-seeds-v1")
    with pytest.raises(ValueError, match="derivation_version 'r2p-seeds-v1' differs from this harness 'r2p-seeds-v2'"):
        schema.validate_document("plan", bad)
    bad = {"schema_version": "r2p-records-v3"}
    with pytest.raises(ValueError, match="schema_version 'r2p-records-v3' differs from this harness 'r2p-records-v2'"):
        schema.validate_document("plan", bad)


@pytest.mark.parametrize("attempt", [V1_ATTEMPT, P_LIVESTREAM, P_HEADLESS], ids=["v1_proof", "probe_livestream", "probe_headless_cameras"])
def test_real_v1_plans_are_refused_with_a_schema_version_message(attempt):
    # every real plan written by harness v1 is refused by its schema and derivation versions, not by a missing v2 key
    plan = _json(attempt / "plan.json")
    assert plan["schema_version"] == "r2p-records-v1"
    with pytest.raises(ValueError, match="document plan: schema_version 'r2p-records-v1' differs from this harness 'r2p-records-v2'; derivation_version 'r2p-seeds-v1' differs from this harness 'r2p-seeds-v2'"):
        schema.validate_document("plan", plan)


def test_validate_document_validation_report():
    # required keys, nested check keys, the status and overall enumerations, and a real v1 report refused by its version
    report = {"attempt_id": "r2p_x", "schema_version": schema.SCHEMA_VERSION, "overall": "pass", "checks": [{"name": "schema_valid", "status": "pass", "details": "ok", "evidence": []}]}
    assert schema.validate_document("validation_report", report) is report
    bad = json.loads(json.dumps(report))
    bad["checks"][0]["status"] = "green"
    with pytest.raises(ValueError, match="checks\\[0\\].status"):
        schema.validate_document("validation_report", bad)
    bad = json.loads(json.dumps(report))
    bad["overall"] = "ok"
    with pytest.raises(ValueError, match="'overall'"):
        schema.validate_document("validation_report", bad)
    bad = json.loads(json.dumps(report))
    del bad["checks"][0]["evidence"]
    with pytest.raises(ValueError, match="missing required key 'evidence'"):
        schema.validate_document("validation_report", bad)
    del bad["checks"]
    with pytest.raises(ValueError, match="missing required key 'checks'"):
        schema.validate_document("validation_report", bad)
    real = _json(V1_ATTEMPT / "exports" / "validation_report.json")
    with pytest.raises(ValueError, match="schema_version 'r2p-records-v1' differs from this harness 'r2p-records-v2'"):
        schema.validate_document("validation_report", real)


def test_validate_document_run_receipt_lifecycle_and_unknown():
    # run_receipt arm items keep their required fields and gain an optional lifecycle; an unknown document name is refused
    receipt = _receipt()
    assert schema.validate_document("run_receipt", receipt) is receipt
    for lifecycle in [None, *schema.enum_values("lifecycle")]:
        schema.validate_document("run_receipt", _receipt(lifecycle=lifecycle))
    with pytest.raises(ValueError, match="arms\\[0\\].lifecycle is 'killed', allowed \\['exited_after_flight', 'session_closed_by_harness', 'terminated_by_harness'\\]"):
        schema.validate_document("run_receipt", _receipt(lifecycle="killed"))
    bad = _receipt()
    del bad["arms"][0]["accepted"]
    with pytest.raises(ValueError, match="arms\\[0\\] missing required key 'accepted'"):
        schema.validate_document("run_receipt", bad)
    receipt["arms"] = {"pair_id": PAIR}
    with pytest.raises(ValueError, match="expects a list"):
        schema.validate_document("run_receipt", receipt)
    with pytest.raises(ValueError, match="unknown document"):
        schema.validate_document("arm_receipt", {})
    with pytest.raises(ValueError, match="expected dict"):
        schema.validate_document("run_receipt", [])


def test_real_v1_run_receipt_keeps_its_shape():
    # the run receipt keeps its required keys and gains the optional lifecycle, worker and ECC fields, so the real v1 receipt still validates
    receipt = _json(V1_ATTEMPT / "exports" / "run_receipt.json")
    assert all("lifecycle" not in arm for arm in receipt["arms"]) and "ecc" not in receipt
    assert schema.validate_document("run_receipt", receipt) is receipt


@pytest.fixture
def mutated_schema(tmp_path, monkeypatch):
    """We load a copy of the real schema file with one edit applied, and restore the real file afterwards."""
    original = schema.SCHEMA_PATH

    def load(edit):
        doc = json.loads(original.read_text(encoding="utf-8"))
        edit(doc)
        target = tmp_path / original.name
        target.write_text(json.dumps(doc), encoding="utf-8")
        monkeypatch.setattr(schema, "SCHEMA_PATH", target)
        schema.load_schema.cache_clear()
        return schema.load_schema()

    yield load
    monkeypatch.setattr(schema, "SCHEMA_PATH", original)
    schema.load_schema.cache_clear()
    assert schema.load_schema()["schema_version"] == schema.SCHEMA_VERSION


def _set(path: str, value):
    """We return an edit that sets one slash-separated path of the schema document to VALUE."""
    def edit(doc):
        parts = path.split("/")
        node = doc
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    return edit


@pytest.mark.parametrize("path, value, message", [
    ("schema_version", "r2p-records-v1", "schema version mismatch"),
    ("tables/divergence/types/tolerance", "decimal", "unknown type 'decimal'"),
    ("tables/divergence/types/render_ms", "int", "types column 'render_ms' absent"),
    ("tables/step_records/passthrough/required", ["episode_id", "seed", "step", "mode"], "requires prefix columns \\['mode'\\]"),
    ("tables/step_records/passthrough/required", ["seed", "step"], "key columns absent from its columns and required launcher columns: \\['episode_id'\\]"),
    ("tables/step_records/passthrough/required", ["episode_id", "step", "step"], "must name unique required columns"),
    ("tables/step_records/passthrough/header_digest_column", "telemetry_sha256", "header_digest_column 'telemetry_sha256' is absent from table pair_manifest"),
    ("tables/step_records/passthrough/header_digest_table", "episode_records", "absent or itself pass-through"),
    ("tables/pair_manifest/types/episode_header_sha256", "hex16", "typed 'hex16', expected 'hex64'"),
    ("tables/episode_records/passthrough/schema_column", None, "schema_column None is absent"),
    ("documents/plan/version_keys/contract_version", "r2p-base-contract-v1", "version keys \\['contract_version'\\] that are not required keys"),
    ("documents/plan/version_keys/schema_version", "r2p-records-v1", "expects schema_version 'r2p-records-v1'"),
    ("documents/plan/enums/base.root_source", "root_source", "names unknown enum 'root_source'"),
    ("documents/run_receipt/items/arms/kind", "set", "has kind 'set'"),
    ("documents/run_receipt/items/arms/optional_keys", ["lifecycle", "accepted"], "both required and optional: \\['accepted'\\]"),
    ("enums/lifecycle", ["exited_after_flight", "exited_after_flight"], "enum 'lifecycle' must be a non-empty list of unique"),
    # value sets base.py declares, and the role names the pass-through tables carry, must be listed exactly
    ("enums/launch_mode", ["livestream", "viz_kit"], "enum 'launch_mode' .* detected against the base adapter's"),
    ("enums/capture_kind", ["automatic", "manual", "photo"], "enum 'capture_kind' .* detected against the base adapter's"),
    ("tables/episode_records/passthrough/required", ["episode_id", "termination_reason", "episode_status"], "detected against the base role names"),
])
def test_load_schema_refuses_inconsistent_specs(mutated_schema, path, value, message):
    # a schema file that breaks a table, pass-through block, document or enum rule is refused at load with the rule named
    with pytest.raises(ValueError, match=message):
        mutated_schema(_set(path, value))


def test_load_schema_refuses_a_passthrough_block_missing_a_key(mutated_schema):
    # a pass-through block must name its source, required columns, digest table, digest column and schema column
    with pytest.raises(ValueError, match="passthrough block lacks \\['header_digest_column'\\]"):
        mutated_schema(lambda doc: doc["tables"]["step_records"]["passthrough"].pop("header_digest_column"))
    assert mutated_schema(lambda doc: None)["schema_version"] == schema.SCHEMA_VERSION
