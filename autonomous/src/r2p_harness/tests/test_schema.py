"""We test the record schema against the real launcher headers and the refusal rules of the validator."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
import getpass
import os

import pytest

from r2p_harness import schema, streams

RUN = Path(os.environ.get("R2P_TEST_PROBE_ROOT") or f"/data/scratch/{getpass.getuser()}/jwst_output/g3_08_probe") / "patched_latest2" / "R2_factoryroot_20261004T022312Z" / "metrics"
TELEMETRY = RUN / "telemetry.csv"
EPISODES = RUN / "episodes.csv"
PAIR = "0123456789abcdef"
HEX64 = "ab" * 32


def _header(path: Path) -> list[str]:
    """We read the first line of a CSV as its column list."""
    with open(path, newline="", encoding="utf-8") as fh:
        return next(csv.reader(fh))


def _rows(path: Path) -> list[dict]:
    """We read every data row of a CSV as dicts of strings."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _step_rows(limit: int | None = None, mode: str = "closed_loop_null") -> list[dict]:
    """We lift real telemetry rows into step_records rows by prefixing the harness columns."""
    rows = _rows(TELEMETRY)
    if limit is not None:
        rows = rows[:limit]
    out = []
    for row in rows:
        out.append({"pair_id": PAIR, "arm": "rasterized", "mode": mode, "action_digest": "a" * 16, "state_digest": "b" * 16, **row})
    return out


def _blank_row(table: str, **values) -> dict:
    """We build a row of empty cells for TABLE and overwrite the given columns."""
    row = {col: "" for col in schema.columns(table)}
    row.update(values)
    return row


def test_schema_version_and_file():
    # the module version equals the file version and the file sits beside the module
    assert schema.SCHEMA_VERSION == "r2p-records-v1"
    assert schema.SCHEMA_PATH.is_file()
    assert schema.load_schema()["schema_version"] == schema.SCHEMA_VERSION


def test_every_table_of_section_seven_is_defined():
    # README section 7 names eight tables and three documents we validate
    assert set(schema.tables()) == {"pair_manifest", "seed_records", "identity_records", "step_records", "episode_records", "frame_records", "divergence", "frame_divergence"}
    assert set(schema.documents()) == {"plan", "run_receipt", "validation_report"}
    for table in schema.tables():
        cols = schema.columns(table)
        assert len(cols) == len(set(cols)), table
        assert set(schema.keys(table)) <= set(cols), table
        assert set(schema.types(table)) <= set(cols), table
        assert cols[0] == "pair_id" or table == "identity_records", table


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
    # README section 7 refuses wrong types, so digests, counts, seeds, launch mode and freeze_check all carry a type
    manifest = schema.types("pair_manifest")
    for column in ("pair_id", "scenario_digest", "renderer_settings_digest"):
        assert manifest[column] == "hex16", column
    for column in ("project_seed", "seed_initial_conditions", "seed_faults", "seed_sensing_noise", "seed_policy_sampling", "launcher_seed", "episodes", "max_steps", "capture_every", "resolution_w", "resolution_h", "pt_spp", "save_mode", "saved_rows", "frame_pairs", "exit_status", "pair_index"):
        assert manifest[column] == "int", column
    assert manifest["launch_mode"] == "launch_mode"
    assert manifest["renderer_code_name"] == "renderer_code_name"
    assert manifest["policy_id"] == "policy_id"
    assert manifest["wall_s"] == "float"
    frame = schema.types("frame_records")
    assert frame["freeze_check"] == "freeze_check"
    assert frame["image_sha256"] == "hex64" and frame["factory_sha256"] == "hex64"
    assert frame["next_action_digest"] == "hex16"
    for column in ("frame_id", "image_bytes", "width", "height", "channels", "samples_per_pixel"):
        assert frame[column] == "int", column
    assert schema.types("divergence")["steps_compared"] == "int"
    assert schema.types("divergence")["telemetry_sha256_a"] == "hex64"
    assert schema.types("frame_divergence")["mean_abs_pixel_diff"] == "float"
    assert schema.types("step_records")["action_digest"] == "hex16"
    assert schema.enum_values("launch_mode") == ["livestream", "viz_kit", "headless_cameras"]
    assert schema.enum_values("freeze_check") == ["passed", "failed_or_incomplete"]
    assert schema.enum_values("renderer_code_name") == ["RealTimePathTracing", "PathTracing"]


def test_seed_records_columns_match_streams():
    # the seed_records table columns are exactly the keys streams.seed_records emits
    assert tuple(schema.columns("seed_records")) == streams.SEED_RECORD_COLUMNS


def test_step_and_episode_prefix_columns():
    # the harness prefixes and the launcher column counts of README section 7
    step = schema.columns("step_records")
    assert step[:5] == ["pair_id", "arm", "mode", "action_digest", "state_digest"]
    assert len(step) == 5 + 72
    assert step[5:14] == ["episode_id", "seed", "step", "dt_s", "phase", "episode_status", "termination_reason", "time_out", "position_x_m"]
    episode = schema.columns("episode_records")
    assert episode[:3] == ["pair_id", "arm", "mode"]
    assert len(episode) == 3 + 45
    assert episode[3:5] == ["episode_id", "seed"]


@pytest.mark.skipif(not TELEMETRY.is_file(), reason=f"real telemetry absent: {TELEMETRY}")
def test_step_records_accept_real_telemetry_header():
    # the 72 telemetry columns are the real header of the latest-code run in the launcher's order
    header = _header(TELEMETRY)
    assert len(header) == 72
    assert schema.columns("step_records")[5:] == header
    print(f"step_records telemetry columns={len(header)} source={TELEMETRY}")


@pytest.mark.skipif(not EPISODES.is_file(), reason=f"real episodes absent: {EPISODES}")
def test_episode_records_accept_real_episodes_header():
    # the 45 episode columns are the real header of the latest-code run
    header = _header(EPISODES)
    assert len(header) == 45
    assert schema.columns("episode_records")[3:] == header


@pytest.mark.skipif(not TELEMETRY.is_file(), reason=f"real telemetry absent: {TELEMETRY}")
def test_validate_table_accepts_real_telemetry_rows():
    # every real row lifted into step_records passes; keys are unique over 300 steps
    rows = _step_rows()
    assert len(rows) == 300
    assert schema.validate_table("step_records", rows) == 300


@pytest.mark.skipif(not TELEMETRY.is_file(), reason=f"real telemetry absent: {TELEMETRY}")
def test_validate_table_holds_both_modes_for_one_arm():
    # README section 5: closed_loop_null rows for every step plus the replay relabeling of the capture-step rows share one table under one arm
    null_rows = _step_rows()
    replay_rows = [dict(row, mode="replay") for row in null_rows if int(row["step"]) % 100 == 0]
    assert len(replay_rows) == 3
    assert schema.validate_table("step_records", null_rows + replay_rows) == 303
    with pytest.raises(ValueError, match="duplicate key"):
        schema.validate_table("step_records", null_rows + [dict(replay_rows[0], mode="closed_loop_null")])


@pytest.mark.skipif(not EPISODES.is_file(), reason=f"real episodes absent: {EPISODES}")
def test_validate_table_accepts_real_episode_rows_in_both_modes():
    # the real episode summary lifted into episode_records passes in one mode and alongside its replay relabeling
    rows = [{"pair_id": PAIR, "arm": "path_traced", "mode": "closed_loop_null", **row} for row in _rows(EPISODES)]
    assert schema.validate_table("episode_records", rows) == len(rows)
    replay = [dict(row, mode="replay") for row in rows]
    assert schema.validate_table("episode_records", rows + replay) == 2 * len(rows)
    with pytest.raises(ValueError, match="duplicate key"):
        schema.validate_table("episode_records", rows + rows)


@pytest.mark.skipif(not TELEMETRY.is_file(), reason=f"real telemetry absent: {TELEMETRY}")
def test_validate_table_refuses_missing_and_extra_column():
    # a dropped telemetry column and an added column are each refused by name
    rows = _step_rows(3)
    del rows[1]["range_m"]
    with pytest.raises(ValueError, match="missing column 'range_m'"):
        schema.validate_table("step_records", rows)
    rows = _step_rows(3)
    rows[2]["render_ms"] = "1"
    with pytest.raises(ValueError, match="unknown column 'render_ms'"):
        schema.validate_table("step_records", rows)


@pytest.mark.skipif(not TELEMETRY.is_file(), reason=f"real telemetry absent: {TELEMETRY}")
def test_validate_table_refuses_duplicate_key_and_bad_types():
    # a repeated (pair_id, arm, mode, episode_id, step), a bad pair_id, a bad arm, a bad digest and a non-integer step are refused
    rows = _step_rows(3)
    rows[2]["step"] = rows[1]["step"]
    with pytest.raises(ValueError, match="duplicate key"):
        schema.validate_table("step_records", rows)
    rows = _step_rows(2)
    rows[0]["pair_id"] = "XYZ"
    with pytest.raises(ValueError, match="expects hex16"):
        schema.validate_table("step_records", rows)
    rows = _step_rows(2)
    rows[0]["arm"] = "realtime"
    with pytest.raises(ValueError, match="expects arm"):
        schema.validate_table("step_records", rows)
    rows = _step_rows(2)
    rows[0]["step"] = "1.0"
    with pytest.raises(ValueError, match="expects int"):
        schema.validate_table("step_records", rows)
    rows = _step_rows(2)
    rows[0]["episode_id"] = ""
    with pytest.raises(ValueError, match="key column 'episode_id' is empty"):
        schema.validate_table("step_records", rows)
    rows = _step_rows(2)
    rows[0]["action_digest"] = HEX64
    with pytest.raises(ValueError, match="column 'action_digest' expects hex16"):
        schema.validate_table("step_records", rows)
    rows = _step_rows(2)
    rows[0]["mode"] = "closed-loop"
    with pytest.raises(ValueError, match="expects mode"):
        schema.validate_table("step_records", rows)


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
    # full sha256 cells, float cells and the new enumerations accept their forms and refuse the wrong ones
    row = _blank_row("frame_divergence", pair_id=PAIR, arm="rasterized", episode_id=1, control_step=0, rasterized_sha256=HEX64, path_traced_sha256=HEX64.upper().lower(), mean_abs_pixel_diff=0.0, mean_intensity_rasterized="12.5", mean_intensity_path_traced="1e-3")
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
    manifest = _blank_row("pair_manifest", pair_id=PAIR, arm="path_traced", launch_mode="livestream", renderer_code_name="PathTracing", saved_rows="300", scenario_digest="c" * 16, policy_id="scripted")
    assert schema.validate_table("pair_manifest", [manifest]) == 1
    manifest["launch_mode"] = "headless"
    with pytest.raises(ValueError, match="column 'launch_mode' expects launch_mode"):
        schema.validate_table("pair_manifest", [manifest])
    manifest["launch_mode"] = "headless_cameras"
    manifest["saved_rows"] = "300.0"
    with pytest.raises(ValueError, match="column 'saved_rows' expects int"):
        schema.validate_table("pair_manifest", [manifest])
    manifest["saved_rows"] = 300
    manifest["scenario_digest"] = HEX64
    with pytest.raises(ValueError, match="column 'scenario_digest' expects hex16"):
        schema.validate_table("pair_manifest", [manifest])
    manifest["scenario_digest"] = "c" * 16
    manifest["renderer_code_name"] = "Iray"
    with pytest.raises(ValueError, match="column 'renderer_code_name' expects renderer_code_name"):
        schema.validate_table("pair_manifest", [manifest])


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


def test_seed_records_table_accepts_streams_output():
    # the real streams output validates as a seed_records table and a duplicated stream is refused
    pid = streams.pair_id(streams.scenario_digest({"a": 1}), "scripted", 0)
    rows = streams.seed_records(50, pid, 0, 600)
    assert schema.validate_table("seed_records", rows) == 4
    with pytest.raises(ValueError, match="duplicate key"):
        schema.validate_table("seed_records", rows + [rows[0]])


def test_validate_document_validation_report():
    # required keys, nested check keys and the status and overall enumerations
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


def test_validate_document_run_receipt_and_unknown():
    # run_receipt requires its arm fields; an unknown document name is refused
    receipt = {k: None for k in ["job_identity", "sacct_rows", "workers_requested", "workers_effective", "gpu_summary", "probe_path", "sampler_path", "harness_identity", "base_identity"]}
    receipt.update({"attempt_id": "r2p_x", "arms": [{"pair_id": PAIR, "arm": "rasterized", "run_id": f"{PAIR}_rasterized", "wall_s": 1.0, "exit_status": 0, "max_rss_kib": 1, "gpu_peak_process_mib": 1, "accepted": True}]})
    schema.validate_document("run_receipt", receipt)
    receipt["arms"] = {"pair_id": PAIR}
    with pytest.raises(ValueError, match="expects a list"):
        schema.validate_document("run_receipt", receipt)
    with pytest.raises(ValueError, match="unknown document"):
        schema.validate_document("arm_receipt", {})
    with pytest.raises(ValueError, match="expected dict"):
        schema.validate_document("run_receipt", [])


def test_validate_document_plan_shape():
    # the plan requires schema_version, never carries mode replay, and its arms and policy obey the enumerations
    pid = "0" * 16
    plan = {
        "attempt_id": "r2p_x", "attempt_root": "/x/r2p_x", "created_utc": "2026-10-04T00:00:00Z", "scenario_id": "s",
        "scenario_digest": pid, "policy": {"policy_id": "scripted", "policy_kind": "scripted", "consumes_images": False},
        "mode": "closed_loop_null", "derivation_version": streams.DERIVATION_VERSION, "schema_version": schema.SCHEMA_VERSION,
        "project_seed": 50, "settings": {"a": 1}, "knob_snapshot": {},
        "pairs": [{"pair_id": pid, "pair_index": 0, "launcher_seed": 1, "seeds": {}, "seed_records": [], "arms": [
            {"arm": "rasterized", "renderer_code_name": "RealTimePathTracing", "run_id": f"{pid}_rasterized", "arm_root": "/x/r2p_x/pairs/0/rasterized"},
            {"arm": "path_traced", "renderer_code_name": "PathTracing", "run_id": f"{pid}_path_traced", "arm_root": "/x/r2p_x/pairs/0/path_traced"},
        ]}],
    }
    assert schema.validate_document("plan", plan) is plan
    bad = json.loads(json.dumps(plan))
    del bad["schema_version"]
    with pytest.raises(ValueError, match="missing required key 'schema_version'"):
        schema.validate_document("plan", bad)
    bad = json.loads(json.dumps(plan))
    bad["mode"] = "replay"
    with pytest.raises(ValueError, match="key 'mode' is 'replay', allowed \\['closed_loop_null', 'closed_loop'\\]"):
        schema.validate_document("plan", bad)
    bad = json.loads(json.dumps(plan))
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
    with pytest.raises(ValueError, match="policy\\[0\\].policy_id is 'random'"):
        schema.validate_document("plan", bad)


def test_load_schema_refuses_unknown_type_and_stray_typed_column(tmp_path, monkeypatch):
    # a schema file naming a type the validator lacks, or typing a column it does not list, is refused at load
    original = schema.SCHEMA_PATH
    doc = json.loads(original.read_text(encoding="utf-8"))
    doc["tables"]["divergence"]["types"]["tolerance"] = "decimal"
    broken = tmp_path / "r2p_v1.json"
    broken.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(schema, "SCHEMA_PATH", broken)
    schema.load_schema.cache_clear()
    try:
        with pytest.raises(ValueError, match="unknown type 'decimal'"):
            schema.load_schema()
        doc = json.loads(original.read_text(encoding="utf-8"))
        doc["tables"]["divergence"]["types"]["render_ms"] = "int"
        broken.write_text(json.dumps(doc), encoding="utf-8")
        schema.load_schema.cache_clear()
        with pytest.raises(ValueError, match="types column 'render_ms' absent"):
            schema.load_schema()
        shutil.copy(original, broken)
        schema.load_schema.cache_clear()
        assert schema.load_schema()["schema_version"] == schema.SCHEMA_VERSION
    finally:
        monkeypatch.setattr(schema, "SCHEMA_PATH", original)
        schema.load_schema.cache_clear()
    assert schema.load_schema()["schema_version"] == schema.SCHEMA_VERSION
