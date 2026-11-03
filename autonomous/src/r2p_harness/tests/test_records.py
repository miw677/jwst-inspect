"""We test the record builders against the real probe runs, the real v1 proof arms and the real v1.1 probe arms on disk, skipping every test whose real artifact is absent and editing no launcher output."""

from __future__ import annotations

import csv
import datetime
import json
import re
import shutil
import subprocess
from pathlib import Path
import getpass
import os

import pytest
from PIL import Image, ImageStat  # an independent RGB mean for the intensity check

from r2p_harness import base, records, schema, streams

PROBE = Path(os.environ.get("R2P_TEST_PROBE_ROOT") or f"/data/scratch/{getpass.getuser()}/jwst_output/g3_08_probe")
# latest-code run: flat metrics/, flat episode_*/step_* archive, 2464x2056 RGBA, 300 rows, steps 0, 100, 200 archived
R2_ROOT = PROBE / "patched_latest2" / "R2_factoryroot_20261004T022312Z"
# older-snapshot run: metrics/<run_id>/metrics, mode_3/episode_*/step_* archive, 1920x1080 RGBA
H_ROOT = PROBE / "headless_cameras" / "20261004T034401Z_10138"
# older-snapshot run with capture off: no capture stream folder and no storage root on disk
NOCAPTURE_ROOT = PROBE / "webrtc" / "probeC2_nocapture_20261003T210604Z"
# older-snapshot run with a retention root: flat metrics/ and a flat episode_*/step_* archive at 1920x1080 under the v1 capture schema
C4_ROOT = PROBE / "webrtc" / "probeC4_group1_cap6_20261003T211203Z"
# older-snapshot run that completed with capture on but whose storage root holds no archived episode folder
Q1_ROOT = PROBE / "old_snapshot" / "Q1_old_cap4_20261003T215438Z"
# the W14 operator-guard flight of change plan section 7: one rasterized arm on the in-tree base that took a base photo request beside its automatic captures
OPERATOR_GUARD_ROOT = Path(os.environ.get("R2P_TEST_OPERATOR_GUARD_ROOT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_probe_v11/operator_guard")
R2_SETTINGS = {"resolution_w": 2464, "resolution_h": 2056, "pt_spp": 128}
H_SETTINGS = {"resolution_w": 1920, "resolution_h": 1080, "pt_spp": 128}
PAIR = "0123456789abcdef"
ARM = "rasterized"
MODE = "closed_loop_null"
# the module's mean is a float64 over the colour channels; an independent PIL band-mean average agrees to rounding only
MEAN_REL_TOLERANCE = 1e-9
HEX64 = 64
# README section 4: an arm root is <attempt_root>/pairs/<pair_id>/<arm>, so the attempt root is its third parent
ATTEMPT_DEPTH = 2
PLAN_FILE = "plan.json"
EXPORTS_DIR = "exports"
# the two cells schema v2 appends to the v1 frame_records columns
NEW_FRAME_COLUMNS = ["captured_at", "capture_kind"]

needs_r2 = pytest.mark.skipif(not R2_ROOT.is_dir(), reason=f"real latest-code run absent: {R2_ROOT}")
needs_h = pytest.mark.skipif(not H_ROOT.is_dir(), reason=f"real older-snapshot run absent: {H_ROOT}")
needs_nocapture = pytest.mark.skipif(not NOCAPTURE_ROOT.is_dir(), reason=f"real capture-off run absent: {NOCAPTURE_ROOT}")
needs_c4 = pytest.mark.skipif(not C4_ROOT.is_dir(), reason=f"real older retention-root run absent: {C4_ROOT}")
needs_q1 = pytest.mark.skipif(not Q1_ROOT.is_dir(), reason=f"real archive-less run absent: {Q1_ROOT}")
needs_sha256sum = pytest.mark.skipif(shutil.which("sha256sum") is None, reason="sha256sum not on PATH")


@pytest.fixture(autouse=True)
def clean_knobs(monkeypatch):
    """We clear the image knobs so each test starts from the documented defaults."""
    for name in ("R2P_IMAGE_STATS", "R2P_SATURATION_LEVEL"):
        monkeypatch.delenv(name, raising=False)


def _sha256sum(path: Path) -> str:
    """We ask the system sha256sum for the digest of PATH so the test does not share code with the module."""
    out = subprocess.run(["sha256sum", path.as_posix()], capture_output=True, text=True, check=True).stdout
    return out.split()[0]


def _rgb_mean(path: Path) -> float:
    """We compute the colour-channel mean of PATH through PIL band statistics, a different path from the module's numpy reduction, dropping alpha without blending."""
    with Image.open(path) as im:
        band_means = ImageStat.Stat(im.convert("RGB")).mean
    return sum(band_means) / len(band_means)


def _by_step(rows: list[dict]) -> dict:
    """We index step rows by (episode_id, step)."""
    return {(str(r["episode_id"]), int(r["step"])): r for r in rows}


def _frames_by(rows: list[dict]) -> dict:
    """We index frame rows by (control_step, renderer_label)."""
    return {(r["control_step"], r["renderer_label"]): r for r in rows}


def _raw_csv(path: Path) -> tuple[list[str], list[dict]]:
    """We read a launcher CSV with the csv module alone, the independent reference for the header and every cell string."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    return rows[0], [dict(zip(rows[0], values)) for values in rows[1:]]


def _attempt_of(arm_root: Path) -> Path:
    """We return the attempt root above an arm root laid out as pairs/<pair_id>/<arm>."""
    return arm_root.parents[ATTEMPT_DEPTH]


def _plan_doc(arm_root: Path) -> dict:
    """We read the real plan.json of the attempt that holds ARM_ROOT as plain JSON, since a v1 plan no longer loads through the harness."""
    return json.loads((_attempt_of(arm_root) / PLAN_FILE).read_text(encoding="utf-8"))


def _arrange_harness_layout(tmp_path: Path, source_root: Path, run_id: str, storage_source: Path | None = None, step_names: list[str] | None = None) -> Path:
    """We arrange a real run into the README section 4 arm layout by copying its metrics and linking its image archive whole, or step folder by step folder when STEP_NAMES is given."""
    source = records.find_run_dir(source_root)
    arm_root = tmp_path / "pairs" / PAIR / ARM
    run_dir = arm_root / "run" / run_id
    run_dir.mkdir(parents=True)
    shutil.copytree(source["metrics"], run_dir / "metrics")
    storage = run_dir / "group2_capture"
    if step_names is None:
        storage.symlink_to(storage_source or source["storage_root"], target_is_directory=True)
    else:
        # a real folder holding links to real step folders resolves to a different path than the recorded root, as a copied arm root does
        episode = storage / source["episode_dirs"][0].name
        episode.mkdir(parents=True)
        for step_dir in source["step_dirs"]:
            if step_dir.name in step_names:
                (episode / step_dir.name).symlink_to(step_dir, target_is_directory=True)
    # a hidden folder holding a stray status.json must not count as a second metrics directory
    hidden = arm_root / ".scratch"
    hidden.mkdir()
    shutil.copy(source["status"], hidden / "status.json")
    return arm_root


@needs_r2
def test_find_run_dir_flat_layout():
    # the latest-code run keeps metrics/ at the root and archives episode_*/step_* directly under group2_capture
    run = records.find_run_dir(R2_ROOT)
    assert run["layout"] == "flat"
    assert run["metrics"] == R2_ROOT / "metrics"
    assert run["status"] == R2_ROOT / "metrics" / "status.json"
    assert run["telemetry"].is_file() and run["episodes"].is_file() and run["manifest"].is_file()
    assert run["capture_dir"].parent == run["metrics"] and run["capture_dir"].name.startswith("group2_capture_")
    assert run["capture_run_id"] == run["capture_dir"].name
    assert run["frames"].is_file() and run["transitions"].is_file()
    assert run["storage_root"] == R2_ROOT / "group2_capture"
    assert run["archive_layout"] == "flat"
    assert [d.name for d in run["step_dirs"]] == ["step_00000000", "step_00000100", "step_00000200"]
    assert all(d.parent.parent == run["storage_root"] for d in run["step_dirs"])
    assert len(run["episode_dirs"]) == 1 and run["episode_dirs"][0].name.startswith("episode_")
    assert run["run_id"] == json.loads(run["status"].read_text(encoding="utf-8"))["run_id"]
    assert run["state"] == "completed" and run["saved_rows"] == 300
    # every path came from the run's own manifest, and the older capture schema commits no manual photo
    assert run["found"]["telemetry"] == "manifest" and run["found"]["capture_stream"] == "manifest"
    assert run["manual_frames"] == []
    manifest = json.loads(run["manifest"].read_text(encoding="utf-8"))
    assert run["telemetry_schema"] == manifest["telemetry_schema"] and run["episode_schema"] == manifest["episode_schema"]
    # every archived frame.json names the capture stream folder and its own episode folder, the identity the module checks
    for step_dir in run["step_dirs"]:
        frame = json.loads((step_dir / "frame.json").read_text(encoding="utf-8"))
        assert frame["run_id"] == run["capture_run_id"] and frame["episode_key"] == step_dir.parent.name


@needs_h
def test_find_run_dir_nested_layout_with_mode_folder():
    # the older run nests metrics/<run_id>/metrics and archives under mode_3/; no sibling exists, so the storage root is the recorded one outside the run directory
    run = records.find_run_dir(H_ROOT)
    assert run["layout"] == "nested"
    assert run["metrics"].parent.parent == H_ROOT / "metrics"
    assert not (run["metrics"].parent / "group2_capture").exists()
    assert run["storage_root"] == H_ROOT / "group2_capture"
    assert run["found"]["image_root"].startswith("manifest_outside")
    assert run["archive_layout"] == "mode"
    assert [d.name for d in run["step_dirs"]] == ["step_00000000", "step_00000100", "step_00000200"]
    assert all(d.parent.parent.name == "mode_3" for d in run["step_dirs"])
    assert run["saved_rows"] == 300


@needs_r2
def test_find_run_dir_harness_layout(tmp_path):
    # the README section 4 layout run/<run_id>/metrics beside run/<run_id>/group2_capture resolves, and hidden folders are skipped
    source = records.find_run_dir(R2_ROOT)
    arm_root = _arrange_harness_layout(tmp_path, R2_ROOT, f"{PAIR}_{ARM}")
    run = records.find_run_dir(arm_root)
    assert run["layout"] == "harness"
    assert run["metrics"] == arm_root / "run" / f"{PAIR}_{ARM}" / "metrics"
    assert run["storage_root"] == arm_root / "run" / f"{PAIR}_{ARM}" / "group2_capture"
    assert run["storage_root"].resolve() == source["storage_root"].resolve()
    # the copied manifest names the original paths, so the output map takes the same basename inside this run directory
    assert run["found"]["telemetry"] == "basename" and run["found"]["capture_stream"] == "basename" and run["found"]["image_root"].startswith("basename")
    assert len(run["step_dirs"]) == 3
    assert all(arm_root in d.parents for d in run["step_dirs"])
    frames = records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS, image_root=tmp_path)
    assert len(frames) == 6
    for row in frames:
        assert not Path(row["image_path"]).is_absolute()
        assert row["image_path"].startswith(f"pairs/{PAIR}/{ARM}/run/{PAIR}_{ARM}/group2_capture/episode_")
        assert (tmp_path / row["image_path"]).is_file()


@needs_r2
def test_relabel_frame_rows_equals_a_second_frame_records_pass():
    # collect relabels the plan-mode frame rows as the replay rows, which must equal a fresh replay pass over the same archive field for field
    run = records.find_run_dir(R2_ROOT)
    null = records.frame_records(PAIR, ARM, MODE, run, R2_SETTINGS)
    replay = records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)
    relabelled = records.relabel_frame_rows(null, "replay")
    assert relabelled == replay and len(relabelled) == len(null) == 6
    assert {row["mode"] for row in null} == {MODE} and all(new is not old for new, old in zip(relabelled, null))
    with pytest.raises(ValueError, match="no frame rows"):
        records.relabel_frame_rows([], "replay")
    with pytest.raises(ValueError, match="relabel_frame_rows expects mode in"):
        records.relabel_frame_rows(null, "open_loop")
    with pytest.raises(ValueError, match=r"rows of one arm and one mode expected"):
        records.relabel_frame_rows(null + replay, "replay")
    with pytest.raises(ValueError, match="relabel_frame_rows row 0 expects a 16 hex pair_id"):
        records.relabel_frame_rows([{**null[0], "pair_id": "x"}], "replay")


@needs_r2
def test_find_run_dir_accepts_copied_arm_root_beside_original(tmp_path):
    # a copied arm root keeps the original absolute image_root in status.json; the sibling archive is used because its frame.json files name this capture stream
    source = records.find_run_dir(R2_ROOT)
    arm_root = _arrange_harness_layout(tmp_path, R2_ROOT, f"{PAIR}_{ARM}", step_names=[d.name for d in source["step_dirs"]])
    run = records.find_run_dir(arm_root)
    recorded_root = Path(json.loads(run["status"].read_text(encoding="utf-8"))["image_root"])
    assert recorded_root.is_dir() and recorded_root.resolve() != run["storage_root"].resolve()
    assert run["storage_root"] == arm_root / "run" / f"{PAIR}_{ARM}" / "group2_capture"
    assert [d.name for d in run["step_dirs"]] == ["step_00000000", "step_00000100", "step_00000200"]
    frames = records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)
    assert len(frames) == 6
    assert all(row["image_path"].startswith(f"pairs/{PAIR}/{ARM}/run/{PAIR}_{ARM}/group2_capture/episode_") for row in frames)
    assert all((tmp_path / row["image_path"]).is_file() for row in frames)
    assert [int(r["step"]) for r in records.step_records(PAIR, ARM, "replay", run).rows] == [100, 200]


@needs_r2
@needs_h
def test_find_run_dir_refuses_foreign_archive(tmp_path):
    # a sibling group2_capture whose frame.json files name another capture stream is another run's archive, not a silent choice
    arm_root = _arrange_harness_layout(tmp_path, R2_ROOT, f"{PAIR}_{ARM}", storage_source=H_ROOT / "group2_capture")
    with pytest.raises(ValueError, match="holds another run's archive"):
        records.find_run_dir(arm_root)


@needs_nocapture
def test_find_run_dir_refuses_capture_off_run():
    # a run without a capture stream folder yields no frame records and is refused with what the output map found
    with pytest.raises(ValueError, match="no capture stream folder holding frames.jsonl and transitions.jsonl .* capture_stream=missing"):
        records.find_run_dir(NOCAPTURE_ROOT)


def test_find_run_dir_refuses_empty_and_missing_roots(tmp_path):
    # no status.json means no run; a missing directory is named
    with pytest.raises(ValueError, match="expected exactly one status.json"):
        records.find_run_dir(tmp_path)
    with pytest.raises(FileNotFoundError, match="not a directory"):
        records.find_run_dir(tmp_path / "absent")


@needs_r2
def test_read_csv_rows_keeps_launcher_strings():
    # every cell stays the exact string the recorder wrote, including the float32 dt_s and the Python bool spellings
    rows = records.read_csv_rows(R2_ROOT / "metrics" / "telemetry.csv")
    assert len(rows) == 300
    assert len(rows[0]) == 72
    assert rows[0]["step"] == "1" and rows[-1]["step"] == "300"
    assert rows[0]["dt_s"] == "0.10000000149011612"
    assert rows[0]["time_out"] == "False"
    assert rows[0]["hover_position_error_m"] == "nan"
    with open(R2_ROOT / "metrics" / "telemetry.csv", newline="", encoding="utf-8") as fh:
        raw = list(csv.reader(fh))
    assert list(rows[0]) == raw[0]
    assert list(rows[99].values()) == raw[100]


def test_read_csv_rows_refuses_bad_files(tmp_path):
    # the parser refuses a header-less file and a ragged row with the line that broke; these are parser inputs, not launcher output
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no header row"):
        records.read_csv_rows(empty)
    ragged = tmp_path / "ragged.csv"
    ragged.write_text("a,b\n1,2\n3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 3 has 1 cells"):
        records.read_csv_rows(ragged)
    with pytest.raises(FileNotFoundError):
        records.read_csv_rows(tmp_path / "absent.csv")


@needs_r2
def test_read_jsonl_real_streams_and_refusals(tmp_path):
    # the capture streams hold one object per captured frame; the parser refuses non-object lines and broken JSON
    run = records.find_run_dir(R2_ROOT)
    frames = records.read_jsonl(run["frames"])
    transitions = records.read_jsonl(run["transitions"])
    assert [f["control_step"] for f in frames] == [0, 100, 200]
    assert [t["frame_id"] for t in transitions] == [0, 1, 2]
    assert all(t["next_telemetry"]["step"] == t["control_step"] + 1 for t in transitions)
    assert all(f["image_storage"]["archive_selected"] is True for f in frames)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"a": 1}\n[1, 2]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2 is a list"):
        records.read_jsonl(bad)
    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"a": 1}\n{"a": \n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2 is not JSON"):
        records.read_jsonl(broken)


@needs_r2
def test_digests_follow_the_contract():
    # digests are the first 16 hex of sha256 over the pipe-joined original strings of the role columns, and a missing column is refused
    rows = records.read_csv_rows(R2_ROOT / "metrics" / "telemetry.csv")
    row = rows[0]
    action = records.action_digest(row)
    state = records.state_digest(row)
    assert action == streams.digest16("|".join(row[c] for c in records.ACTION_COLUMNS))
    assert state == streams.digest16("|".join(row[c] for c in records.STATE_COLUMNS))
    # the digest columns are the base roles under their v1 names, so v1 digests keep their values
    assert records.ACTION_COLUMNS == base.ACTION_ROLES and records.STATE_COLUMNS == base.STATE_ROLES
    assert len(records.ACTION_COLUMNS) == 6 and len(records.STATE_COLUMNS) == 13
    assert set(records.ACTION_COLUMNS) | set(records.STATE_COLUMNS) <= set(base.TELEMETRY_ROLES)
    assert records.action_digest(row, list(records.ACTION_COLUMNS)) == action
    assert records.action_digest(rows[1]) != action and records.state_digest(rows[1]) != state
    assert records.action_digest(dict(row)) == action
    partial = {k: v for k, v in row.items() if k != "commanded_torque_z_normalized"}
    with pytest.raises(ValueError, match="commanded_torque_z_normalized"):
        records.action_digest(partial)
    with pytest.raises(ValueError, match="expects a dict"):
        records.state_digest(["x"])


@needs_r2
def test_step_records_latest_run():
    # one record per telemetry row, the harness prefix then the launcher header verbatim, launcher strings untouched, digests consistent
    run = records.find_run_dir(R2_ROOT)
    table = records.step_records(PAIR, ARM, MODE, run)
    header, raw = _raw_csv(run["telemetry"])
    rows = table.rows
    assert len(rows) == 300
    assert table.header == header and len(header) == 72
    assert table.header_sha256 == base.header_sha256(header)
    assert table.roles == {role: role for role in base.TELEMETRY_ROLES}
    assert table.source == run["telemetry"] and table.schema == run["telemetry_schema"]
    assert all(list(r) == schema.columns("step_records", header) for r in rows)
    assert {(r["pair_id"], r["arm"], r["mode"]) for r in rows} == {(PAIR, ARM, MODE)}
    for built, original in zip(rows, raw):
        assert {k: built[k] for k in original} == original
        assert built["action_digest"] == records.action_digest(original)
        assert built["state_digest"] == records.state_digest(original)
    assert rows[0]["dt_s"] == "0.10000000149011612"
    assert [int(r["step"]) for r in rows] == list(range(1, 301))
    schema.validate_table("step_records", rows, passthrough=table.header)


@needs_h
def test_step_records_older_run():
    # the older recorder wrote the same 72-column header, so the older run builds the same table shape and the same header digest
    run = records.find_run_dir(H_ROOT)
    table = records.step_records(PAIR, "path_traced", MODE, run)
    assert len(table.rows) == 300
    assert list(table.rows[0]) == schema.columns("step_records", table.header)
    assert table.rows[0]["arm"] == "path_traced"
    assert table.header == _raw_csv(run["telemetry"])[0]


@needs_r2
def test_episode_records_latest_run():
    # one record per episodes.csv row with the 45 launcher columns after the three harness columns
    run = records.find_run_dir(R2_ROOT)
    table = records.episode_records(PAIR, ARM, MODE, run)
    rows = table.rows
    assert len(rows) == 1
    header, raw = _raw_csv(run["episodes"])
    assert table.header == header and table.header_sha256 == base.header_sha256(header)
    assert table.roles == {role: role for role in base.EPISODE_ROLES}
    assert list(rows[0]) == schema.columns("episode_records", header)
    assert len(rows[0]) == 3 + 45
    assert {k: rows[0][k] for k in raw[0]} == raw[0]
    assert rows[0]["episode_id"] == "1" and rows[0]["steps"] == "300" and rows[0]["episode_status"] == "completed"
    assert rows[0]["partial"] == "False"
    schema.validate_table("episode_records", rows, passthrough=table.header)


@needs_r2
def test_records_refuse_bad_labels():
    # a malformed pair id, an unknown arm and an unknown mode are refused before any file is read
    run = records.find_run_dir(R2_ROOT)
    with pytest.raises(ValueError, match="16 hex pair_id"):
        records.step_records("xyz", ARM, MODE, run)
    with pytest.raises(ValueError, match="expects arm in"):
        records.episode_records(PAIR, "rgb", MODE, run)
    with pytest.raises(ValueError, match="expects mode in"):
        records.frame_records(PAIR, ARM, "open_loop", run, R2_SETTINGS)
    with pytest.raises(ValueError, match="settings lacks 'pt_spp'"):
        records.frame_records(PAIR, ARM, MODE, run, {"resolution_w": 2464, "resolution_h": 2056})


@needs_r2
@needs_sha256sum
def test_frame_records_latest_run():
    # two rows per committed step, digests equal to sha256sum, sizes from PIL, RGB means equal to an independent PIL band mean, and the cross-links
    run = records.find_run_dir(R2_ROOT)
    steps = _by_step(records.step_records(PAIR, ARM, MODE, run).rows)
    rows = records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)
    assert len(rows) == 6
    assert all(list(r) == schema.columns("frame_records") for r in rows)
    assert [(r["control_step"], r["renderer_label"]) for r in rows] == [(s, label) for s in (0, 100, 200) for label in ("rasterized", "path_traced")]
    by = _frames_by(rows)
    for row in rows:
        image = R2_ROOT / row["image_path"]
        assert not Path(row["image_path"]).is_absolute() and image.is_file()
        assert image.name == ("rgb_rt.png" if row["renderer_label"] == "rasterized" else "rgb_pt.png")
        assert row["image_sha256"] == _sha256sum(image)
        assert row["image_bytes"] == image.stat().st_size
        assert (row["width"], row["height"], row["channels"]) == (2464, 2056, 4)
        assert row["mean_intensity"] == pytest.approx(_rgb_mean(image), rel=MEAN_REL_TOLERANCE)
        assert row["freeze_check"] == "passed"
        assert len(row["factory_sha256"]) == HEX64 and len(row["inspector_spec_sha256"]) == HEX64
        # episode_id is the launcher's string, the same key type step_records and episode_records carry
        assert row["pair_id"] == PAIR and row["arm"] == ARM and row["mode"] == "replay" and row["episode_id"] == "1"
        assert row["frame_id"] == row["control_step"] // 100
        assert row["sim_time_s"] == pytest.approx(row["control_step"] * 0.1)
        assert 0.0 <= row["saturated_fraction"] <= 1.0
        next_row = steps[(row["episode_id"], row["control_step"] + 1)]
        assert row["next_action_digest"] == records.action_digest(next_row)
        # the GitLab-era capture writes neither stamp, so both cells stay empty
        assert row["captured_at"] == "" and row["capture_kind"] == ""
    assert by[(0, "rasterized")]["renderer_code_name"] == "RealTimePathTracing"
    assert by[(0, "path_traced")]["renderer_code_name"] == "PathTracing"
    assert by[(0, "rasterized")]["samples_per_pixel"] == ""
    assert by[(0, "path_traced")]["samples_per_pixel"] == 128
    assert by[(0, "rasterized")]["mean_intensity"] != by[(0, "path_traced")]["mean_intensity"]
    assert by[(0, "rasterized")]["telemetry_step_match"] == ""
    assert by[(100, "rasterized")]["telemetry_step_match"] == "true"
    assert by[(100, "path_traced")]["telemetry_step_match"] == "true"
    assert by[(200, "rasterized")]["telemetry_step_match"] == "true"
    assert by[(200, "path_traced")]["telemetry_step_match"] == "true"
    assert by[(0, "rasterized")]["image_sha256"] != by[(0, "path_traced")]["image_sha256"]
    assert run["manual_frames"] == []
    schema.validate_table("frame_records", rows)


@needs_r2
def test_frame_records_share_one_key_type_with_step_and_episode_records():
    # the three tables of one arm join in memory on episode_id without a type cast
    run = records.find_run_dir(R2_ROOT)
    frames = records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)
    steps = records.step_records(PAIR, ARM, "replay", run).rows
    episodes = records.episode_records(PAIR, ARM, "replay", run).rows
    frame_ids = {r["episode_id"] for r in frames}
    assert frame_ids == {r["episode_id"] for r in steps} == {r["episode_id"] for r in episodes} == {"1"}
    assert all(type(r["episode_id"]) is str for r in frames + steps + episodes)
    joined = {(r["episode_id"], int(r["step"])): r for r in steps}
    assert all((r["episode_id"], r["control_step"]) in joined for r in frames if r["control_step"] >= 1)


@needs_h
@needs_sha256sum
def test_frame_records_older_run():
    # the older capture schema lacks renderer tokens, spp, the spec hash and the capture stamps, which stay empty, while every cross-link still holds
    run = records.find_run_dir(H_ROOT)
    steps = _by_step(records.step_records(PAIR, ARM, MODE, run).rows)
    rows = records.frame_records(PAIR, ARM, "replay", run, H_SETTINGS)
    assert len(rows) == 6
    by = _frames_by(rows)
    for row in rows:
        image = H_ROOT / row["image_path"]
        assert image.is_file() and "mode_3" in row["image_path"]
        assert row["image_sha256"] == _sha256sum(image)
        assert (row["width"], row["height"], row["channels"]) == (1920, 1080, 4)
        assert row["mean_intensity"] == pytest.approx(_rgb_mean(image), rel=MEAN_REL_TOLERANCE)
        assert row["renderer_code_name"] == "" and row["samples_per_pixel"] == "" and row["inspector_spec_sha256"] == ""
        assert row["captured_at"] == "" and row["capture_kind"] == ""
        assert len(row["factory_sha256"]) == HEX64
        assert row["next_action_digest"] == records.action_digest(steps[("1", row["control_step"] + 1)])
    assert by[(0, "path_traced")]["telemetry_step_match"] == ""
    assert by[(100, "path_traced")]["telemetry_step_match"] == "true"
    assert by[(200, "rasterized")]["telemetry_step_match"] == "true"
    assert by[(0, "rasterized")]["mean_intensity"] != by[(0, "path_traced")]["mean_intensity"]


@needs_r2
def test_frame_records_image_knobs(monkeypatch):
    # stats off leaves the two statistic cells empty; a saturation level of zero marks every pixel saturated
    run = records.find_run_dir(R2_ROOT)
    monkeypatch.setenv("R2P_IMAGE_STATS", "0")
    rows = records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)
    assert all(r["mean_intensity"] == "" and r["saturated_fraction"] == "" for r in rows)
    assert all(len(r["image_sha256"]) == HEX64 for r in rows)
    monkeypatch.setenv("R2P_IMAGE_STATS", "1")
    monkeypatch.setenv("R2P_SATURATION_LEVEL", "0")
    rows = records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)
    assert all(r["saturated_fraction"] == 1.0 for r in rows)
    monkeypatch.setenv("R2P_SATURATION_LEVEL", "250")
    rows = records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)
    assert all(0.0 < r["saturated_fraction"] < 1.0 for r in rows)


@needs_r2
def test_frame_records_refuses_configuration_mismatch():
    # a configured resolution or spp that differs from what the run recorded is refused with both values named
    run = records.find_run_dir(R2_ROOT)
    with pytest.raises(ValueError, match="configured"):
        records.frame_records(PAIR, ARM, "replay", run, {"resolution_w": 1920, "resolution_h": 1080, "pt_spp": 128})
    with pytest.raises(ValueError, match="samples_per_pixel=128, configured pt_spp=64"):
        records.frame_records(PAIR, ARM, "replay", run, {"resolution_w": 2464, "resolution_h": 2056, "pt_spp": 64})


@needs_r2
def test_frame_and_replay_records_refuse_partially_archived_capture(tmp_path):
    # frames.jsonl commits three frames while the arranged archive holds two real step folders, the shape of a pruned or interval-thinned archive; every archive-derived table refuses it
    arm_root = _arrange_harness_layout(tmp_path, R2_ROOT, f"{PAIR}_{ARM}", step_names=["step_00000000", "step_00000100"])
    run = records.find_run_dir(arm_root)
    assert [d.name for d in run["step_dirs"]] == ["step_00000000", "step_00000100"]
    expected = "commits 3 frames but the archive under .* holds 2; committed frames with no archived step folder .*\\(2, 200, True\\)"
    with pytest.raises(ValueError, match=expected):
        records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)
    with pytest.raises(ValueError, match=expected):
        records.step_records(PAIR, ARM, "replay", run)
    with pytest.raises(ValueError, match=expected):
        records.episode_records(PAIR, ARM, "replay", run)
    # the closed-loop tables come from telemetry.csv and episodes.csv alone and still build
    assert len(records.step_records(PAIR, ARM, MODE, run).rows) == 300
    assert len(records.episode_records(PAIR, ARM, MODE, run).rows) == 1


@needs_r2
@needs_h
def test_frame_records_refuses_transition_telemetry_mismatch():
    # the older run's real transitions.jsonl names the same frame ids and steps as the latest run but records a different flight, so its actions do not match the latest telemetry
    run = dict(records.find_run_dir(R2_ROOT))
    run["transitions"] = records.find_run_dir(H_ROOT)["transitions"]
    with pytest.raises(ValueError, match="commanded_action differs from telemetry row step=1"):
        records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)


@needs_r2
def test_step_records_replay_subset_latest_run():
    # replay rows exist only at archived capture steps that have a telemetry row, closed_loop_null rows at every step, and the mode column separates them
    run = records.find_run_dir(R2_ROOT)
    full = _by_step(records.step_records(PAIR, ARM, MODE, run).rows)
    table = records.step_records(PAIR, ARM, "replay", run)
    replay = table.rows
    assert [int(r["step"]) for r in replay] == [100, 200]
    assert {r["mode"] for r in replay} == {"replay"}
    assert all(list(r) == schema.columns("step_records", table.header) for r in replay)
    for row in replay:
        original = full[("1", int(row["step"]))]
        assert {k: v for k, v in row.items() if k != "mode"} == {k: v for k, v in original.items() if k != "mode"}
    frames = records.frame_records(PAIR, ARM, "replay", run, R2_SETTINGS)
    assert {int(r["step"]) for r in replay} == {r["control_step"] for r in frames} - {0}
    schema.validate_table("step_records", replay, passthrough=table.header)


@needs_r2
def test_episode_records_replay_subset_latest_run():
    # the one episode owns every archived capture step, so the replay episode table is that episode relabeled
    run = records.find_run_dir(R2_ROOT)
    rows = records.episode_records(PAIR, ARM, "replay", run).rows
    assert len(rows) == 1 and rows[0]["mode"] == "replay" and rows[0]["episode_id"] == "1"
    original = records.episode_records(PAIR, ARM, MODE, run).rows[0]
    assert {k: v for k, v in rows[0].items() if k != "mode"} == {k: v for k, v in original.items() if k != "mode"}


@needs_h
def test_step_records_replay_subset_older_run():
    # the mode_3 archive of the older run yields the same two replay steps
    run = records.find_run_dir(H_ROOT)
    replay = records.step_records(PAIR, "path_traced", "replay", run).rows
    assert [int(r["step"]) for r in replay] == [100, 200]
    assert {r["mode"] for r in replay} == {"replay"} and {r["arm"] for r in replay} == {"path_traced"}


@needs_r2
def test_frame_records_default_image_root_is_attempt_root(tmp_path):
    # without an explicit root, an arm root laid out as pairs/<pair_id>/<arm> yields paths relative to the attempt root, and a bare run root yields paths relative to itself
    arm_root = _arrange_harness_layout(tmp_path, R2_ROOT, f"{PAIR}_{ARM}")
    rows = records.frame_records(PAIR, ARM, "replay", records.find_run_dir(arm_root), R2_SETTINGS)
    assert len(rows) == 6
    for row in rows:
        assert row["image_path"].startswith(f"pairs/{PAIR}/{ARM}/run/{PAIR}_{ARM}/group2_capture/episode_")
        assert (tmp_path / row["image_path"]).is_file()
    bare = records.frame_records(PAIR, ARM, "replay", records.find_run_dir(R2_ROOT), R2_SETTINGS)
    assert all(r["image_path"].startswith("group2_capture/episode_") and (R2_ROOT / r["image_path"]).is_file() for r in bare)


@needs_c4
@needs_sha256sum
def test_find_run_dir_older_code_flat_layout():
    # the older code with a retention root archives flat episode_*/step_* folders at 1920x1080 under the v1 capture schema, and every cross-link still holds
    run = records.find_run_dir(C4_ROOT)
    assert run["layout"] == "flat" and run["archive_layout"] == "flat"
    assert run["storage_root"] == C4_ROOT / "group2_capture"
    assert [d.name for d in run["step_dirs"]] == ["step_00000000", "step_00000100", "step_00000200"]
    steps = _by_step(records.step_records(PAIR, "path_traced", MODE, run).rows)
    rows = records.frame_records(PAIR, "path_traced", MODE, run, H_SETTINGS)
    assert len(rows) == 6
    for row in rows:
        image = C4_ROOT / row["image_path"]
        assert image.is_file() and row["image_sha256"] == _sha256sum(image)
        assert (row["width"], row["height"], row["channels"]) == (1920, 1080, 4)
        assert row["renderer_code_name"] == "" and row["samples_per_pixel"] == "" and row["inspector_spec_sha256"] == ""
        assert row["next_action_digest"] == records.action_digest(steps[("1", row["control_step"] + 1)])
    by = _frames_by(rows)
    assert by[(100, "rasterized")]["telemetry_step_match"] == "true" and by[(200, "path_traced")]["telemetry_step_match"] == "true"
    assert [int(r["step"]) for r in records.step_records(PAIR, "path_traced", "replay", run).rows] == [100, 200]


@needs_q1
def test_find_run_dir_refuses_run_without_archived_steps():
    # Q1 completed with capture on and committed three frames marked archive_selected, but its storage root holds no episode folder, so no frame record can be built from it
    with pytest.raises(ValueError, match="holds no episode_"):
        records.find_run_dir(Q1_ROOT)
    capture_dirs = sorted((Q1_ROOT / "metrics").glob("group2_capture_*"))
    assert len(capture_dirs) == 1
    committed = records.read_jsonl(capture_dirs[0] / "frames.jsonl")
    assert len(committed) == 3 and all(f["image_storage"]["archive_selected"] is True for f in committed)


def test_find_run_dir_probe_livestream_renamed_capture_folder(probe_arm_roots):
    # the in-tree base names its capture stream capture_<hex12>, found through the arm's own manifest with no name pattern
    arm_root = probe_arm_roots["livestream"]
    run = records.find_run_dir(arm_root)
    manifest = json.loads(run["manifest"].read_text(encoding="utf-8"))
    recorded = Path(manifest["runtime"]["group2_capture"]["output"])
    assert run["layout"] == "harness"
    assert run["capture_dir"] == run["metrics"] / recorded.name
    assert run["capture_dir"].name.startswith("capture_") and not run["capture_dir"].name.startswith("group2_capture_")
    assert run["found"]["capture_stream"] == "manifest" and run["found"]["telemetry"] == "manifest"
    assert run["storage_root"] == Path(manifest["runtime"]["group2_capture"]["image_storage_root"])
    assert [d.name for d in run["step_dirs"]] == ["step_00000000", "step_00000100", "step_00000200"]
    assert run["state"] == "completed" and run["saved_rows"] == 300
    assert run["telemetry_schema"] == manifest["telemetry_schema"] == "jwst-telemetry-v11"
    assert run["episode_schema"] == manifest["episode_schema"] == "jwst-episode-metrics-v12"
    assert run["manual_frames"] == []


def test_find_run_dir_refuses_probe_headless_capture_disabled(probe_arm_roots):
    # the headless_cameras route of the in-tree base flies without capture, which the base records in the manifest and the reader names
    arm_root = probe_arm_roots["headless_cameras"]
    manifest = json.loads(next(arm_root.glob("run/*/metrics/manifest.json")).read_text(encoding="utf-8"))
    assert manifest["config"]["capture"]["enabled"] is False and manifest["runtime"].get("group2_capture") is None
    with pytest.raises(ValueError, match="without capture \\(output map capture_stream=capture_disabled\\)"):
        records.find_run_dir(arm_root)


def test_step_and_episode_records_probe_livestream(probe_arm_roots):
    # the in-tree base's 86-column telemetry and 61-column episode tables pass through verbatim after the harness prefix
    arm_root = probe_arm_roots["livestream"]
    pair_id = arm_root.parent.name
    mode = _plan_doc(arm_root)["mode"]
    run = records.find_run_dir(arm_root)
    steps = records.step_records(pair_id, "rasterized", mode, run)
    header, raw = _raw_csv(run["telemetry"])
    assert len(steps.rows) == 300 and len(header) == 86
    assert steps.header == header and steps.header_sha256 == base.header_sha256(header)
    assert steps.schema == "jwst-telemetry-v11" and steps.roles == {role: role for role in base.TELEMETRY_ROLES}
    assert all(len(row) == 5 + 86 and list(row) == schema.columns("step_records", header) for row in steps.rows)
    for built, original in zip(steps.rows, raw):
        assert {k: built[k] for k in original} == original
        assert built["action_digest"] == streams.digest16("|".join(original[c] for c in base.ACTION_ROLES))
        assert built["state_digest"] == streams.digest16("|".join(original[c] for c in base.STATE_ROLES))
    episodes = records.episode_records(pair_id, "rasterized", mode, run)
    episode_header, episode_raw = _raw_csv(run["episodes"])
    assert len(episodes.rows) == 1 and len(episode_header) == 61
    assert episodes.header == episode_header and episodes.schema == "jwst-episode-metrics-v12"
    assert len(episodes.rows[0]) == 3 + 61 and {k: episodes.rows[0][k] for k in episode_raw[0]} == episode_raw[0]
    # the replay subset of the in-tree run is the two archived capture steps with a telemetry row
    assert [int(r["step"]) for r in records.step_records(pair_id, "rasterized", "replay", run).rows] == [100, 200]


@needs_sha256sum
def test_frame_records_probe_livestream_capture_stamps(probe_arm_roots):
    # every automatic frame of the in-tree base carries its wall-clock request start and kind, equal in frames.jsonl and frame.json, with the v1 cross-links intact
    arm_root = probe_arm_roots["livestream"]
    pair_id = arm_root.parent.name
    plan = _plan_doc(arm_root)
    attempt = _attempt_of(arm_root)
    run = records.find_run_dir(arm_root)
    steps = _by_step(records.step_records(pair_id, "rasterized", plan["mode"], run).rows)
    rows = records.frame_records(pair_id, "rasterized", plan["mode"], run, plan["settings"])
    assert len(rows) == 6
    assert all(list(r) == schema.columns("frame_records") for r in rows)
    streamed = {row["frame_id"]: row for row in (json.loads(line) for line in run["frames"].read_text(encoding="utf-8").splitlines() if line.strip())}
    stamps = []
    for row in rows:
        image = attempt / row["image_path"]
        assert image.is_file() and row["image_sha256"] == _sha256sum(image)
        assert (row["width"], row["height"], row["channels"]) == (plan["settings"]["resolution_w"], plan["settings"]["resolution_h"], 4)
        archived = json.loads((image.parent / "frame.json").read_text(encoding="utf-8"))
        assert row["captured_at"] == streamed[row["frame_id"]]["captured_at"] == archived["captured_at"]
        assert row["capture_kind"] == streamed[row["frame_id"]]["capture_kind"] == archived["capture_kind"] == "automatic"
        assert datetime.datetime.fromisoformat(row["captured_at"]).utcoffset() is not None
        assert row["next_action_digest"] == records.action_digest(steps[(row["episode_id"], row["control_step"] + 1)])
        stamps.append((row["frame_id"], row["captured_at"]))
    by = _frames_by(rows)
    assert by[(100, "rasterized")]["telemetry_step_match"] == "true" and by[(200, "path_traced")]["telemetry_step_match"] == "true"
    assert by[(0, "path_traced")]["samples_per_pixel"] == plan["settings"]["pt_spp"]
    # one request start per frame, shared by its two renderer rows and rising with frame_id
    per_frame = [datetime.datetime.fromisoformat(stamp) for _, stamp in sorted(set(stamps))]
    assert len(per_frame) == 3 and all(earlier < later for earlier, later in zip(per_frame, per_frame[1:]))
    assert run["manual_frames"] == []
    schema.validate_table("frame_records", rows)


def test_v1_arms_rebuild_the_v1_exports(v1_arm_roots):
    # the v1 proof's own exported tables are rebuilt cell for cell from its two GitLab-base arms: row counts, column order, digests and every launcher string
    attempt = _attempt_of(v1_arm_roots["rasterized"])
    plan = _plan_doc(v1_arm_roots["rasterized"])
    exports = attempt / EXPORTS_DIR
    expected = {}
    for table in ("step_records", "episode_records", "frame_records"):
        with open(exports / f"{table}.csv", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            expected[table] = (reader.fieldnames, list(reader))
    groups = sorted({(row["arm"], row["mode"]) for row in expected["step_records"][1]})
    assert groups == [("path_traced", plan["mode"]), ("rasterized", plan["mode"]), ("rasterized", "replay")]
    digests = set()
    for arm, mode in groups:
        pair_id = v1_arm_roots[arm].parent.name
        run = records.find_run_dir(v1_arm_roots[arm])
        steps = records.step_records(pair_id, arm, mode, run)
        want = [row for row in expected["step_records"][1] if row["arm"] == arm and row["mode"] == mode]
        assert len(steps.rows) == len(want) and steps.rows == want
        assert list(steps.rows[0]) == expected["step_records"][0] and len(steps.header) == 72
        assert steps.schema == "jwst-telemetry-v6"
        digests.add(steps.header_sha256)
        episodes = records.episode_records(pair_id, arm, mode, run)
        want = [row for row in expected["episode_records"][1] if row["arm"] == arm and row["mode"] == mode]
        assert episodes.rows == want and list(episodes.rows[0]) == expected["episode_records"][0]
        frames = records.frame_records(pair_id, arm, mode, run, plan["settings"], image_root=attempt)
        want = [row for row in expected["frame_records"][1] if row["arm"] == arm and row["mode"] == mode]
        assert len(frames) == len(want)
        assert list(frames[0]) == expected["frame_records"][0] + NEW_FRAME_COLUMNS
        differing = [(index, column, frames[index][column], row[column]) for index, row in enumerate(want) for column in row if str(frames[index][column]) != row[column]]
        assert differing == []
        assert {(row["captured_at"], row["capture_kind"]) for row in frames} == {("", "")}
    # the replay rows are 23 archived capture steps above step 0, beside 2400 closed-loop rows per arm
    assert sorted(len([r for r in expected["step_records"][1] if (r["arm"], r["mode"]) == group]) for group in groups) == [23, 2400, 2400]
    assert len(digests) == 1


@pytest.mark.parametrize("entry", [None, "telemetry", "episodes", "capture_stream"])
def test_find_run_dir_refuses_copied_arm_completed_from_original(tmp_path, v1_arm_roots, entry):
    # a copied v1 arm resolves from its own files, and a copy missing one of them is refused rather than completed from the original attempt its manifest still names
    source_root = v1_arm_roots["rasterized"]
    source = records.find_run_dir(source_root)
    removed = {None: None, "telemetry": source["telemetry"], "episodes": source["episodes"], "capture_stream": source["capture_dir"]}[entry]
    arm_root = tmp_path / "pairs" / source_root.parent.name / source_root.name
    run_dir = arm_root / source["metrics"].parent.relative_to(source_root)
    run_dir.mkdir(parents=True)
    shutil.copytree(source["metrics"], run_dir / "metrics", ignore=lambda folder, names: [removed.name] if removed is not None and Path(folder) == source["metrics"] else [])
    (run_dir / source["storage_root"].name).symlink_to(source["storage_root"], target_is_directory=True)
    outputs = base.output_map(run_dir / "metrics")
    if removed is None:
        run = records.find_run_dir(arm_root)
        assert {name: run["found"][name] for name in ("telemetry", "episodes", "capture_stream")} == {"telemetry": "basename", "episodes": "basename", "capture_stream": "basename"}
        assert len(records.step_records(source_root.parent.name, "rasterized", "closed_loop_null", run).rows) == len(records.read_csv_rows(source["telemetry"]))
        return
    # the output map alone would complete the copy from the original attempt, which the reader must not accept
    assert outputs["found"][entry] == "manifest_outside" and outputs[entry] == removed
    with pytest.raises(ValueError, match=f"lie outside arm root .*\\('{entry}', 'manifest_outside', '{re.escape(removed.as_posix())}'\\)"):
        records.find_run_dir(arm_root)


def test_frame_records_report_manual_photos_of_operator_guard_arm():
    # the W14 flight's manual photo rows share frame_id numbering with its automatic captures, are reported in the run and never become frame records
    found = sorted(OPERATOR_GUARD_ROOT.glob("r2p_*/pairs/*/rasterized")) if OPERATOR_GUARD_ROOT.is_dir() else []
    if len(found) != 1:
        pytest.skip(f"real operator-guard arm absent or ambiguous: {len(found)} rasterized arm roots under {OPERATOR_GUARD_ROOT}")
    arm_root = found[0]
    plan = _plan_doc(arm_root)
    run = records.find_run_dir(arm_root)
    streamed = records.read_jsonl(run["frames"])
    manual_ids = sorted(int(row["frame_id"]) for row in streamed if row.get("capture_kind") == "manual")
    automatic_ids = sorted(int(row["frame_id"]) for row in streamed if row.get("capture_kind") == "automatic")
    assert manual_ids, f"{run['frames']} holds no manual photo row, so the operator-guard flight did not exercise the manual branch"
    assert len(manual_ids) + len(automatic_ids) == len(streamed)
    assert sorted(int(row["frame_id"]) for row in run["manual_frames"]) == manual_ids
    assert sorted(int(row["frame_id"]) for row in records.read_jsonl(run["transitions"])) == automatic_ids
    rows = records.frame_records(arm_root.parent.name, "rasterized", plan["mode"], run, plan["settings"])
    assert len(rows) == 2 * len(automatic_ids)
    assert sorted({row["frame_id"] for row in rows}) == automatic_ids
    assert not set(manual_ids) & {row["frame_id"] for row in rows}
    assert {row["capture_kind"] for row in rows} == {"automatic"}
    assert sorted(int(row["frame_id"]) for row in run["manual_frames"]) == manual_ids


def test_launcher_header_digest_names_the_base(v1_arm_roots, probe_arm_roots):
    # both arms of one base share one header digest, the two bases differ, and the table object is not a row sequence a v1 caller could extend silently
    v1_runs = {arm: records.find_run_dir(root) for arm, root in v1_arm_roots.items()}
    v1_tables = [records.step_records(root.parent.name, arm, "closed_loop_null", v1_runs[arm]) for arm, root in v1_arm_roots.items()]
    probe_root = probe_arm_roots["livestream"]
    probe_table = records.step_records(probe_root.parent.name, "rasterized", "closed_loop_null", records.find_run_dir(probe_root))
    assert v1_tables[0].header_sha256 == v1_tables[1].header_sha256 != probe_table.header_sha256
    assert set(v1_tables[0].header) < set(probe_table.header)
    assert len(set(probe_table.header) - set(v1_tables[0].header)) == 86 - 72
    with pytest.raises(TypeError):
        [].extend(probe_table)
    with pytest.raises(TypeError):
        len(probe_table)


def test_records_refuse_launcher_header_without_required_roles(probe_arm_roots):
    # a real launcher CSV that lacks a required role is refused by name: the episode table read as telemetry, and the archive's flight_data.csv read as the episode table
    arm_root = probe_arm_roots["livestream"]
    pair_id = arm_root.parent.name
    run = records.find_run_dir(arm_root)
    swapped = dict(run)
    swapped["telemetry"] = run["episodes"]
    with pytest.raises(ValueError, match="step_records: launcher header of .*episodes.csv cannot serve the 22 required roles: .*'step'"):
        records.step_records(pair_id, "rasterized", "closed_loop_null", swapped)
    with pytest.raises(ValueError, match="frame_records: launcher header of .*episodes.csv cannot serve the 22 required roles"):
        records.frame_records(pair_id, "rasterized", "closed_loop_null", swapped, _plan_doc(arm_root)["settings"])
    flight_data = sorted(run["storage_root"].glob("episode_*/flight_data.csv"))
    assert len(flight_data) == 1
    swapped = dict(run)
    swapped["episodes"] = flight_data[0]
    with pytest.raises(ValueError, match="episode_records: launcher header of .*flight_data.csv cannot serve the 3 required roles: .*'episode_status'"):
        records.episode_records(pair_id, "rasterized", "closed_loop_null", swapped)
