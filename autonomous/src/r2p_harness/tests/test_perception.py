"""We check the perception-only paired scoring step: its metric math and tables on hand-computed masks, frame discovery and the journal on constructed records, the real proof attempt and Group 2 package, and, where torch exists, a full CPU pass of the frozen model on small constructed frames."""

from __future__ import annotations

import csv
import getpass
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from r2p_harness import cli, export, perception

SRC = Path(__file__).resolve().parents[2]
JOB_SCRIPT = SRC.parent / "sbatch" / "r2p_perception.sbatch"
RT, PT = perception.RENDERER_LABELS
# the collected two-arm attempt of the GPU proof (one 600-step pair, capture every 50, all ten checks passing), built from USER at run time
PROOF_ATTEMPT = Path(os.environ.get("R2P_TEST_PERCEPTION_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_g308_modes/r2p_20261027T014816Z_56b95db5")
PACKAGE_DEFAULT = dict((name, default) for name, _reader, default in perception._KNOBS)["R2P_PERCEPTION_G2_PACKAGE"]
PACKAGE = Path(os.environ.get("R2P_PERCEPTION_G2_PACKAGE") or PACKAGE_DEFAULT)
CLASSES = 3
SMALL_HW = (64, 80)
ECC_CARD = "GPU-test-card"
# the flight seed the constructed attempts record in episode_records.csv
FLIGHT_SEED = 1015758993
# how long a test waits on a scoring subprocess whose job log, console and journal stop growing before it probes and stops it; sized from the job-script run of the proof attempt on the cpu partition
TEST_STALL_S = float(os.environ.get("R2P_TEST_PERCEPTION_STALL_S") or 600)
# the interpreter the job script uses when R2P_PERCEPTION_PYTHON is unset, read from the script so the test follows it
JOB_DEFAULT_PYTHON = Path(re.search(r'R2P_PERCEPTION_PYTHON="\$\{R2P_PERCEPTION_PYTHON:-([^}]+)\}"', JOB_SCRIPT.read_text(encoding="utf-8")).group(1))


def _ecc(uncorrected=0, remapped=0, pending="No", uuid=ECC_CARD):
    """We build one readable ECC snapshot in the shape slurm.parse_ecc_row returns."""
    return {"uuid": uuid, "mode": "Enabled", "corrected_volatile": 0, "uncorrected_volatile": uncorrected, "remapped_uncorrectable": remapped, "remapped_pending": pending, "remapped_failure": "No", "error": None}


def _image(path, sha, width=SMALL_HW[1], height=SMALL_HW[0], label=RT, size=10):
    """We build the image dict build_steps derives from one frame record row."""
    return {"renderer_label": label, "renderer_code_name": f"code_{label}", "image_path": path, "image_sha256": sha, "image_bytes": size, "width": width, "height": height}


def _row(pair_id, arm, step, label, path=None, sha=None, kind="automatic", width=SMALL_HW[1], height=SMALL_HW[0], mode="closed_loop_null"):
    """We build one frame_records.csv row with the columns the scoring step reads."""
    return {"pair_id": pair_id, "arm": arm, "mode": mode, "episode_id": "1", "control_step": str(step), "renderer_label": label, "renderer_code_name": f"code_{label}", "image_path": path or f"pairs/{pair_id}/{arm}/s{step}_{label}.png", "image_bytes": "10", "image_sha256": sha or hashlib.sha256(f"{pair_id}{arm}{step}{label}".encode()).hexdigest(), "width": str(width), "height": str(height), "capture_kind": kind}


def test_pair_counts_iou_and_pixels_match_hand_values():
    # two 3x4 masks over three classes; the hand counts are written beside each assertion
    first = np.array([[0, 0, 1, 1], [0, 2, 2, 1], [0, 0, 0, 0]], dtype=np.uint8)
    second = np.array([[0, 1, 1, 1], [0, 2, 0, 1], [0, 0, 0, 2]], dtype=np.uint8)
    assert perception.class_pixels(first, CLASSES) == [7, 3, 2]
    assert perception.class_pixels(second, CLASSES) == [6, 4, 2]
    counts = perception.pair_counts(first, second, CLASSES)
    # agreement: 12 pixels minus the three that differ at (0,1), (1,2) and (2,3); agreed 0s at (0,0), (1,0), (2,0..2), 1s at (0,2), (0,3), (1,3), 2 at (1,1)
    assert counts == {"pixels": 12, "agree_px": 9, "inter_px": [5, 3, 1]}
    ious = perception.iou_values(counts["inter_px"], perception.class_pixels(first, CLASSES), perception.class_pixels(second, CLASSES))
    # unions: 7 + 6 - 5, 3 + 4 - 3, 2 + 2 - 1
    assert ious == [5 / 8, 3 / 4, 1 / 3]


def test_iou_is_undefined_for_a_class_neither_mask_holds_and_refuses_inconsistent_counts():
    assert perception.iou_values([3, 0], [3, 0], [4, 0]) == [3 / 4, None]
    with pytest.raises(ValueError, match="inconsistent"):
        perception.iou_values([5], [3], [4])
    with pytest.raises(ValueError, match="class table has 2 ids"):
        perception.class_pixels(np.array([[0, 2]], dtype=np.uint8), 2)
    with pytest.raises(ValueError, match="cannot be compared"):
        perception.pair_counts(np.zeros((2, 2), np.uint8), np.zeros((2, 3), np.uint8), 2)


def test_mask_sha256_hashes_the_uint8_bytes_in_c_order_and_refuses_other_masks():
    mask = np.arange(12, dtype=np.uint8).reshape(3, 4)
    assert perception.mask_sha256(mask) == hashlib.sha256(mask.tobytes()).hexdigest()
    # a transposed view hashes its C-order copy, so the digest names the pixels and not the memory layout
    assert perception.mask_sha256(mask.T) == hashlib.sha256(np.ascontiguousarray(mask.T).tobytes()).hexdigest()
    with pytest.raises(ValueError, match="uint8 HxW"):
        perception.mask_sha256(mask.astype(np.int64))


def test_step_and_mission_tables_average_over_the_steps_where_each_metric_is_defined():
    names = ["background", "a", "b"]
    steps = [{"pair_id": "p", "arm": RT, "episode_id": 1, "control_step": step, "images": {RT: _image(f"rt{step}", f"r{step}"), PT: _image(f"pt{step}", f"q{step}", label=PT)}} for step in (0, 50)]
    records = {
        ("p", RT, 1, 0): {"pixels": 10, "agree_px": 8, "inter_px": [5, 2, 1], "frames": {RT: {"class_px": [6, 2, 2], "mask_sha256": "m0r", "mask_path": "x", "mask_file_sha256": "f"}, PT: {"class_px": [5, 4, 1], "mask_sha256": "m0p", "mask_path": "y", "mask_file_sha256": "g"}}},
        ("p", RT, 1, 50): {"pixels": 10, "agree_px": 10, "inter_px": [7, 3, 0], "frames": {RT: {"class_px": [7, 3, 0], "mask_sha256": "m1r", "mask_path": "x", "mask_file_sha256": "f"}, PT: {"class_px": [7, 3, 0], "mask_sha256": "m1p", "mask_path": "y", "mask_file_sha256": "g"}}},
    }
    frames, pair_rows = perception.step_tables(steps, records, names, "model", "key")
    assert [(row["control_step"], row["renderer_label"]) for row in frames] == [(0, RT), (0, PT), (50, RT), (50, PT)]
    assert frames[1]["px_a"] == 4 and frames[1]["frac_a"] == 0.4 and frames[1]["mask_sha256"] == "m0p"
    assert pair_rows[0]["pixel_agreement"] == 0.8 and pair_rows[0]["iou_a"] == 2 / 4 and pair_rows[0]["iou_b"] == 1 / 2
    # class b is absent from both masks at step 50, so its IoU is undefined there and the mission mean uses step 0 alone
    assert pair_rows[1]["iou_b"] is None
    missions = perception.mission_rows(pair_rows, [("p", RT), ("p", PT)], names, "model", "key")
    assert len(missions) == 1
    mission = missions[0]
    assert mission["steps"] == 2 and mission["episodes"] == 1 and mission["pixel_agreement_mean"] == 0.9
    assert mission["iou_b_mean"] == 1 / 2 and mission["iou_b_steps"] == 1
    assert mission["iou_a_mean"] == (2 / 4 + 1.0) / 2 and mission["iou_a_steps"] == 2
    assert perception.mission_columns(names)[-2:] == ["iou_b_mean", "iou_b_steps"]
    with pytest.raises(ValueError, match="has no journal record"):
        perception.step_tables(steps, {}, names, "model", "key")


def test_build_steps_pairs_the_renderers_drops_replay_repeats_and_follows_plan_order():
    missions = [("p2", RT), ("p1", RT), ("p1", PT)]
    rows = [_row("p1", PT, 50, PT), _row("p1", PT, 50, RT), _row("p1", RT, 0, RT), _row("p1", RT, 0, PT), _row("p2", RT, 0, PT), _row("p2", RT, 0, RT)]
    # replay rows repeat the source arm's closed-loop images under the same key
    rows += [{**_row("p1", RT, 0, RT), "mode": "replay"}, {**_row("p1", RT, 0, PT), "mode": "replay"}]
    steps = perception.build_steps(rows, missions)
    assert [(step["pair_id"], step["arm"], step["control_step"]) for step in steps] == [("p2", RT, 0), ("p1", RT, 0), ("p1", PT, 50)]
    assert all(set(step["images"]) == {RT, PT} for step in steps)


@pytest.mark.parametrize("rows, message", [
    ([_row("p", RT, 0, RT)], "lacks the"),
    ([_row("q", RT, 0, RT), _row("q", RT, 0, PT)], "does not hold"),
    ([_row("p", RT, 0, RT), _row("p", RT, 0, PT), {**_row("p", RT, 0, RT), "image_sha256": "0" * 64}], "two frame record rows"),
    ([_row("p", RT, 0, RT, path="/abs/rt.png"), _row("p", RT, 0, PT)], "not a path inside"),
    ([_row("p", RT, 0, RT, path="../rt.png"), _row("p", RT, 0, PT)], "not a path inside"),
    ([_row("p", RT, 0, RT), _row("p", RT, 0, PT), _row("p", RT, 50, RT, width=8), _row("p", RT, 50, PT, width=8)], "mix image sizes"),
    ([_row("p", RT, 0, RT, kind="manual"), _row("p", RT, 0, PT)], "capture_kind"),
])
def test_build_steps_refuses_unpaired_unplanned_conflicting_escaping_mixed_and_manual_rows(rows, message):
    with pytest.raises(ValueError, match=message):
        perception.build_steps(rows, [("p", RT), ("p", PT)])


def _sealed_exports(root: Path, rows: list[dict], overall="pass", seed=FLIGHT_SEED) -> Path:
    """We write frame_records.csv, episode_records.csv with each episode's flight seed, a validation report and the sha256 manifest under ROOT/exports as collect seals them."""
    exports = root / perception.EXPORTS_DIR
    columns = list(rows[0])
    export.write_csv(exports / perception.FRAME_RECORDS_FILE, rows, columns)
    episodes = sorted({(row["pair_id"], row["arm"], row["mode"], row["episode_id"]) for row in rows})
    export.write_csv(exports / perception.EPISODE_RECORDS_FILE, [{"pair_id": pair_id, "arm": arm, "mode": mode, "episode_id": episode, "seed": seed} for pair_id, arm, mode, episode in episodes], ["pair_id", "arm", "mode", "episode_id", "seed"])
    export.atomic_write_json(exports / perception.VALIDATION_FILE, {"overall": overall, "checks": [{"name": "frame_pairing", "status": "pass"}, {"name": "clean_memory", "status": "pass" if overall == "pass" else "fail"}]})
    export.write_manifest(exports)
    return exports


def test_discover_holds_the_frame_records_to_the_sealed_manifest_and_the_validation_verdict(tmp_path):
    rows = [_row("p", RT, 0, RT), _row("p", RT, 0, PT)]
    exports = _sealed_exports(tmp_path, rows)
    found = perception.discover(tmp_path, [("p", RT), ("p", PT)], True)
    assert len(found["steps"]) == 1 and found["missions_without_frames"] == [["p", PT]]
    # the scored episodes' flight seeds come from the sealed episode_records.csv, the seeds a fine-tuned model's training flights are held to
    assert found["flight_seeds"]["seeds"] == [FLIGHT_SEED] and found["flight_seeds"]["episodes_without_seed"] == []
    assert found["frame_records_sha256"] == export.sha256_file(exports / perception.FRAME_RECORDS_FILE)
    # an edit after collect breaks the seal
    with open(exports / perception.FRAME_RECORDS_FILE, "a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="changed after collect"):
        perception.discover(tmp_path, [("p", RT)], True)
    failing = tmp_path / "failing"
    _sealed_exports(failing, rows, overall="fail")
    with pytest.raises(ValueError, match=r"checks \['clean_memory'\] not passing"):
        perception.discover(failing, [("p", RT)], True)
    assert perception.discover(failing, [("p", RT)], False)["validation"]["overall"] == "fail"
    with pytest.raises(FileNotFoundError, match="run cli collect first"):
        perception.discover(tmp_path / "absent", [("p", RT)], True)


def test_discover_finds_every_capture_step_of_the_proof_attempt_with_images_matching_their_records():
    if not (PROOF_ATTEMPT / perception.EXPORTS_DIR / perception.FRAME_RECORDS_FILE).is_file():
        pytest.skip(f"real artifact absent: {PROOF_ATTEMPT}")
    root, plan = cli.attempt_from(str(PROOF_ATTEMPT), "test")
    missions = perception.missions_from_plan(plan)
    found = perception.discover(root, missions, True)
    with open(root / perception.EXPORTS_DIR / perception.FRAME_RECORDS_FILE, newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    with open(root / perception.EXPORTS_DIR / perception.EPISODE_RECORDS_FILE, newline="", encoding="utf-8") as stream:
        flown = sorted({int(row["seed"]) for row in csv.DictReader(stream)})
    assert found["flight_seeds"]["seeds"] == flown and found["flight_seeds"]["episodes_without_seed"] == []
    keys = {(row["pair_id"], row["arm"], row["episode_id"], row["control_step"]) for row in records}
    # every collected step of every arm is found once, with both renderers, in plan order
    assert len(found["steps"]) == len(keys) and found["missions_without_frames"] == []
    assert list(dict.fromkeys((step["pair_id"], step["arm"]) for step in found["steps"])) == missions
    for step in found["steps"]:
        for label, image in step["images"].items():
            path = root / image["image_path"]
            assert path.stat().st_size == image["image_bytes"] and export.sha256_file(path) == image["image_sha256"], (step, label)
            assert path.name == ("rgb_rt.png" if label == RT else "rgb_pt.png")


def test_model_tokens_name_the_package_original_or_a_fine_tuned_checkpoint():
    assert perception.parse_model_token("deeplabv3_r50") == {"source": perception.SOURCE_PACKAGE, "model": "deeplabv3_r50", "seed": None}
    assert perception.parse_model_token("deeplabv3_r50_s2")["seed"] == 2
    parsed = perception.parse_model_token("deeplabv3plus:run1=relative/best.pt")
    assert (parsed["source"], parsed["model"], parsed["tag"]) == (perception.SOURCE_CONTENDER, "deeplabv3plus", "run1") and parsed["path"].is_absolute()
    for token in ("unet", "deeplabv3_r50_sx", "deeplabv3plus:bad tag=x"):
        with pytest.raises(ValueError, match="is neither"):
            perception.parse_model_token(token)


def test_group2_families_follow_the_lowest_contract_id_of_each_family():
    contract = {"classes": {"b2": {"id": 4, "group2_mask": "bus"}, "m1": {"id": 1, "group2_mask": "mirror"}, "m2": {"id": 2, "group2_mask": "mirror"}, "s1": {"id": 3, "group2_mask": "structure"}}}
    assert perception.group2_families(contract) == {"background": 0, "mirror": 1, "structure": 2, "bus": 3}
    with pytest.raises(ValueError, match="group2_mask"):
        perception.group2_families({"classes": {"x": {"id": 1}}})


def test_package_file_refuses_a_file_that_differs_from_its_pin_and_manifest(tmp_path):
    good, bad = b"weights", b"weights!"
    digest = hashlib.sha256(good).hexdigest()
    release = {"schema": perception.PACKAGE_RELEASE_SCHEMA, "pins": {"seed_1_checkpoint": {"path": "/elsewhere/unet_best.pt", "sha256": digest, "bytes": len(good)}}}
    (tmp_path / perception.PACKAGE_RELEASE).write_text(json.dumps(release), encoding="utf-8")
    frozen = tmp_path / perception.PACKAGE_FROZEN_DIR / "seed_1_checkpoint"
    frozen.mkdir(parents=True)
    (frozen / "unet_best.pt").write_bytes(good)
    release_sha = export.sha256_file(tmp_path / perception.PACKAGE_RELEASE)
    (tmp_path / perception.PACKAGE_MANIFEST).write_text(f"{digest}  frozen/seed_1_checkpoint/unet_best.pt\n{release_sha}  {perception.PACKAGE_RELEASE}\n", encoding="utf-8")
    package = perception.read_package(tmp_path)
    assert perception.package_file(package, "seed_1_checkpoint")["sha256"] == digest
    (frozen / "unet_best.pt").write_bytes(bad)
    with pytest.raises(ValueError, match="does not match release pin"):
        perception.package_file(package, "seed_1_checkpoint")
    with pytest.raises(KeyError, match="pins no"):
        perception.package_file(package, "seed_9_checkpoint")
    (tmp_path / perception.PACKAGE_MANIFEST).write_text("not a manifest line\n", encoding="utf-8")
    with pytest.raises(ValueError, match="is not '<sha256>  <path>'"):
        perception.read_package(tmp_path)


def test_real_package_resolves_the_recommended_seed_with_its_pins_and_family_table():
    if not (PACKAGE / perception.PACKAGE_MANIFEST).is_file():
        pytest.skip(f"real artifact absent: {PACKAGE}")
    knobs = {"R2P_PERCEPTION_G2_PACKAGE": PACKAGE.as_posix(), "R2P_PERCEPTION_ORIGINAL_INPUT_MODE": "g2_squash"}
    [spec] = perception.resolve_models(["deeplabv3_r50"], knobs)
    release = json.loads((PACKAGE / perception.PACKAGE_RELEASE).read_text(encoding="utf-8"))
    seed = release["recommended_model_seed"]
    assert spec["seed"] == seed and spec["model_id"] == f"deeplabv3_r50_s{seed}_g2_squash"
    assert spec["checkpoint_sha256"] == release["pins"][f"seed_{seed}_checkpoint"]["sha256"]
    assert spec["classes"]["background"] == 0 and sorted(spec["classes"].values()) == list(range(len(spec["classes"])))
    with pytest.raises(ValueError, match="not one of the package seeds"):
        perception.resolve_models([f"deeplabv3_r50_s{max(release['model_seeds']) + 1}"], knobs)
    # the Group 3 family table the fine-tuned models train on is the one Group 2's contract gives
    sys.path.insert(0, (SRC / "jwst_code").as_posix())
    try:
        from interface.group2 import component_gt
    except ImportError as exc:
        pytest.skip(f"the base's component_gt does not import here: {exc}")
    finally:
        sys.path.remove((SRC / "jwst_code").as_posix())
    assert spec["classes"] == component_gt.FAMILY_IDS


def _open(run_id, key="k", ecc=None, device_type="cuda"):
    return {"type": perception.JOURNAL_OPEN, "run_id": run_id, "key": key, "ecc_start": ecc if ecc is not None else _ecc(), "device_type": device_type}


def _step(run_id, step, sha=None, mask_path=None, size=None, mask_sha=None):
    frames = {label: {"image_sha256": sha or f"{label}{step}", "class_px": [1], "mask_sha256": "m", "mask_path": mask_path, "mask_file_sha256": mask_sha, "mask_file_bytes": size} for label in perception.RENDERER_LABELS}
    return {"type": perception.JOURNAL_STEP, "run_id": run_id, "key": "k", "step": ["p", RT, 1, step], "pixels": 1, "agree_px": 1, "inter_px": [1], "frames": frames}


def _close(run_id, clean=True):
    return {"type": perception.JOURNAL_CLOSE, "run_id": run_id, "key": "k", "ecc_end": _ecc(), "problems": [] if clean else ["rise"], "clean": clean, "bounded_by": None}


def _write_lines(path, records, tail=""):
    path.write_text("".join(json.dumps(record) + "\n" for record in records) + tail, encoding="utf-8")
    return path


def test_journal_drops_a_torn_last_line_and_refuses_other_damage(tmp_path):
    path = _write_lines(tmp_path / "journal.jsonl", [_open("r1"), _step("r1", 0)], tail='{"type": "step", "run_id"')
    parsed = perception.read_journal(path)
    assert list(parsed["runs"]) == ["r1"] and len(parsed["runs"]["r1"]["steps"]) == 1 and parsed["torn"]["line"] == 3
    _write_lines(path, [_open("r1")], tail="garbage\n" + json.dumps(_step("r1", 0)) + "\n")
    with pytest.raises(ValueError, match="line 2 is not JSON"):
        perception.read_journal(path)
    _write_lines(path, [_step("r9", 0)])
    with pytest.raises(ValueError, match="before its run_open"):
        perception.read_journal(path)
    assert perception.read_journal(tmp_path / "absent.jsonl") == {"runs": {}, "torn": None}


def test_judge_keeps_clean_runs_bounds_unclosed_ones_and_drops_faulted_ones(tmp_path):
    records = [_open("clean"), _step("clean", 0), _close("clean"), _open("faulted"), _step("faulted", 50), _close("faulted", clean=False), _open("unclosed"), _step("unclosed", 100)]
    runs = perception.read_journal(_write_lines(tmp_path / "j.jsonl", records))["runs"]
    judged = perception.judge_runs(runs, "k", _ecc(), "now")
    assert sorted(step[3] for step in judged["kept"]) == [0, 100]
    assert judged["closes"]["unclosed"]["bounded_by"] == "now" and judged["closes"]["unclosed"]["clean"]
    # an uncorrected rise between the unclosed run's start and this run's start drops its steps
    rose = perception.judge_runs(runs, "k", _ecc(uncorrected=1), "now")
    assert sorted(step[3] for step in rose["kept"]) == [0] and "rose from 0 to 1" in " ".join(rose["closes"]["unclosed"]["problems"])
    other_card = perception.judge_runs(runs, "k", _ecc(uuid="GPU-other"), "now")
    assert not other_card["closes"]["unclosed"]["clean"]
    with pytest.raises(ValueError, match="scoring keys"):
        perception.judge_runs(runs, "another", _ecc(), "now")
    cpu_runs = perception.read_journal(_write_lines(tmp_path / "cpu.jsonl", [{**_open("cpu", device_type="cpu"), "ecc_start": None}, _step("cpu", 0)]))["runs"]
    assert perception.judge_runs(cpu_runs, "k", None, "now")["closes"]["cpu"]["clean"]


def test_kept_steps_refuse_a_changed_image_and_rescore_a_missing_or_rewritten_mask(tmp_path):
    steps = [{"pair_id": "p", "arm": RT, "episode_id": 1, "control_step": step, "images": {label: _image(f"{label}{step}.png", f"{label}{step}", label=label) for label in perception.RENDERER_LABELS}} for step in (0, 50, 100)]
    for name in ("m.png", "same_size.png"):
        (tmp_path / name).write_bytes(b"png")
    digest = hashlib.sha256(b"png").hexdigest()
    kept = {("p", RT, 1, 0): _step("r", 0, mask_path="m.png", size=3, mask_sha=digest), ("p", RT, 1, 50): _step("r", 50, mask_path="gone.png", size=3, mask_sha=digest), ("p", RT, 1, 100): _step("r", 100, mask_path="same_size.png", size=3, mask_sha=digest)}
    # a mask rewritten at its journaled size no longer hashes to the journaled digest, so its step is scored again
    (tmp_path / "same_size.png").write_bytes(b"pnG")
    usable, notes = perception.kept_steps_for(steps, kept, tmp_path, write_masks=True)
    assert list(usable) == [("p", RT, 1, 0)] and "gone.png" in notes[0] and "same_size.png" in notes[1]
    assert len(perception.kept_steps_for(steps, kept, tmp_path, write_masks=False)[0]) == 3
    changed = {("p", RT, 1, 0): _step("r", 0, sha="other")}
    with pytest.raises(ValueError, match="was scored on image sha256"):
        perception.kept_steps_for(steps, changed, tmp_path, write_masks=False)


def test_compact_journal_keeps_run_records_and_only_the_steps_that_stand(tmp_path):
    path = _write_lines(tmp_path / "journal.jsonl", [_open("a"), _step("a", 0), _step("a", 50), _close("a"), _open("b"), _step("b", 100)])
    runs = perception.read_journal(path)["runs"]
    judged = perception.judge_runs(runs, "k", _ecc(), "now")
    usable = {key: record for key, record in judged["kept"].items() if key[3] != 50}
    perception.compact_journal(path, runs, judged["closes"], usable)
    again = perception.read_journal(path)["runs"]
    assert [record["step"][3] for record in again["a"]["steps"]] == [0] and again["b"]["close"]["bounded_by"] == "now"


def test_job_script_parses_and_reads_the_output_root_from_the_cli_arguments():
    assert subprocess.run(["bash", "-n", JOB_SCRIPT.as_posix()], capture_output=True, text=True).returncode == 0
    for arguments, expected in ((["--model", "x"], "/attempt"), (["--out-root", "/repeat", "--model", "x"], "/repeat"), (["--out-root=/eq"], "/eq")):
        result = subprocess.run(["bash", "-c", f'source "{JOB_SCRIPT}"; output_root /attempt "$@"', "test", *arguments], capture_output=True, text=True)
        assert result.stdout.strip() == expected, (arguments, result.stdout, result.stderr)
    environment = {key: value for key, value in os.environ.items() if key != "SLURM_JOB_ID"}
    refused = subprocess.run(["bash", JOB_SCRIPT.as_posix(), "/nowhere"], capture_output=True, text=True, env=environment)
    assert refused.returncode == 64 and "outside a Slurm allocation" in refused.stdout


def test_job_script_makes_the_attempt_and_output_roots_absolute_before_the_cli_changes_folder(scratch_tmp_root):
    # the CLI runs from the harness source folder, so a relative path is made absolute against the caller's folder first
    script = f'source "{JOB_SCRIPT}"; forward_arguments "$@"; printf "%s\\n" "${{forwarded_arguments[@]}}"; absolute_path rel/attempt; absolute_path /abs/attempt'
    arguments = ["--model", "x", "--out-root", "rel/out", "--out-root=rel/eq", "--out-root", "/abs/out"]
    result = subprocess.run(["bash", "-c", script, "test", *arguments], capture_output=True, text=True, cwd=scratch_tmp_root, env={**os.environ, "PWD": scratch_tmp_root.as_posix()})
    assert result.stdout.splitlines() == ["--model", "x", "--out-root", f"{scratch_tmp_root}/rel/out", f"--out-root={scratch_tmp_root}/rel/eq", "--out-root", "/abs/out", f"{scratch_tmp_root}/rel/attempt", "/abs/attempt"], result.stderr


def _in_allocation_with_proof_attempt():
    """We skip by name outside an allocation, where the job script refuses before the branch under test, or where the proof attempt is absent."""
    if not os.environ.get("SLURM_JOB_ID"):
        pytest.skip("SLURM_JOB_ID is unset, so this session is not inside an allocation and the job script refuses before the branch under test")
    if not (PROOF_ATTEMPT / perception.EXPORTS_DIR / perception.FRAME_RECORDS_FILE).is_file():
        pytest.skip(f"real artifact absent: {PROOF_ATTEMPT}")


def test_job_script_reaches_the_cli_refusal_for_an_output_root_it_may_not_use():
    # an unwritable root once stopped the script on '$!: unbound variable' before the CLI ran; now the CLI prints its own refusal and exits 3, here with a relative attempt path
    _in_allocation_with_proof_attempt()
    env = {**os.environ, "R2P_PERCEPTION_PYTHON": sys.executable, "R2P_PERCEPTION_WORKERS": "0", "PWD": PROOF_ATTEMPT.parent.as_posix()}
    result = subprocess.run(["bash", JOB_SCRIPT.as_posix(), PROOF_ATTEMPT.name, "--out-root", "/proc/r2p_not_writable"], capture_output=True, text=True, env=env, cwd=PROOF_ATTEMPT.parent)
    output = result.stdout + result.stderr
    print(f"job script exit={result.returncode} lines={len(output.splitlines())}", flush=True)
    assert result.returncode == perception.EXIT_REFUSED, output
    assert "unbound variable" not in output and f"perception refuses attempt={PROOF_ATTEMPT}: ValueError: run root refuses /proc/r2p_not_writable" in output, output
    assert not Path("/proc/r2p_not_writable").exists()


def _process_state(pid: int) -> str:
    """We read one process's state line from /proc for a liveness probe, naming an exited process as gone."""
    try:
        return next((line.split(":", 1)[1].strip() for line in Path(f"/proc/{pid}/status").read_text().splitlines() if line.startswith("State:")), "unknown")
    except OSError:
        return "gone"


def _wait_until(proc, condition, watched: list[Path], poll_s: float = 1.0) -> bool:
    """We poll CONDITION while PROC runs and return True once it holds, or CONDITION's value once PROC ends, failing with a liveness probe when the watched files stop growing for TEST_STALL_S."""
    last_size, last_change = None, time.monotonic()
    while proc.poll() is None:
        if condition():
            return True
        size = sum(path.stat().st_size for path in watched if path.is_file())
        if size != last_size:
            last_size, last_change = size, time.monotonic()
        elif time.monotonic() - last_change > TEST_STALL_S:
            pytest.fail(f"scoring subprocess {proc.pid} wrote nothing to {[path.as_posix() for path in watched]} for {TEST_STALL_S} s (R2P_TEST_PERCEPTION_STALL_S); liveness probe: state={_process_state(proc.pid)} watched_bytes={size}")
        time.sleep(poll_s)
    return condition()


def _journal(path: Path) -> list[dict]:
    """We read every complete journal line, leaving a torn last line out as read_journal does."""
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _steps_journaled(path: Path) -> int:
    return sum(record.get("type") == perception.JOURNAL_STEP for record in _journal(path))


def _package_model_id(mode: str) -> str:
    release = json.loads((PACKAGE / perception.PACKAGE_RELEASE).read_text(encoding="utf-8"))
    return f"{perception.ORIGINAL_MODEL}_s{release['recommended_model_seed']}_{mode}"


def test_job_script_closes_the_run_and_keeps_its_log_when_slurm_signals_every_process(scratch_tmp_root):
    # Slurm sends TERM to every process of the step at the limit; the scoring process, run by the job's own interpreter on the proof attempt, must journal its close and print it into the job log, which needs tee alive
    _in_allocation_with_proof_attempt()
    if not os.access(JOB_DEFAULT_PYTHON, os.X_OK):
        pytest.skip(f"the job script's default interpreter {JOB_DEFAULT_PYTHON} is absent")
    if not (PACKAGE / perception.PACKAGE_MANIFEST).is_file():
        pytest.skip(f"real artifact absent: {PACKAGE}")
    model_id = _package_model_id("g2_squash")
    out = scratch_tmp_root / "term"
    env = {name: value for name, value in os.environ.items() if not name.startswith("R2P_PERCEPTION_")}
    env.update(R2P_PERCEPTION_DEVICE="cpu", R2P_PERCEPTION_WORKERS="1", OMP_NUM_THREADS=str(max(1, len(os.sched_getaffinity(0)) - 1)))
    journal = out / perception.PERCEPTION_DIR / model_id / perception.JOURNAL_FILE
    job_log = out / perception.PERCEPTION_DIR / f"r2p_perception_{os.environ['SLURM_JOB_ID']}.log"
    console = scratch_tmp_root / "term_console.log"
    started = time.monotonic()
    with open(console, "w", encoding="utf-8") as stream:
        proc = subprocess.Popen(["bash", JOB_SCRIPT.as_posix(), PROOF_ATTEMPT.as_posix(), "--out-root", out.as_posix()], stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            assert _wait_until(proc, lambda: _steps_journaled(journal) >= 1, [console, job_log, journal]), console.read_text()
            print(f"term test first step journaled after {time.monotonic() - started:.1f} s; sending TERM to process group {proc.pid}", flush=True)
            os.killpg(proc.pid, signal.SIGTERM)
            _wait_until(proc, lambda: False, [console, job_log, journal])
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    text = job_log.read_text(encoding="utf-8")
    print(f"term test exit={proc.returncode} elapsed_s={time.monotonic() - started:.1f} job_log_lines={len(text.splitlines())}", flush=True)
    assert proc.returncode == 128 + signal.SIGTERM, console.read_text()
    assert f"python={JOB_DEFAULT_PYTHON}" in text and "perception interrupted: PerceptionInterrupted: signal SIGTERM" in text and f"exit={128 + signal.SIGTERM}" in text, text
    assert "Traceback" not in text and "BrokenPipeError" not in console.read_text()
    records = _journal(journal)
    assert records[-1]["type"] == perception.JOURNAL_CLOSE and records[-1]["stats"]["interrupted"].startswith("PerceptionInterrupted"), records[-1]
    steps = [record for record in records if record["type"] == perception.JOURNAL_STEP]
    assert steps and all(export.sha256_file(out / frame["mask_path"]) == frame["mask_file_sha256"] for record in steps for frame in record["frames"].values())
    assert not (out / perception.PERCEPTION_DIR / model_id / perception.TABLES_DIR).exists()


def _require_torch():
    """We skip by name where the interpreter has no torch or torchvision, as the jwst-dt test interpreter has none."""
    for name in ("torch", "torchvision"):
        try:
            __import__(name)
        except ImportError:
            pytest.skip(f"{name} is not installed in {sys.executable}; the scoring pass needs it")


def _require_scoring():
    """We skip by name without torch or without Group 2's real package."""
    _require_torch()
    if not (PACKAGE / perception.PACKAGE_MANIFEST).is_file():
        pytest.skip(f"real artifact absent: {PACKAGE}")


def _cpu_knobs(monkeypatch, **extra):
    """We score on the CPU without decode workers in native mode unless EXTRA says otherwise, and keep sys.path as it was."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name, value in {"R2P_PERCEPTION_DEVICE": "cpu", "R2P_PERCEPTION_WORKERS": "0", "R2P_PERCEPTION_ORIGINAL_INPUT_MODE": "native", "R2P_PERCEPTION_REQUIRE_PASS": "1", **extra}.items():
        monkeypatch.setenv(name, value)


def _constructed_attempt(root: Path, steps=(0, 50), hw=SMALL_HW) -> dict:
    """We build a two-mission attempt of random RGBA frames, sealed as collect seals exports with each episode's flight seed, and return its plan."""
    from PIL import Image

    generator = np.random.default_rng(50)
    plan = {"attempt_id": "r2p_test_perception", "pairs": [{"pair_id": "pp", "arms": [{"arm": RT}, {"arm": PT}]}]}
    rows = []
    for arm in (RT, PT):
        for step in steps:
            base_pixels = generator.integers(0, 256, size=(*hw, 4), dtype=np.uint8)
            for label in perception.RENDERER_LABELS:
                pixels = base_pixels if label == RT else np.clip(base_pixels.astype(int) + generator.integers(-40, 40, size=base_pixels.shape), 0, 255).astype(np.uint8)
                relative = f"pairs/pp/{arm}/run/step_{step:08d}/{'rgb_rt' if label == RT else 'rgb_pt'}.png"
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pixels, mode="RGBA").save(path)
                rows.append({**_row("pp", arm, step, label, path=relative, sha=export.sha256_file(path), width=hw[1], height=hw[0]), "image_bytes": str(path.stat().st_size)})
    _sealed_exports(root, rows)
    return plan


def _tables_dir(root: Path, model_id: str) -> Path:
    return root / perception.PERCEPTION_DIR / model_id / perception.TABLES_DIR


def _tables(root: Path, model_id: str) -> dict:
    return {name: (_tables_dir(root, model_id) / name).read_bytes() for name in (perception.FRAMES_FILE, perception.PAIRS_FILE, perception.MISSIONS_FILE)}


def _read(root: Path, model_id: str, name: str):
    path = _tables_dir(root, model_id) / name
    if name.endswith(".json"):
        return json.loads(path.read_text(encoding="utf-8"))
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _assert_masks_match_g2_predict(root: Path, frames: list[dict], net, input_mode: str, logit_bias=None):
    """We hold every exported mask to G2_benchmark's own infer.predict path on the decoded frame, the way eval/score.py predicts."""
    import torch
    from PIL import Image

    from G2_benchmark.dataset.images import decode_rgb
    from G2_benchmark.models import infer

    net = net.to("cpu").to(memory_format=torch.channels_last).eval()
    with infer.eval_precision(False):
        for row in frames:
            rgb = decode_rgb(root / row["image_path"])
            expected = infer.predict(net, infer.to_tensor(infer.prepare(rgb, input_mode), "cpu"), rgb.shape[:2], logit_bias).cpu().numpy()
            exported = np.asarray(Image.open(root / row["mask_path"]))
            differing = int((exported != expected).sum())
            print(f"mask check image={row['image_path']} mode={input_mode} pixels={expected.size} differing={differing}", flush=True)
            assert exported.shape == expected.shape and differing == 0, row


def test_cpu_scoring_pass_exports_consistent_tables_resumes_and_repeats_byte_for_byte(scratch_tmp_root, monkeypatch, capsys):
    _require_scoring()
    from PIL import Image

    _cpu_knobs(monkeypatch)
    root = scratch_tmp_root / "attempt"
    plan = _constructed_attempt(root)
    exports_before = sorted(path.relative_to(root).as_posix() for path in (root / perception.EXPORTS_DIR).rglob("*"))
    assert perception.run(root, plan, ["deeplabv3_r50"], None) == perception.EXIT_OK
    model_id = _package_model_id("native")
    sidecar = _read(root, model_id, perception.SIDECAR_FILE)
    names = sidecar["model"]["class_names"]
    assert sidecar["model"]["model_id"] == model_id
    # nothing lands under the attempt's exports, which cli collect, validate and receipt seal, and the sidecar names no private tree
    assert sorted(path.relative_to(root).as_posix() for path in (root / perception.EXPORTS_DIR).rglob("*")) == exports_before
    sidecar_text = (_tables_dir(root, model_id) / perception.SIDECAR_FILE).read_text(encoding="utf-8")
    assert root.as_posix() not in sidecar_text and f"/data/scratch/{getpass.getuser()}" not in sidecar_text and Path.home().as_posix() not in sidecar_text
    assert sidecar["inputs"]["flight_seeds"]["seeds"] == [FLIGHT_SEED]
    frames, pair_rows, missions = (_read(root, model_id, name) for name in (perception.FRAMES_FILE, perception.PAIRS_FILE, perception.MISSIONS_FILE))
    assert (len(frames), len(pair_rows), len(missions)) == (8, 4, 2)
    assert sidecar["device"]["type"] == "cpu" and sidecar["runs"][0]["clean"] and sidecar["seconds_per_image"] > 0
    assert sidecar["model"]["checkpoint_sha256"] == release_pin(sidecar["model"]["seed"])
    assert {row["scoring_key"] for row in frames + pair_rows + missions} == {sidecar["scoring_key"]}
    masks = {}
    for row in frames:
        # every exported count, fraction and digest is the decoded mask's own
        mask = np.asarray(Image.open(root / row["mask_path"]))
        assert perception.mask_sha256(mask) == row["mask_sha256"] and export.sha256_file(root / row["mask_path"]) == row["mask_file_sha256"]
        assert [int(row[f"px_{name}"]) for name in names] == perception.class_pixels(mask, len(names)) and int(row["pixels"]) == mask.size
        masks[(row["arm"], row["control_step"], row["renderer_label"])] = mask
    for row in pair_rows:
        first, second = masks[(row["arm"], row["control_step"], RT)], masks[(row["arm"], row["control_step"], PT)]
        counts = perception.pair_counts(first, second, len(names))
        assert int(row["agree_px"]) == counts["agree_px"]
        ious = perception.iou_values(counts["inter_px"], perception.class_pixels(first, len(names)), perception.class_pixels(second, len(names)))
        assert [row[f"iou_{name}"] for name in names] == ["" if value is None else str(value) for value in ious]
    for mission in missions:
        members = [float(row["pixel_agreement"]) for row in pair_rows if row["arm"] == mission["arm"]]
        assert float(mission["pixel_agreement_mean"]) == sum(members) / len(members) and int(mission["steps"]) == len(members)
    manifest = {row["relative_path"] for row in _read(root, model_id, export.MANIFEST_NAME)}
    assert manifest == {perception.FRAMES_FILE, perception.PAIRS_FILE, perception.MISSIONS_FILE, perception.SIDECAR_FILE}
    first_tables = _tables(root, model_id)

    # a rerun resumes every step from the journal and writes the same tables
    assert perception.run(root, plan, ["deeplabv3_r50"], None) == perception.EXIT_OK
    rerun = _read(root, model_id, perception.SIDECAR_FILE)
    assert len(rerun["runs"]) == 2 and rerun["runs"][1]["stats"]["images_scored"] == 0
    assert _tables(root, model_id) == first_tables

    # a lost mask and a mask rewritten at its own size each send their step back to scoring, and only that step
    (root / frames[0]["mask_path"]).unlink()
    rewritten = root / frames[2]["mask_path"]
    content = bytearray(rewritten.read_bytes())
    content[len(content) // 2] ^= 0xFF
    rewritten.write_bytes(bytes(content))
    assert perception.run(root, plan, ["deeplabv3_r50"], None) == perception.EXIT_OK
    assert _read(root, model_id, perception.SIDECAR_FILE)["runs"][2]["stats"]["images_scored"] == 4
    assert _tables(root, model_id) == first_tables

    # a temporary left in the tables folder by an interrupted write of an earlier run is cleared rather than refused by the folder's manifest
    stray = _tables_dir(root, model_id) / f".{perception.FRAMES_FILE}.0123456789ab.tmp"
    stray.write_text("torn", encoding="utf-8")
    assert perception.run(root, plan, ["deeplabv3_r50"], None) == perception.EXIT_OK
    assert not stray.exists() and _tables(root, model_id) == first_tables

    # an independent repeat into another root, with decode workers, gives byte-identical tables
    monkeypatch.setenv("R2P_PERCEPTION_WORKERS", "2")
    repeat = scratch_tmp_root / "repeat"
    assert perception.run(root, plan, ["deeplabv3_r50"], repeat.as_posix()) == perception.EXIT_OK
    assert _tables(repeat, model_id) == first_tables

    # another batch size is another scoring key, so the earlier journal is refused rather than mixed
    monkeypatch.setenv("R2P_PERCEPTION_BATCH_SIZE", "2")
    capsys.readouterr()
    assert perception.run(root, plan, ["deeplabv3_r50"], None) == perception.EXIT_REFUSED
    assert "scoring keys" in capsys.readouterr().out
    assert _tables(root, model_id) == first_tables


def release_pin(seed: int) -> str:
    """We read the package's pinned checkpoint sha256 of one seed from its release.json."""
    release = json.loads((PACKAGE / perception.PACKAGE_RELEASE).read_text(encoding="utf-8"))
    return release["pins"][f"seed_{seed}_checkpoint"]["sha256"]


def _real_frame_attempt(root: Path) -> dict:
    """We build a one-step attempt from the proof attempt's first capture step, its two real images copied in, sealed as collect seals exports, and return its plan."""
    with open(PROOF_ATTEMPT / perception.EXPORTS_DIR / perception.FRAME_RECORDS_FILE, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    key_columns = ("pair_id", "arm", "mode", "episode_id", "control_step")
    first = rows[0]
    chosen = [row for row in rows if all(row[column] == first[column] for column in key_columns)]
    assert sorted(row["renderer_label"] for row in chosen) == sorted(perception.RENDERER_LABELS)
    for row in chosen:
        target = root / row["image_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROOF_ATTEMPT / row["image_path"], target)
    _sealed_exports(root, chosen)
    return {"attempt_id": "r2p_test_perception_real", "pairs": [{"pair_id": first["pair_id"], "arms": [{"arm": first["arm"]}]}]}


def test_scoring_reproduces_g2_benchmark_predict_on_real_frames_in_the_default_g2_squash_mode(scratch_tmp_root, monkeypatch):
    # two real 2464x2056 proof-attempt frames in the package original's default input mode: every exported mask equals G2_benchmark's own predict path, so a wrong collate permute or preprocessing cannot pass
    _require_scoring()
    if not (PROOF_ATTEMPT / perception.EXPORTS_DIR / perception.FRAME_RECORDS_FILE).is_file():
        pytest.skip(f"real artifact absent: {PROOF_ATTEMPT}")
    _cpu_knobs(monkeypatch)
    monkeypatch.delenv("R2P_PERCEPTION_ORIGINAL_INPUT_MODE")
    root = scratch_tmp_root / "real"
    plan = _real_frame_attempt(root)
    assert perception.run(root, plan, ["deeplabv3_r50"], None) == perception.EXIT_OK
    model_id = _package_model_id("g2_squash")
    frames = _read(root, model_id, perception.FRAMES_FILE)
    assert len(frames) == 2 and {(int(row["width"]), int(row["height"])) for row in frames} == {(2464, 2056)}
    from G2_benchmark.models import checkpoints

    [spec] = perception.resolve_models(["deeplabv3_r50"], {"R2P_PERCEPTION_G2_PACKAGE": PACKAGE.as_posix(), "R2P_PERCEPTION_ORIGINAL_INPUT_MODE": "g2_squash"})
    _assert_masks_match_g2_predict(root, frames, checkpoints.load_original(perception.ORIGINAL_MODEL, spec["checkpoint"], spec["checkpoint_sha256"]), "g2_squash")


def _scoring_subprocess(root: Path, plan_path: Path, console: Path):
    """We start perception.run on ROOT in its own process group with this interpreter, so the test can signal it as Slurm would."""
    code = "import json, sys\nfrom r2p_harness import perception\nsys.exit(perception.run(sys.argv[1], json.load(open(sys.argv[2], encoding='utf-8')), ['deeplabv3_r50'], None))"
    stream = open(console, "w", encoding="utf-8")
    return stream, subprocess.Popen([sys.executable, "-B", "-c", code, root.as_posix(), plan_path.as_posix()], cwd=SRC, stdout=stream, stderr=subprocess.STDOUT, env=dict(os.environ), start_new_session=True)


def test_a_killed_scoring_run_is_bounded_by_the_next_and_resumes_to_the_uninterrupted_tables(scratch_tmp_root, monkeypatch):
    # SIGKILL leaves a run without its close record; the next run judges it over its own start snapshot, keeps its journaled steps, scores the rest and writes the tables an uninterrupted run writes
    _require_scoring()
    _cpu_knobs(monkeypatch)
    root = scratch_tmp_root / "attempt"
    steps = tuple(range(0, 600, 50))
    plan = _constructed_attempt(root, steps=steps, hw=(192, 240))
    plan_path = scratch_tmp_root / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    model_id = _package_model_id("native")
    journal = root / perception.PERCEPTION_DIR / model_id / perception.JOURNAL_FILE
    console = scratch_tmp_root / "killed_console.log"
    stream, proc = _scoring_subprocess(root, plan_path, console)
    try:
        assert _wait_until(proc, lambda: _steps_journaled(journal) >= 1, [console, journal], poll_s=0.05), console.read_text()
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        stream.close()
    records = _journal(journal)
    killed = [record for record in records if record["type"] == perception.JOURNAL_STEP]
    total = 2 * len(steps)
    print(f"killed run exit={proc.returncode} steps_journaled={len(killed)} of {total}", flush=True)
    assert proc.returncode == -signal.SIGKILL and not any(record["type"] == perception.JOURNAL_CLOSE for record in records) and 1 <= len(killed) < total
    assert perception.run(root, plan, ["deeplabv3_r50"], None) == perception.EXIT_OK
    sidecar = _read(root, model_id, perception.SIDECAR_FILE)
    first = sidecar["runs"][0]
    assert first["bounded_by"] == sidecar["current_run"] and first["clean"] and first["steps_journaled"] == len(killed)
    assert sidecar["runs"][1]["stats"]["images_scored"] == 2 * (total - len(killed))
    reference = scratch_tmp_root / "reference"
    assert perception.run(root, plan, ["deeplabv3_r50"], reference.as_posix()) == perception.EXIT_OK
    assert _tables(root, model_id) == _tables(reference, model_id)


def test_a_stalled_mask_write_prints_a_liveness_probe_fails_the_run_and_resumes(scratch_tmp_root, monkeypatch, capsys):
    # a stall window shorter than one real PNG write makes the final wait on the last step's writes stall: a liveness probe, a closed run, exit 1 rather than a refusal, and a resume to the uninterrupted tables
    _require_scoring()
    _cpu_knobs(monkeypatch, R2P_PERCEPTION_MASK_PNG_COMPRESS="9", R2P_PERCEPTION_STALL_S="1e-06")
    root = scratch_tmp_root / "attempt"
    plan = _constructed_attempt(root, hw=(256, 320))
    model_id = _package_model_id("native")
    capsys.readouterr()
    assert perception.run(root, plan, ["deeplabv3_r50"], None) == perception.EXIT_FAILED
    out = capsys.readouterr().out
    probe = next((line for line in out.splitlines() if line.startswith("perception liveness probe waiting_on=")), "")
    assert "the mask write of step" in probe and "stall_s=1e-06" in probe and "perception stalled attempt=" in out and "perception refuses" not in out, out
    records = _journal(root / perception.PERCEPTION_DIR / model_id / perception.JOURNAL_FILE)
    assert records[-1]["type"] == perception.JOURNAL_CLOSE and records[-1]["stats"]["interrupted"].startswith("PerceptionStalled"), records[-1]
    assert not _tables_dir(root, model_id).exists()
    monkeypatch.delenv("R2P_PERCEPTION_STALL_S")
    assert perception.run(root, plan, ["deeplabv3_r50"], None) == perception.EXIT_OK
    reference = scratch_tmp_root / "reference"
    assert perception.run(root, plan, ["deeplabv3_r50"], reference.as_posix()) == perception.EXIT_OK
    assert _tables(root, model_id) == _tables(reference, model_id)


def _contender_checkpoint(path: Path, provenance: dict, logit_bias=None) -> Path:
    """We write the package's recommended-seed weights in G2_benchmark's fine-tuned checkpoint format with its own save_checkpoint, because no fine-tuned best.pt exists on the workstation yet; PROVENANCE names the training seeds the leak check reads."""
    from G2_benchmark.models import checkpoints

    [spec] = perception.resolve_models(["deeplabv3_r50"], {"R2P_PERCEPTION_G2_PACKAGE": PACKAGE.as_posix(), "R2P_PERCEPTION_ORIGINAL_INPUT_MODE": "native"})
    net = checkpoints.load_original(perception.ORIGINAL_MODEL, spec["checkpoint"], spec["checkpoint_sha256"])
    checkpoints.save_checkpoint(path, "deeplab_ft", net.state_dict(), classes=spec["classes"], provenance=provenance, logit_bias=logit_bias)
    return path


def test_a_fine_tuned_checkpoint_scores_through_the_contender_loader_and_is_refused_when_it_leaks_or_repeats(scratch_tmp_root, monkeypatch, capsys):
    _require_scoring()
    _cpu_knobs(monkeypatch)
    sys.path.insert(0, (SRC / "jwst_code").as_posix())
    from G2_benchmark.models import checkpoints
    from G2_benchmark.models.taxonomy import NUM_CLASSES

    root = scratch_tmp_root / "attempt"
    plan = _constructed_attempt(root)
    # a calibrated logit bias as select.py stores one, so the bias path of infer.logits_at is exercised too
    bias = [0.25 if index == 1 else 0.0 for index in range(NUM_CLASSES)]
    clean = _contender_checkpoint(scratch_tmp_root / "clean" / "best.pt", {"train_fingerprint": "g3-test", "train_seeds": [FLIGHT_SEED + 1, FLIGHT_SEED + 2], "init_seed": 1}, bias)
    copy = scratch_tmp_root / "copy" / "best.pt"
    copy.parent.mkdir()
    shutil.copyfile(clean, copy)
    leaking = _contender_checkpoint(scratch_tmp_root / "leak" / "best.pt", {"train_fingerprint": "g3-test", "train_seeds": [FLIGHT_SEED], "init_seed": 1})
    unrecorded = _contender_checkpoint(scratch_tmp_root / "none" / "best.pt", {"train_fingerprint": "g3-test", "init_seed": 1})
    for tokens, message in (([f"deeplab_ft={clean}", f"deeplab_ft={copy}"], "models named more than once ['deeplab_ft_native']"), ([f"deeplab_ft={leaking}"], f"share seeds [{FLIGHT_SEED}]"), ([f"deeplab_ft={unrecorded}"], "records no training seeds")):
        capsys.readouterr()
        assert perception.run(root, plan, tokens, None) == perception.EXIT_REFUSED
        out = capsys.readouterr().out
        assert message in out, out
        # every refusal comes before any model reaches the device or any folder is made
        assert "perception model placed" not in out and not (root / perception.PERCEPTION_DIR).exists()
    assert perception.run(root, plan, [f"deeplab_ft:pilot={clean}"], None) == perception.EXIT_OK
    model_id = "deeplab_ft_pilot_native"
    sidecar = _read(root, model_id, perception.SIDECAR_FILE)
    assert sidecar["model"]["source"] == perception.SOURCE_CONTENDER and sidecar["model"]["logit_bias"] == bias
    assert sidecar["model"]["training_seed_check"]["scored_flight_seeds"] == [FLIGHT_SEED] and sidecar["model"]["training_seed_check"]["shared_seeds"] == []
    frames = _read(root, model_id, perception.FRAMES_FILE)
    assert len(frames) == 8 and {row["model_id"] for row in frames} == {model_id}
    _assert_masks_match_g2_predict(root, frames, checkpoints.load_checkpoint(clean)[0], "native", np.asarray(bias, dtype=np.float32))


def test_an_unknown_original_input_mode_is_refused_before_any_model_is_prepared(scratch_tmp_root, monkeypatch, capsys):
    _require_scoring()
    _cpu_knobs(monkeypatch, R2P_PERCEPTION_ORIGINAL_INPUT_MODE="g2_sqaush")
    root = scratch_tmp_root / "attempt"
    plan = _constructed_attempt(root)
    capsys.readouterr()
    assert perception.run(root, plan, ["deeplabv3_r50"], None) == perception.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "R2P_PERCEPTION_ORIGINAL_INPUT_MODE='g2_sqaush' is not an input mode of G2_benchmark models/infer.py; allowed ('native', 'g2_squash')" in out, out
    assert "perception model prepared" not in out and not (root / perception.PERCEPTION_DIR).exists()


def test_the_model_code_digest_covers_fixed_folders_whatever_else_the_process_imported(monkeypatch):
    _require_torch()
    monkeypatch.setattr(sys, "path", list(sys.path))
    code_root = SRC / "jwst_code"
    first = perception.g2_modules(code_root)
    from G2_benchmark.models import checkpoints

    expected = {f"{perception.G2_PACKAGE}/{relative}" for relative in checkpoints.code_hashes(*perception.G2_CODE_FOLDERS)} | {f"{perception.G2_PACKAGE}/__init__.py"}
    assert set(first["files"]) == expected
    try:
        __import__("interface.group2.component_gt")
    except ImportError as exc:
        pytest.skip(f"the base's component_gt does not import here: {exc}")
    # an unrelated module of the same tree, imported first, no longer changes the digest
    assert perception.g2_modules(code_root)["files"] == first["files"]
    # a G2_benchmark module outside the hashed folders, loaded in the same process, is refused rather than left out of the key
    code = "import sys\nsys.path.insert(0, sys.argv[1])\nimport G2_benchmark.training.losses\nfrom r2p_harness import perception\nperception.g2_modules(sys.argv[1])"
    result = subprocess.run([sys.executable, "-B", "-c", code, code_root.as_posix()], cwd=SRC, capture_output=True, text=True)
    assert result.returncode != 0 and "G2_benchmark/training/losses.py" in result.stderr and "lie outside the hashed folders" in result.stderr, result.stderr


def test_scoring_precision_restores_the_cudnn_flags_it_sets():
    _require_torch()
    import torch

    sys.path.insert(0, (SRC / "jwst_code").as_posix())
    try:
        from G2_benchmark.models import infer
    finally:
        sys.path.remove((SRC / "jwst_code").as_posix())
    before = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32)
    with perception.scoring_precision(infer, torch, True) as flags:
        assert flags["cudnn_deterministic"] and not flags["cudnn_benchmark"] and flags["cudnn_allow_tf32"] and not flags["grad_enabled"]
    assert (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32) == before
