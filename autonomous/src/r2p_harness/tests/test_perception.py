"""We check the perception-only paired scoring step: its metric math and tables on hand-computed masks, frame discovery and the journal on constructed records, the real proof attempt and Group 2 package, and, where torch exists, a full CPU pass of the frozen model on small constructed frames."""

from __future__ import annotations

import csv
import getpass
import hashlib
import json
import os
import subprocess
import sys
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


def _sealed_exports(root: Path, rows: list[dict], overall="pass") -> Path:
    """We write frame_records.csv, a validation report and the sha256 manifest under ROOT/exports as collect seals them."""
    exports = root / perception.EXPORTS_DIR
    columns = list(rows[0])
    export.write_csv(exports / perception.FRAME_RECORDS_FILE, rows, columns)
    export.atomic_write_json(exports / perception.VALIDATION_FILE, {"overall": overall, "checks": [{"name": "frame_pairing", "status": "pass"}, {"name": "clean_memory", "status": "pass" if overall == "pass" else "fail"}]})
    export.write_manifest(exports)
    return exports


def test_discover_holds_the_frame_records_to_the_sealed_manifest_and_the_validation_verdict(tmp_path):
    rows = [_row("p", RT, 0, RT), _row("p", RT, 0, PT)]
    exports = _sealed_exports(tmp_path, rows)
    found = perception.discover(tmp_path, [("p", RT), ("p", PT)], True)
    assert len(found["steps"]) == 1 and found["missions_without_frames"] == [["p", PT]]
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


def _step(run_id, step, sha=None, mask_path=None, size=None):
    frames = {label: {"image_sha256": sha or f"{label}{step}", "class_px": [1], "mask_sha256": "m", "mask_path": mask_path, "mask_file_sha256": None, "mask_file_bytes": size} for label in perception.RENDERER_LABELS}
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


def test_kept_steps_refuse_a_changed_image_and_rescore_a_missing_mask(tmp_path):
    steps = [{"pair_id": "p", "arm": RT, "episode_id": 1, "control_step": step, "images": {label: _image(f"{label}{step}.png", f"{label}{step}", label=label) for label in perception.RENDERER_LABELS}} for step in (0, 50)]
    mask = tmp_path / "m.png"
    mask.write_bytes(b"png")
    kept = {("p", RT, 1, 0): _step("r", 0, mask_path="m.png", size=3), ("p", RT, 1, 50): _step("r", 50, mask_path="gone.png", size=3)}
    usable, notes = perception.kept_steps_for(steps, kept, tmp_path, write_masks=True)
    assert list(usable) == [("p", RT, 1, 0)] and "gone.png" in notes[0]
    assert len(perception.kept_steps_for(steps, kept, tmp_path, write_masks=False)[0]) == 2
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


def _require_torch():
    """We skip by name where the interpreter has no torch or torchvision, as the jwst-dt test interpreter has none."""
    for name in ("torch", "torchvision"):
        try:
            __import__(name)
        except ImportError:
            pytest.skip(f"{name} is not installed in {sys.executable}; the scoring pass needs it")


def _constructed_attempt(root: Path) -> dict:
    """We build a two-mission attempt of small RGBA frames, two capture steps each, sealed as collect seals exports, and return its plan."""
    from PIL import Image

    generator = np.random.default_rng(50)
    plan = {"attempt_id": "r2p_test_perception", "pairs": [{"pair_id": "pp", "arms": [{"arm": RT}, {"arm": PT}]}]}
    rows = []
    for arm in (RT, PT):
        for step in (0, 50):
            base_pixels = generator.integers(0, 256, size=(*SMALL_HW, 4), dtype=np.uint8)
            for label in perception.RENDERER_LABELS:
                pixels = base_pixels if label == RT else np.clip(base_pixels.astype(int) + generator.integers(-40, 40, size=base_pixels.shape), 0, 255).astype(np.uint8)
                relative = f"pairs/pp/{arm}/run/step_{step:08d}/{'rgb_rt' if label == RT else 'rgb_pt'}.png"
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pixels, mode="RGBA").save(path)
                rows.append({**_row("pp", arm, step, label, path=relative, sha=export.sha256_file(path)), "image_bytes": str(path.stat().st_size)})
    _sealed_exports(root, rows)
    return plan


def _tables(root: Path, model_id: str) -> dict:
    folder = root / perception.EXPORTS_DIR / perception.PERCEPTION_DIR / model_id
    return {name: (folder / name).read_bytes() for name in (perception.FRAMES_FILE, perception.PAIRS_FILE, perception.MISSIONS_FILE)}


def _read(root: Path, model_id: str, name: str):
    path = root / perception.EXPORTS_DIR / perception.PERCEPTION_DIR / model_id / name
    if name.endswith(".json"):
        return json.loads(path.read_text(encoding="utf-8"))
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_cpu_scoring_pass_exports_consistent_tables_resumes_and_repeats_byte_for_byte(scratch_tmp_root, monkeypatch, capsys):
    _require_torch()
    if not (PACKAGE / perception.PACKAGE_MANIFEST).is_file():
        pytest.skip(f"real artifact absent: {PACKAGE}")
    from PIL import Image

    monkeypatch.setattr(sys, "path", list(sys.path))
    for name, value in (("R2P_PERCEPTION_DEVICE", "cpu"), ("R2P_PERCEPTION_WORKERS", "0"), ("R2P_PERCEPTION_ORIGINAL_INPUT_MODE", "native"), ("R2P_PERCEPTION_REQUIRE_PASS", "1")):
        monkeypatch.setenv(name, value)
    root = scratch_tmp_root / "attempt"
    plan = _constructed_attempt(root)
    assert perception.run(root, plan, ["deeplabv3_r50"], None) == perception.EXIT_OK
    release = json.loads((PACKAGE / perception.PACKAGE_RELEASE).read_text(encoding="utf-8"))
    model_id = f"{perception.ORIGINAL_MODEL}_s{release['recommended_model_seed']}_native"
    sidecar = _read(root, model_id, perception.SIDECAR_FILE)
    names = sidecar["model"]["class_names"]
    assert sidecar["model"]["model_id"] == model_id
    frames, pair_rows, missions = (_read(root, model_id, name) for name in (perception.FRAMES_FILE, perception.PAIRS_FILE, perception.MISSIONS_FILE))
    assert (len(frames), len(pair_rows), len(missions)) == (8, 4, 2)
    assert sidecar["device"]["type"] == "cpu" and sidecar["runs"][0]["clean"] and sidecar["seconds_per_image"] > 0
    assert sidecar["model"]["checkpoint_sha256"] == release["pins"][f"seed_{sidecar['model']['seed']}_checkpoint"]["sha256"]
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

    # a lost mask sends its step back to scoring, and only that step
    (root / frames[0]["mask_path"]).unlink()
    assert perception.run(root, plan, ["deeplabv3_r50"], None) == perception.EXIT_OK
    assert _read(root, model_id, perception.SIDECAR_FILE)["runs"][2]["stats"]["images_scored"] == 2
    assert _tables(root, model_id) == first_tables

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
