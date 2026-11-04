"""Card 3.0: scores lined up along the flight, the gap and its running sum, and the self-describing delivery folder."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from autonomous.evaluation import delivery, r2p_along_path as ap

CLASSES = ap.CLASS_NAMES
MIRROR, SUNSHIELD, BUS, STRUCTURE = CLASSES.index("mirror"), CLASSES.index("sunshield"), CLASSES.index("bus"), CLASSES.index("structure")


def counts(**per_class):
    """A (10, 3) tp/fp/fn block from {class name: (tp, fp, fn)}."""
    block = np.zeros((len(CLASSES), 3), dtype=np.int64)
    for name, triple in per_class.items():
        block[CLASSES.index(name)] = triple
    return block


def write_synthetic(root: Path):
    """Two flights of three captures, two models, pairs tables and telemetry; returns the stats path and expectations."""
    flights = ["flightA", "flightB"]
    captures = [f"cap_{f}_{i}" for f in flights for i in range(3)]
    flight_of = [f for f in flights for _ in range(3)]
    keys = ["tier2_seed1_rt", "tier2_seed1_pt", "other_rt", "other_pt"]
    stats = np.zeros((len(keys), len(captures), len(CLASSES), 3), dtype=np.int64)
    # tier2_seed1: capture 0 rt: mirror IoU 0.5 (tp 10, fp 5, fn 5), sunshield 1.0 (tp 8) -> core 0.75; pt: both 1.0 -> core 1.0
    stats[0, 0] = counts(mirror=(10, 5, 5), sunshield=(8, 0, 0), structure=(1, 100, 100))
    stats[1, 0] = counts(mirror=(10, 0, 0), sunshield=(8, 0, 0))
    # capture 1: undefined under rt (no core pixels at all), defined under pt
    stats[0, 1] = counts(structure=(5, 5, 5))
    stats[1, 1] = counts(bus=(3, 1, 0))
    # capture 2: rt 0.25 (bus tp 1 fp 3), pt 0.5 (bus tp 1 fp 1) -> gap +0.25
    stats[0, 2] = counts(bus=(1, 3, 0))
    stats[1, 2] = counts(bus=(1, 1, 0))
    # flight B copies flight A for tier2_seed1
    stats[0, 3:6] = stats[0, 0:3]
    stats[1, 3:6] = stats[1, 0:3]
    # the other model: constant 0.4 rt / 0.4 pt everywhere (gap 0)
    for i in range(len(captures)):
        stats[2, i] = counts(mirror=(2, 3, 0))
        stats[3, i] = counts(mirror=(2, 3, 0))
    np.savez(root / "stats.npz", stats=stats, keys=np.asarray(keys), captures=np.asarray(captures), flights=np.asarray(flight_of))
    caps_root, tele_root = root / "captures", root / "flights"
    for f in flights:
        episode = caps_root / f / "episode_1"
        episode.mkdir(parents=True)
        with (episode / "pairs.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["capture_id", "episode_id", "control_step", "sim_time_s"])
            w.writeheader()
            # written out of order on purpose; flight order comes from control_step
            for cid, step in ((f"cap_{f}_2", 200), (f"cap_{f}_0", 0), (f"cap_{f}_1", 100)):
                w.writerow({"capture_id": cid, "episode_id": "1", "control_step": step, "sim_time_s": step * 0.5})
        metrics = tele_root / f / "metrics"
        metrics.mkdir(parents=True)
        with (metrics / "telemetry.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["step", "dt_s", "phase", "position_x_m", "position_y_m", "position_z_m"])
            w.writeheader()
            for step in range(0, 301):
                # 0.1 m per step along x: distance at step s is 0.1*s; phase switches at step 150
                w.writerow({"step": step, "dt_s": 0.5, "phase": "approach" if step < 150 else "orbit",
                            "position_x_m": 0.1 * step, "position_y_m": 0, "position_z_m": 0})
    return root / "stats.npz", caps_root, tele_root, flights


def test_core_score_leaves_out_classes_without_pixels_and_is_none_without_core():
    core = [CLASSES.index(n) for n in ap.CORE_NAMES]
    block = counts(mirror=(10, 5, 5), sunshield=(8, 0, 0), structure=(1, 100, 100))
    assert ap.core_score(block[:, 0], block[:, 1], block[:, 2], core) == pytest.approx(0.75)
    block = counts(structure=(5, 5, 5))
    assert ap.core_score(block[:, 0], block[:, 1], block[:, 2], core) is None


def test_scores_line_up_in_flight_order_with_gap_running_sum_and_undefined_marks(tmp_path):
    stats_path, caps_root, tele_root, flights = write_synthetic(tmp_path)
    stats = ap.read_stats(stats_path)
    assert set(stats["scores"]) == {"tier2_seed1", "other"} and stats["flight_of"]["cap_flightB_1"] == "flightB"
    pairs = ap.read_pairs(caps_root, "flightA")
    telemetry = ap.read_telemetry(tele_root, "flightA")
    rows = ap.along_path(stats["scores"], pairs, telemetry, [c for c in stats["captures"] if stats["flight_of"][c] == "flightA"],
                         ["tier2_seed1", "other"])
    assert [r["capture_id"] for r in rows] == ["cap_flightA_0", "cap_flightA_1", "cap_flightA_2"], "flight order from control_step"
    assert [r["control_step"] for r in rows] == [0, 100, 200] and [r["sim_time_s"] for r in rows] == [0.0, 50.0, 100.0]
    assert [r["distance_m"] for r in rows] == pytest.approx([0.0, 10.0, 20.0]) and [r["phase"] for r in rows] == ["approach", "approach", "orbit"]
    a = [(r["tier2_seed1_rt"], r["tier2_seed1_pt"], r["tier2_seed1_gap"], r["tier2_seed1_running_gap"], r["tier2_seed1_defined"]) for r in rows]
    assert a[0] == (pytest.approx(0.75), pytest.approx(1.0), pytest.approx(0.25), pytest.approx(0.25), 1)
    assert a[1] == (None, pytest.approx(0.75), None, None, 0), "no core pixels under rt: undefined, no gap, running sum untouched"
    assert a[2] == (pytest.approx(0.25), pytest.approx(0.5), pytest.approx(0.25), pytest.approx(0.5), 1)
    assert all(r["other_gap"] == pytest.approx(0.0) and r["other_defined"] == 1 for r in rows)
    summary = {s["model"]: s for s in ap.summarize("flightA", rows, ["tier2_seed1", "other"])}
    assert summary["tier2_seed1"]["defined"] == 2 and summary["tier2_seed1"]["undefined"] == 1
    assert summary["tier2_seed1"]["mean_gap"] == pytest.approx(0.25) and summary["tier2_seed1"]["final_running_gap"] == pytest.approx(0.5)
    assert summary["tier2_seed1"]["pt_better_fraction"] == 1.0 and summary["other"]["pt_better_fraction"] == 0.0


def test_per_frame_table_adds_a_model_from_our_scorer(tmp_path):
    path = tmp_path / "per_frame.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model_id", "capture_id", "renderer", "mIoU_core", "seen"])
        w.writeheader()
        w.writerow({"model_id": "deeplab_ft", "capture_id": "c1", "renderer": "rt", "mIoU_core": "0.4", "seen": "true"})
        w.writerow({"model_id": "deeplab_ft", "capture_id": "c1", "renderer": "pt", "mIoU_core": "0.6", "seen": "true"})
        w.writerow({"model_id": "deeplab_ft", "capture_id": "c2", "renderer": "rt", "mIoU_core": "", "seen": "false"})
        w.writerow({"model_id": "deeplab_ft", "capture_id": "c1", "renderer": "raster", "mIoU_core": "0.9", "seen": "true"})
    scores = ap.read_per_frame(path, "our fine-tuned copy")
    assert scores == {"our fine-tuned copy": {"rt": {"c1": 0.4, "c2": None}, "pt": {"c1": 0.6}, "seen": {"c1": True, "c2": False}}}, "raster rows are left out"
    rows = ap.along_path(scores, {"c1": {"control_step": 0, "sim_time_s": 0.0}, "c2": {"control_step": 10, "sim_time_s": 1.0}},
                         {"steps": np.array([0, 10]), "distance": np.array([0.0, 1.0]), "phase": ["a", "a"], "time_s": np.array([0.0, 1.0])},
                         ["c1", "c2"], ["our fine-tuned copy"])
    assert [r["our fine-tuned copy_seen"] for r in rows] == [1, 0]
    assert ap.summarize("f", rows, ["our fine-tuned copy"])[0]["seen"] == 1


def test_main_writes_the_delivery_folder_that_explains_itself(tmp_path):
    stats_path, caps_root, tele_root, flights = write_synthetic(tmp_path)
    out = tmp_path / "delivery"
    assert ap.main(["--stats", str(stats_path), "--captures-root", str(caps_root), "--telemetry-root", str(tele_root),
                    "--out", str(out), "--code-head", "deadbee"]) == 0
    for f in flights:
        assert (out / f / "along_path.csv").is_file() and (out / f / "along_path.png").stat().st_size > 1000
        assert (out / f / "along_path.columns.json").is_file()
    inventory = json.loads((out / "DELIVERY.json").read_text())
    assert inventory["schema"] == delivery.SCHEMA and set(inventory["tables"]) == {f"{f}/along_path.csv" for f in flights} | {"summary.csv"}
    assert inventory["provenance"]["code_head"] == "deadbee" and inventory["provenance"]["core_classes"] == list(ap.CORE_NAMES)
    with (out / "flightA" / "along_path.csv").open(newline="") as fh:
        header = next(csv.reader(fh))
    columns = json.loads((out / "flightA" / "along_path.columns.json").read_text())
    assert list(columns) == header and all(columns.values()), "every column is explained"
    readme = (out / "README.md").read_text()
    assert "path-traced minus fast-rendered" in readme and "flightA/along_path.png" in readme
    manifest = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in (out / "MANIFEST.sha256").read_text().splitlines()}
    assert "MANIFEST.sha256" not in manifest and "README.md" in manifest and "flightB/along_path.png" in manifest
    for relative, digest in manifest.items():
        assert hashlib.sha256((out / relative).read_bytes()).hexdigest() == digest
    summary = list(csv.DictReader((out / "summary.csv").open(newline="")))
    assert len(summary) == 4 and {s["model"] for s in summary} == {"tier2_seed1", "other"}


def test_main_refuses_a_bold_model_that_is_not_in_the_inputs(tmp_path, capsys):
    stats_path, caps_root, tele_root, _ = write_synthetic(tmp_path)
    assert ap.main(["--stats", str(stats_path), "--captures-root", str(caps_root), "--telemetry-root", str(tele_root),
                    "--out", str(tmp_path / "d"), "--bold", "nonesuch"]) == 2
    assert "nonesuch" in capsys.readouterr().err


def test_delivery_writer_refuses_an_undocumented_column(tmp_path):
    folder = tmp_path / "d"
    delivery.write_csv(folder / "t.csv", [{"a": 1, "b": 2}], ["a", "b"])
    with pytest.raises(ValueError, match="missing \\['b'\\]"):
        delivery.write_delivery(folder, title="t", summary=[], tables={"t.csv": {"a": "the a"}}, figures=[], provenance={})
    delivery.write_delivery(folder, title="t", summary=["one line"], tables={"t.csv": {"a": "the a", "b": "the b"}}, figures=[], provenance={"k": 1})
    assert json.loads((folder / "t.columns.json").read_text()) == {"a": "the a", "b": "the b"}
