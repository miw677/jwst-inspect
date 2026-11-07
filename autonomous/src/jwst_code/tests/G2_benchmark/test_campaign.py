"""Training campaigns: the doubling rule, reading eval.score's summary, the gates, and the inputs a campaign stages."""
import csv
import json

import pytest

from G2_benchmark.dataset.build import build_dataset, load_split_spec, write_dataset
from G2_benchmark.dataset.images import build_cache, cache_file
from G2_benchmark.dataset.tables import read_dataset
from G2_benchmark.models.checkpoints import ORIGINAL_MANIFEST
from G2_benchmark.training import campaign as C, run_inputs as R, train
from tests.G2_benchmark.dataset_fixtures import write_g2_root, write_originals

RULE = {"pt_gain_pts": 1.0, "other_gain_pts": 3.0, "metric": "mIoU_8class", "mask_scope": "own", "subset": "all"}


def test_rule_continues_on_a_path_traced_gain_past_one_point():
    previous = {"pt": 0.430, "raster": 0.600, "rt": 0.500}
    verdict = C.decide({"pt": 0.461, "raster": 0.605, "rt": 0.505}, previous, RULE)
    assert verdict["decision"] == "continue" and verdict["gains_pts"]["pt"] == pytest.approx(3.1)


def test_rule_continues_on_a_raster_or_rt_gain_past_three_points():
    previous = {"pt": 0.430, "raster": 0.600, "rt": 0.500}
    assert C.decide({"pt": 0.435, "raster": 0.640, "rt": 0.500}, previous, RULE)["decision"] == "continue"
    assert C.decide({"pt": 0.435, "raster": 0.600, "rt": 0.540}, previous, RULE)["decision"] == "continue"


def test_rule_stops_when_no_gain_passes_and_at_the_bar_exactly():
    previous = {"pt": 0.430, "raster": 0.600, "rt": 0.500}
    verdict = C.decide({"pt": 0.440, "raster": 0.630, "rt": 0.530}, previous, RULE)
    assert verdict["decision"] == "stop" and verdict["passed"] == []


def test_rule_first_decision_point_continues_and_missing_renderers_refused():
    assert C.decide({"pt": 0.4, "raster": 0.6, "rt": 0.5}, None, RULE)["decision"] == "continue"
    with pytest.raises(ValueError, match="renderers"):
        C.decide({"pt": 0.4, "raster": 0.6}, {"pt": 0.3, "raster": 0.5, "rt": 0.4}, RULE)


def test_a_rule_naming_its_renderers_judges_only_those():
    """rule["renderers"]: a score set without path-traced views (Christian's scene) is judged on Raster and real time;
    the default still needs all three, and a renderer outside the three is refused."""
    rule = {**RULE, "renderers": ["raster", "rt"]}
    previous = {"raster": 0.600, "rt": 0.500}
    assert C.decide({"raster": 0.640, "rt": 0.500}, previous, rule)["decision"] == "continue"
    stop = C.decide({"raster": 0.620, "rt": 0.520}, previous, rule)
    assert stop["decision"] == "stop" and set(stop["gains_pts"]) == {"raster", "rt"} and stop["passed"] == []
    with pytest.raises(ValueError, match="renderers"):
        C.decide({"raster": 0.640, "rt": 0.500}, previous, RULE)
    with pytest.raises(ValueError, match="renderers"):
        C.decide({"raster": 0.640}, previous, rule)
    with pytest.raises(ValueError, match="renderers"):
        C.decide({"raster": 0.640, "rt": 0.500}, previous, {**RULE, "renderers": ["real"]})


def test_read_scores_takes_the_rule_row_of_each_renderer(tmp_path):
    path = tmp_path / "eval" / "unet_ft" / "val" / "summary.csv"
    path.parent.mkdir(parents=True)
    fields = ["model_id", "renderer", "mask_scope", "subset", "metric_row", "iou"]
    rows = [{"model_id": "unet_ft/a_e240", "renderer": r, "mask_scope": "own", "subset": "all",
             "metric_row": "mIoU_8class", "iou": v} for r, v in (("pt", 0.46), ("raster", 0.61), ("rt", 0.52))]
    rows += [{"model_id": "unet_ft/a_e240", "renderer": "all", "mask_scope": "own", "subset": "all",
              "metric_row": "mIoU_8class", "iou": 0.5},
             {"model_id": "unet_ft/a_e240", "renderer": "pt", "mask_scope": "consensus", "subset": "all",
              "metric_row": "mIoU_8class", "iou": 0.9},
             {"model_id": "unet_ft/a_e120", "renderer": "pt", "mask_scope": "own", "subset": "all",
              "metric_row": "mIoU_8class", "iou": 0.43}]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    assert C.read_scores(tmp_path / "eval", "unet_ft/a_e240", RULE) == {"pt": 0.46, "raster": 0.61, "rt": 0.52}
    assert C.read_scores(tmp_path / "eval", "unet_ft/a_e120", RULE) == {"pt": 0.43}


def test_gates_collapse_stall_window_doublings_and_step_start(tmp_path):
    assert C.collapsed([0.60, 0.54, 0.54, 0.53], 0.60, 5.0, 3)
    assert not C.collapsed([0.54, 0.56, 0.54], 0.60, 5.0, 3)
    assert not C.collapsed([0.50, 0.50], 0.60, 5.0, 3)
    assert C.stall_window([], 4, 2400) == 2400 and C.stall_window([700.0, 800.0, 900.0], 4, 2400) == 3200
    assert C.next_target(244, [120, 240, 480, 960]) == 480 and C.next_target(960, [120, 240, 480, 960]) is None
    assert C.previous_doubling(480, [120, 240, 480]) == 240 and C.previous_doubling(120, [120, 240]) is None
    log = tmp_path / "step.log"
    log.write_text("[campaign] header\n")
    offset = log.stat().st_size
    log.write_text("[campaign] header\nsrun: Job step creation temporarily disabled, retrying\n")
    assert not C.step_wrote(log, offset)
    log.write_text("[campaign] header\n[g3-seg train] resumed\n")
    assert C.step_wrote(log, offset)


def test_allocate_gives_freed_cpus_to_the_longest_starved_runs():
    runs = [{"name": "base", "cpus": 2, "remaining_s": 0.0, "stall": 0.16},
            {"name": "cp", "cpus": 3, "remaining_s": 30000.0, "stall": 0.70},
            {"name": "shape2", "cpus": 5, "remaining_s": 80000.0, "stall": 0.66},
            {"name": "kd", "cpus": 5, "remaining_s": 82000.0, "stall": 0.59},
            {"name": "fed", "cpus": 4, "remaining_s": 90000.0, "stall": 0.02}]
    extra = C.allocate(3, runs, 0.10)
    assert sum(extra.values()) == 3 and set(extra) <= {"shape2", "kd"} and extra["kd"] >= 1
    assert C.allocate(2, [runs[0], runs[4]], 0.10) == {}
    assert C.allocate(0, runs, 0.10) == {}


def test_option_values_reads_teacher_paths():
    args = ["--aug", "sensor", "--teacher", "/a/e240.pt", "/b/e240.pt", "--geometry-p", "1"]
    assert R.option_values(args, "--teacher") == ["/a/e240.pt", "/b/e240.pt"]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("campaign")
    root = tmp_path / "G2_model_output"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(write_g2_root(root, optionb=False)), encoding="utf-8")
    rows, meta = build_dataset(load_split_spec(spec_path), g2_root=root, dataset_id="tiny", workers=2)
    dataset = root / "datasets" / "tiny"
    write_dataset(dataset, rows, meta)
    build_cache(dataset, root / "datasets" / "cache", workers=2)
    write_originals(root, kinds=("unet",), seeds=(3,))
    campaign_root = tmp_path / "attempt"
    out = campaign_root / "models" / "r1"
    assert train.train(train.parse_args(["--model", "unet_ft", "--dataset", str(dataset), "--out", str(out),
                                         "--device", "cpu", "--crop", "32", "--workers", "4", "--eval-workers", "0",
                                         "--epochs", "1", "--val-every", "0", "--probe-every", "0",
                                         "--train-renderers", "raster"])) == 0
    return dataset, root, campaign_root


def test_a_resume_reading_relocated_data_continues_bitwise(trained, tmp_path):
    import shutil

    import torch

    dataset, g2_root, _ = trained
    mirror = tmp_path / "mirror"
    shutil.copytree(g2_root, mirror)

    def args(out, epochs, *extra):
        return train.parse_args(["--model", "unet_ft", "--dataset", str(dataset), "--out", str(out), "--device", "cpu",
                                 "--crop", "32", "--workers", "4", "--eval-workers", "0", "--epochs", str(epochs),
                                 "--val-every", "0", "--probe-every", "0", "--train-renderers", "raster", *extra])

    straight, moved = tmp_path / "straight", tmp_path / "moved"
    assert train.train(args(straight, 2)) == 0
    stop_after_one = __import__("threading").Event()
    assert train.train(args(moved, 2), stop_event=stop_after_one,
                       on_step=lambda run: stop_after_one.set() if run.step == 3 else None) == train.EXIT_INTERRUPTED
    assert train.train(args(moved, 2, "--cache-root", str(mirror / "datasets" / "cache"),
                            "--g2-root", str(mirror))) == 0
    config = json.loads((moved / train.CONFIG_NAME).read_text())
    assert config["cache_root"] == str(mirror / "datasets" / "cache") and config["g2_root"] == str(mirror)
    assert [move["key"] for move in config["relocations"]] == ["cache_root", "g2_root"]
    a = torch.load(straight / train.CKPT_LAST, map_location="cpu", weights_only=True)
    b = torch.load(moved / train.CKPT_LAST, map_location="cpu", weights_only=True)
    assert a["step"] == b["step"]
    for part in ("model", "ema"):
        assert all(torch.equal(a[part][key], b[part][key]) for key in a[part])


def test_campaign_inputs_list_what_a_raster_run_opens(trained):
    dataset, g2_root, campaign_root = trained
    campaign = {"schema": C.CAMPAIGN_SCHEMA, "root": str(campaign_root), "dataset": str(dataset), "model": "unet_ft",
                "train_renderers": ["raster"], "score_set": "val", "doublings": [1, 2], "rule": RULE,
                "runs": [{"name": "r1", "target": 2, "args": ["--train-renderers", "raster"]}]}
    paths, totals = R.campaign_inputs(campaign)
    rows, _ = read_dataset(dataset)
    raster_train = [row for row in rows if row["split"] == "train" and row["renderer"] == "raster"
                    and row["duplicate_of"] is None]
    expected_cache = {cache_file(g2_root / "datasets" / "cache", row["image_sha256"]) for row in raster_train}
    assert expected_cache <= set(paths) and totals["cache"]["files"] == len(expected_cache)
    assert g2_root / ORIGINAL_MANIFEST in paths and g2_root / "inputs/models/unet/seed3/unet_best.pt" in paths
    assert campaign_root in paths and all(path.exists() for path in paths)
    rt_cache = {cache_file(g2_root / "datasets" / "cache", row["image_sha256"]) for row in rows
                if row["split"] == "train" and row["renderer"] == "rt" and row["image_sha256"]}
    assert not (rt_cache - expected_cache) & set(paths)


class ExitedStep:
    """A finished srun step as subprocess.Popen reports it (exit 137: srun after the step's SIGKILL, job 39099)."""

    def __init__(self, code):
        self.returncode, self.pid = code, 0

    def poll(self):
        return self.returncode


def stopped_step(tmp_path, *, epoch, target, code, stop_sent=True, restart_pending=False, snapshot=True):
    """A one-run campaign whose training step has exited at `epoch`; runs one poll of the loop on it and returns the
    campaign, the run and the steps it launched next."""
    root = tmp_path / "campaign"
    out = root / "models" / "r1"
    (out / "snapshots").mkdir(parents=True)
    with (out / "epochs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "wall_s", "skipped_steps"])
        writer.writeheader()
        for e in range(1, epoch + 1):
            writer.writerow({"epoch": e, "wall_s": 100.0, "skipped_steps": 0})
    if snapshot:
        (out / "snapshots" / f"epoch_{target:03d}_ema.pt").write_bytes(b"snapshot")
    spec = {"schema": C.CAMPAIGN_SCHEMA, "root": str(root), "model": "unet_ft", "dataset": str(tmp_path / "d.json"),
            "score_set": "val", "train_renderers": ["raster"], "doublings": [target], "rule": RULE,
            "runs": [{"name": "r1", "target": target}]}
    (tmp_path / "campaign.json").write_text(json.dumps(spec), encoding="utf-8")
    campaign = C.Campaign(tmp_path / "campaign.json")
    run, launched = campaign.runs[0], []
    run.start_training = lambda: launched.append("train")
    run.start_scoring = lambda: launched.append("score")
    run.state, run.proc, run.restart_pending = "training", ExitedStep(code), restart_pending
    run.stop_sent_at = 1.0 if stop_sent else None
    campaign._step(run)
    gates = [json.loads(line) for line in (root / "monitor" / "gates.jsonl").read_text().splitlines()] \
        if (root / "monitor" / "gates.jsonl").exists() else []
    return campaign, run, launched, gates


def test_a_step_killed_after_its_target_stop_is_scored(tmp_path):
    # srun ends the step on our SIGTERM and kills a trainer still finishing its epoch (39099: exit 137 at its target)
    campaign, run, launched, gates = stopped_step(tmp_path, epoch=120, target=120, code=137)
    assert launched == ["score"] and campaign.error is None
    assert gates[-1]["gate"] == "target" and gates[-1]["decision"] == "pass" and "killed (exit 137)" in gates[-1]["detail"]


def test_a_step_killed_at_its_target_without_the_snapshot_stops_the_campaign(tmp_path):
    campaign, run, launched, gates = stopped_step(tmp_path, epoch=120, target=120, code=137, snapshot=False)
    assert launched == [] and run.state == "error" and campaign.error == "r1: training exit 137"
    assert gates[-1]["gate"] == "training_step" and "after the stop request" in gates[-1]["detail"]


def test_a_step_killed_after_a_rebalance_stop_resumes(tmp_path):
    campaign, run, launched, _ = stopped_step(tmp_path, epoch=150, target=240, code=137, restart_pending=True)
    assert launched == ["train"] and campaign.error is None and not run.restart_pending


def test_saved_exits_and_unrequested_exits_keep_their_meaning(tmp_path):
    _, _, launched, _ = stopped_step(tmp_path / "a", epoch=120, target=120, code=C.TRAIN_SAVED)
    assert launched == ["score"]
    _, _, launched, _ = stopped_step(tmp_path / "b", epoch=150, target=240, code=0, restart_pending=True)
    assert launched == ["train"]
    campaign, run, launched, gates = stopped_step(tmp_path / "c", epoch=150, target=240, code=137, stop_sent=False)
    assert launched == [] and run.state == "error" and "without a stop request" in gates[-1]["detail"]


def test_campaign_inputs_carry_every_snapshot_a_run_reads(trained, tmp_path):
    dataset, _, campaign_root = trained
    snapshots = {flag: tmp_path / f"{flag.strip('-')}.pt" for flag in R.START_FLAGS}
    for path in snapshots.values():
        path.write_bytes(b"snapshot")
    args = ["--train-renderers", "raster", "--teacher", str(snapshots["--teacher"]), "--clean-p", "0.25",
            "--clean-teacher", str(snapshots["--clean-teacher"]),
            "--init-checkpoint", str(snapshots["--init-checkpoint"])]
    campaign = {"schema": C.CAMPAIGN_SCHEMA, "root": str(campaign_root), "dataset": str(dataset), "model": "unet_ft",
                "train_renderers": ["raster"], "score_set": "val", "doublings": [1, 2], "rule": RULE,
                "runs": [{"name": "r1", "target": 2, "args": args}]}
    paths, totals = R.campaign_inputs(campaign)
    assert set(snapshots.values()) <= set(paths) and totals["teachers"]["files"] == 3


def test_a_step_starts_from_the_package_path_after_a_restage_deleted_the_campaigns_directory(tmp_path, monkeypatch):
    """The AWS lane re-creates a checkout when it stages a later job of the same pull request on the node, deleting
    the directory the running campaign sits in (39641: its scoring step failed "srun: error: getcwd failed"). Every
    step starts from the package path again: srun is given --chdir, and the step's process starts in the directory
    now at that path."""
    import os
    import subprocess
    import sys

    package = tmp_path / "jwst_code"
    package.mkdir()
    monkeypatch.chdir(package)
    monkeypatch.setattr(C, "PACKAGE_ROOT", str(package))
    campaign, run, _, _ = stopped_step(tmp_path, epoch=120, target=120, code=C.TRAIN_SAVED)
    package.rmdir()                                    # the lane's re-staging: the campaign's directory goes,
    package.mkdir()                                    # and a new copy of the checkout takes its path
    (package / "staged").write_text("the new copy", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        os.getcwd()
    launched, popen = [], subprocess.Popen

    def step(command, **kwargs):
        """srun's step as the process it starts: it lists the directory it runs in."""
        launched.append(command)
        return popen([sys.executable, "-c", "import os; print('step sees', sorted(os.listdir(os.getcwd())))"],
                     **kwargs)

    monkeypatch.setattr(C.subprocess, "Popen", step)
    run._launch("score", 3, 4, 8, ["python", "-m", "G2_benchmark.eval.score"])
    assert run.proc.wait(timeout=60) == 0
    assert launched[0][:2] == ["srun", "--exact"] and f"--chdir={package}" in launched[0]
    assert "step sees ['staged']" in run.log("score").read_text(encoding="utf-8")
