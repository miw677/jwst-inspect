"""The trainer on a tiny synthetic dataset (UNet, CPU): bitwise resume, a stop during epoch scoring, outputs, probe
mode, argument and slice checks, selection, the randomization options and distillation."""
import csv
import json
import threading

import pytest
import torch

from G2_benchmark.dataset.build import build_dataset, load_split_spec, write_dataset
from G2_benchmark.dataset.images import build_cache
from G2_benchmark.models.checkpoints import load_checkpoint
from G2_benchmark.models.group2_nets import UNet
from G2_benchmark.training import data as D, select, train
from tests.G2_benchmark.dataset_fixtures import write_g2_root, write_originals


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("train_cpu")
    root = tmp_path / "G2_model_output"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(write_g2_root(root, optionb=False)), encoding="utf-8")
    rows, meta = build_dataset(load_split_spec(spec_path), g2_root=root, dataset_id="tiny", workers=2)
    write_dataset(root / "datasets" / "tiny", rows, meta)
    build_cache(root / "datasets" / "tiny", root / "datasets" / "cache", workers=2)   # the trainer's default cache
    write_originals(root, kinds=("unet",), seeds=(3,))
    return root / "datasets" / "tiny"


def _args(dataset, out, *extra):
    return train.parse_args(["--model", "unet_ft", "--dataset", str(dataset), "--out", str(out), "--device", "cpu",
                             "--crop", "32", "--workers", "4", "--eval-workers", "0", "--epochs", "1",
                             "--val-every", "0", *extra])


def _state(out):
    blob = torch.load(out / train.CKPT_LAST, map_location="cpu", weights_only=True)
    return blob


def test_resume_after_sigterm_is_bitwise(dataset, tmp_path):
    # 13 training views at 2 per step: 7 optimizer steps in one epoch; stop after step 2 (view offset 4).
    straight = tmp_path / "straight"
    assert train.train(_args(dataset, straight, "--probe-every", "0")) == 0
    stop = threading.Event()

    def on_step(run):
        if run.step == 2:
            stop.set()

    resumed = tmp_path / "resumed"
    assert train.train(_args(dataset, resumed, "--probe-every", "0"), stop_event=stop,
                       on_step=on_step) == train.EXIT_INTERRUPTED
    halfway = _state(resumed)
    assert (halfway["epoch"], halfway["view_offset"], halfway["step"]) == (0, 4, 2)
    assert train.train(_args(dataset, resumed, "--probe-every", "0")) == 0
    a, b = _state(straight), _state(resumed)
    assert a["step"] == b["step"] == 7 and a["epoch"] == b["epoch"] == 1
    for part in ("model", "ema"):
        assert a[part].keys() == b[part].keys()
        assert all(torch.equal(a[part][key], b[part][key]) for key in a[part]), part
    first, second = a["optimizer"]["state"], b["optimizer"]["state"]
    assert all(torch.equal(first[k]["exp_avg"], second[k]["exp_avg"]) for k in first)
    assert a["epoch_rows"][0]["loss"] == b["epoch_rows"][0]["loss"]
    # A finished run resumes to nothing; a different recipe is refused.
    assert train.train(_args(dataset, resumed)) == 0
    with pytest.raises(ValueError, match="cannot resume"):
        train.train(_args(dataset, resumed, "--seed", "51"))
    with pytest.raises(FileExistsError):
        train.train(_args(dataset, resumed, "--resume", "never"))


def test_sigterm_during_epoch_scoring_exits_with_the_epoch_saved(dataset, tmp_path, monkeypatch):
    real = train.score_frames

    def signalled(*args, **kwargs):
        kwargs["stop_event"].set()                     # the signal arrives while the epoch's probe is being scored
        return real(*args, **kwargs)

    monkeypatch.setattr(train, "score_frames", signalled)
    out = tmp_path / "run"
    assert train.train(_args(dataset, out, "--epochs", "2")) == train.EXIT_INTERRUPTED
    state = _state(out)
    assert (state["epoch"], state["view_offset"], state["step"]) == (1, 0, 7)
    assert len(state["epoch_rows"]) == 1 and "probe_macro_8x3" not in state["epoch_rows"][0]
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["epoch"] for row in rows] == ["1"] and rows[0]["probe_macro_8x3"] == ""
    assert (out / rows[0]["snapshot"]).is_file()


def test_epochs_csv_snapshots_probe_scores_and_selection(dataset, tmp_path):
    out = tmp_path / "run"
    assert train.train(_args(dataset, out, "--epochs", "2", "--val-every", "1")) == 0
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["epoch"] for row in rows] == ["1", "2"] and rows[1]["step"] == "14"
    assert rows[0]["probe_macro_8x3"] and rows[0]["probe_mIoU_8class_raster"]
    assert rows[0]["scored_by"] == "in_training_screen" and rows[0]["val_macro_8x3"]
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["recipe"] == train.RECIPES["unet_ft"] and config["train_fingerprint"]
    assert config["train_seeds"] == [1001, 1002]
    snapshot = out / rows[1]["snapshot"]
    net, meta = load_checkpoint(snapshot)
    assert meta["provenance"]["epoch"] == 2 and meta["provenance"]["init_seed"] == 3
    assert meta["provenance"]["train_fingerprint"] == config["train_fingerprint"]
    assert meta["provenance"]["train_seeds"] == [1001, 1002]
    ema = {key[len("module."):]: value for key, value in _state(out)["ema"].items() if key.startswith("module.")}
    assert all(torch.equal(net.state_dict()[key], ema[key].float() if ema[key].is_floating_point() else ema[key])
               for key in ema)

    # Post-hoc selection on the (final) val split: screen, rescore, calibrate, best.pt.
    screened = select.score_snapshots(out, dataset, "val", frame_stride=2, device="cpu", workers=0)
    assert [row["epoch"] for row in screened] == [1, 2]
    epoch = select.choose_epoch(screened, top_k=2)
    assert epoch in (1, 2)
    bias, report = select.calibrate_bias(load_checkpoint(out / f"snapshots/epoch_{epoch:03d}_ema.pt")[0], dataset,
                                         px_per_class=64, device="cpu", workers=0)
    assert bias.shape == (10,) and bias[0] == bias[9] == 0 and report["sample_macro_after"] >= report[
        "sample_macro_before"]
    best = select.write_best(out, epoch, bias, {"schema": "test"})
    _, best_meta = load_checkpoint(best)
    assert best_meta["provenance"]["selected_epoch"] == epoch and len(best_meta["logit_bias"]) == 10
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        assert {row["scored_by"] for row in csv.DictReader(stream)} == {"post_hoc_screen"}

    # The whole selection, as the job runs it: the run trained on this dataset's training split.
    assert select.main(["--run", str(out), "--dataset", str(dataset), "--device", "cpu", "--workers", "0",
                        "--top-k", "2", "--px-per-class", "64"]) == 0
    selection = json.loads((out / select.SELECTION_NAME).read_text(encoding="utf-8"))
    assert selection["train_match"] is True and selection["train_fingerprint"] == config["train_fingerprint"]
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        assert "post_hoc" in {row["scored_by"] for row in csv.DictReader(stream)}
    # Both epochs were screened above, so the job reuses those scores and screens nothing again.
    assert selection["screen_reused_epochs"] == [1, 2] and selection["screen_new_epochs"] == []


def test_select_reuses_the_in_training_screen_and_screens_only_missing_epochs(dataset, tmp_path, monkeypatch):
    out = tmp_path / "reuse"
    assert train.train(_args(dataset, out, "--epochs", "2", "--val-every", "1")) == 0
    path = out / train.EPOCHS_NAME
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["scored_by"] for row in rows] == ["in_training_screen"] * 2
    rows[0].update(val_macro_8x3="", scored_by="")   # epoch 1 lost its screen (a run resumed after its scoring)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    calls = []
    original = select.score_snapshots
    monkeypatch.setattr(select, "score_snapshots", lambda *a, **k: calls.append(k.get("epochs")) or original(*a, **k))
    assert select.main(["--run", str(out), "--dataset", str(dataset), "--device", "cpu", "--workers", "0",
                        "--top-k", "1", "--no-bias"]) == 0
    selection = json.loads((out / select.SELECTION_NAME).read_text(encoding="utf-8"))
    assert selection["screen_reused_epochs"] == [2] and selection["screen_new_epochs"] == [1]
    assert calls[0] == [1] and len(calls[1]) == 1   # screen epoch 1 only, then the fp32 rescore of the top 1


def test_probe_steps_write_probe_json(dataset, tmp_path):
    out = tmp_path / "probe"
    assert train.train(_args(dataset, out, "--probe-steps", "3")) == 0
    probe = json.loads((out / train.PROBE_NAME).read_text(encoding="utf-8"))
    assert probe["steps"] == 3 and probe["crops_per_s"] > 0 and 0 <= probe["loader_stall_frac"] <= 1
    assert probe["slices_recipe"] == 3 and probe["s_per_step"] > 0


def test_parse_args_refuses_inconsistent_ablations(dataset, tmp_path):
    with pytest.raises(SystemExit):
        train.parse_args(["--model", "deeplab_ft", "--dataset", "d", "--out", "o", "--bn", "train"])
    with pytest.raises(SystemExit):
        train.parse_args(["--model", "unet_ft", "--dataset", "d", "--out", "o", "--late-crop", "1536"])
    with pytest.raises(SystemExit):
        train.parse_args(["--model", "unet_ft", "--dataset", "d", "--out", "o", "--late-crop", "1536",
                          "--late-epochs", "2", "--consistency", "js"])
    # UNet halves a crop three times (1500 -> 750 -> 375 -> 187 would not concatenate back); 2056 is the frame height.
    for extra in (["--crop", "1500"], ["--late-crop", "1500", "--late-epochs", "2"], ["--crop", "2064"]):
        with pytest.raises(SystemExit):
            train.parse_args(["--model", "unet_ft", "--dataset", "d", "--out", "o", *extra])
    assert train.parse_args(["--model", "unet_ft", "--dataset", "d", "--out", "o", "--late-crop", "1536",
                             "--late-epochs", "2"]).late_crop == 1536


def test_slice_check_refuses_a_trimmed_job():
    train.require_slices(4, {"SLURM_SHARDS_ON_NODE": "4"})
    train.require_slices(4, {})                                      # outside Slurm nothing is known
    with pytest.raises(SystemExit) as stop:
        train.require_slices(4, {"SLURM_SHARDS_ON_NODE": "2"})
    assert stop.value.code == train.EXIT_CONFIG


def test_param_groups_and_schedule():
    from G2_benchmark.models.deeplabv3plus import DeepLabV3Plus

    groups = train.param_groups(DeepLabV3Plus(10), "deeplabv3plus", train.RECIPES["deeplabv3plus"])
    lrs = {group["name"]: (group["lr"], group["weight_decay"]) for group in groups}
    assert lrs["backbone/decay"] == (1e-4, 1e-4) and lrs["backbone/no_decay"] == (1e-4, 0.0)
    assert lrs["aspp/decay"][0] == 3e-4 and lrs["decoder/decay"][0] == 1e-3 and lrs["decoder/no_decay"][1] == 0.0
    assert train.lr_scale(0, 10, 100) == pytest.approx(0.1) and train.lr_scale(9, 10, 100) == 1.0
    assert train.lr_scale(55, 10, 100) == pytest.approx(0.5) and train.lr_scale(100, 10, 100) == pytest.approx(0.0)


def test_a_raster_only_randomized_run_records_its_settings_and_scores_only_raster(dataset, tmp_path):
    from tests.G2_benchmark.dataset_fixtures import write_variant_runs

    runs = write_variant_runs(dataset, tmp_path / "variants", variants=2)
    sensor = tmp_path / "sensor.json"
    sensor.write_text(json.dumps({"gain": [0.8, 1.25], "blur_p": 0.0}), encoding="utf-8")
    out = tmp_path / "run"
    extra = ["--train-renderers", "raster", "--raster-variants", *map(str, runs), "--aug", "sensor",
             "--sensor-config", str(sensor), "--val-every", "1"]
    assert train.train(_args(dataset, out, *extra)) == 0
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["train_renderers"] == ["raster"] and config["aug"] == "sensor"
    assert config["sensor"]["gain"] == [0.8, 1.25] and config["sensor"]["blur_p"] == 0.0
    assert config["raster_variants"]["dirs"] == [str(run) for run in runs]
    assert config["raster_variants"]["variants_per_view"] == 2 and len(config["raster_variants"]["index_sha256"]) == 3
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        header, row = reader.fieldnames, next(reader)
    assert row["probe_mIoU_8class_raster"] and row["val_mIoU_8class_raster"]
    assert not [name for name in header if name.endswith(("_rt", "_pt"))]       # RT and PT never scored in training
    assert _state(out)["step"] == 7
    with pytest.raises(ValueError, match="cannot resume"):
        train.train(_args(dataset, out, "--train-renderers", "raster", "pt", "--raster-variants", *map(str, runs),
                          "--aug", "sensor", "--sensor-config", str(sensor)))
    with pytest.raises(ValueError, match="cannot resume"):
        train.train(_args(dataset, out, "--train-renderers", "raster", "--aug", "sensor", "--sensor-config",
                          str(sensor)))


def test_a_strong_randomized_run_records_its_appearance_and_wider_camera_settings(dataset, tmp_path):
    appearance = tmp_path / "appearance.json"
    appearance.write_text(json.dumps({"flare_p": 0.0}), encoding="utf-8")
    out = tmp_path / "strong"
    assert train.train(_args(dataset, out, "--train-renderers", "raster", "--aug", "strong", "--appearance-config",
                             str(appearance), "--val-every", "1")) == 0
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["aug"] == "strong" and config["sensor"] == D.load_sensor(D.STRONG_SENSOR)
    assert config["appearance"] == D.load_appearance({"flare_p": 0.0})
    with pytest.raises(ValueError, match="cannot resume"):
        train.train(_args(dataset, out, "--train-renderers", "raster", "--aug", "strong"))


def test_parse_args_refuses_inconsistent_randomization(dataset, tmp_path):
    base = ["--model", "unet_ft", "--dataset", "d", "--out", "o"]
    for extra in (["--sensor-config", "s.json"], ["--appearance-config", "a.json", "--aug", "sensor"],
                  ["--train-renderers", "rt", "--raster-variants", "run"],
                  ["--train-renderers", "rt", "rt"], ["--train-renderers", "raster", "--consistency", "js"]):
        with pytest.raises(SystemExit):
            train.parse_args([*base, *extra])
    args = train.parse_args([*base, "--train-renderers", "raster", "--raster-variants", "a", "b", "--aug", "sensor"])
    assert args.train_renderers == ["raster"] and [path.name for path in args.raster_variants] == ["a", "b"]


def test_a_targeted_run_records_its_extras_parts_ramp_and_copy_paste(dataset, tmp_path):
    sensor, parts = tmp_path / "sensor.json", tmp_path / "parts.json"
    sensor.write_text(json.dumps({"gain": [0.8, 1.25], "haze": [0.0, 0.05], "jpeg_p": 0.5}), encoding="utf-8")
    parts.write_text(json.dumps({"mirror_brightness": [0.5, 2.0], "sensor_shadow_p": 0.5}), encoding="utf-8")
    common = ["--train-renderers", "raster", "--aug", "sensor", "--sensor-config", str(sensor), "--part-config",
              str(parts)]
    out = tmp_path / "targeted"
    assert train.train(_args(dataset, out, *common, "--ramp-epochs", "3", "--ramp-start", "0.5",
                             "--copy-paste-p", "0.5", "--val-every", "1")) == 0
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["sensor"]["haze"] == [0.0, 0.05] and config["sensor"]["jpeg_p"] == 0.5
    assert set(D.SENSOR_EXTRAS) <= set(config["sensor"])
    assert config["parts"] == D.load_parts({"mirror_brightness": [0.5, 2.0], "sensor_shadow_p": 0.5})
    assert config["ramp"] == {"epochs": 3, "start": 0.5} and config["copy_paste"] == {"p": 0.5, "max_parts": 2}
    assert _state(out)["step"] > 0
    for changed in (["--ramp-epochs", "4", "--ramp-start", "0.5", "--copy-paste-p", "0.5"],
                    ["--ramp-epochs", "3", "--ramp-start", "0.5", "--copy-paste-p", "0.2"],
                    ["--copy-paste-p", "0.5"]):
        with pytest.raises(ValueError, match="cannot resume"):
            train.train(_args(dataset, out, *common, *changed))
    plain = tmp_path / "plain"
    assert train.train(_args(dataset, plain, "--train-renderers", "raster", "--aug", "sensor")) == 0
    config = json.loads((plain / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["parts"] is None and config["ramp"] is None and config["copy_paste"] is None
    assert not set(D.SENSOR_EXTRAS) & set(config["sensor"])


def test_parse_args_refuses_the_targeted_options_out_of_place(dataset, tmp_path):
    base = ["--model", "unet_ft", "--dataset", "d", "--out", "o"]
    for extra in (["--part-config", "p.json"], ["--ramp-epochs", "3"], ["--aug", "strong", "--ramp-epochs", "3"],
                  ["--aug", "sensor", "--copy-paste-p", "0.5"],
                  ["--train-renderers", "raster", "pt", "--copy-paste-p", "0.5"]):
        with pytest.raises(SystemExit):
            train.parse_args([*base, *extra])


def _teacher(dataset, path, fingerprint=None):
    """Group 2's UNet at init seed 3, the student's own start, saved as one of our snapshots (a teacher)."""
    from G2_benchmark.dataset.tables import read_dataset
    from G2_benchmark.models import checkpoints

    _, meta = read_dataset(dataset)
    model, init = checkpoints.build_contender("unet_ft", meta["roots"]["g2"], 3)
    provenance = {**init, "train_fingerprint": fingerprint or meta["train_fingerprint"]}
    checkpoints.save_checkpoint(path, "unet_ft", model.state_dict(), classes=meta["classes"], provenance=provenance)
    return path


def _first_step_kd(record):
    """An on_step hook keeping the distillation loss summed over the two views before the first update."""
    def on_step(run):
        if run.step == 1:
            record.append(run.acc["kd"])
    return on_step


def test_a_distilled_run_pulls_toward_teachers_that_see_its_own_crops(dataset, tmp_path):
    from G2_benchmark.capture.source_index import file_sha256

    teacher = _teacher(dataset, tmp_path / "teacher.pt")
    first = []
    out = tmp_path / "distilled"
    extra = ["--init-seed", "3", "--teacher", str(teacher), "--kd-weight", "2", "--kd-temperature", "2"]
    assert train.train(_args(dataset, out, *extra), on_step=_first_step_kd(first)) == 0
    # The teacher is the student's own start, so the two views before the first update cost nothing only if the
    # teacher saw exactly the student's crops.
    assert len(first) == 1 and first[0] < 1e-6
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["distill"] == {"teachers": [{"path": str(teacher), "sha256": file_sha256(teacher), "run_dir": None,
                                               "epoch": None}], "weight": 2.0, "temperature": 2.0}
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        assert float(next(csv.DictReader(stream))["loss_kd"]) > 0
    # Without the teacher, the same seed records no distillation and ends with other weights.
    plain = tmp_path / "plain"
    assert train.train(_args(dataset, plain, "--init-seed", "3")) == 0
    assert json.loads((plain / train.CONFIG_NAME).read_text(encoding="utf-8"))["distill"] is None
    with (plain / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        assert float(next(csv.DictReader(stream))["loss_kd"]) == 0.0
    a, b = _state(out)["model"], _state(plain)["model"]
    assert not all(torch.equal(a[key], b[key]) for key in a)
    # A teacher trained on another split is refused before anything trains.
    foreign = _teacher(dataset, tmp_path / "foreign.pt", fingerprint="another split")
    with pytest.raises(ValueError, match="another split"):
        train.train(_args(dataset, tmp_path / "foreign_run", "--teacher", str(foreign)))
    assert not (tmp_path / "foreign_run").exists()


def test_a_distilled_run_resumes_bitwise_and_refuses_other_teachers(dataset, tmp_path):
    teacher = _teacher(dataset, tmp_path / "teacher.pt")
    extra = ["--probe-every", "0", "--teacher", str(teacher)]
    straight = tmp_path / "straight"
    assert train.train(_args(dataset, straight, *extra)) == 0
    stop = threading.Event()

    def on_step(run):
        if run.step == 2:
            stop.set()

    resumed = tmp_path / "resumed"
    assert train.train(_args(dataset, resumed, *extra), stop_event=stop, on_step=on_step) == train.EXIT_INTERRUPTED
    assert train.train(_args(dataset, resumed, *extra)) == 0
    a, b = _state(straight), _state(resumed)
    for part in ("model", "ema"):
        assert all(torch.equal(a[part][key], b[part][key]) for key in a[part]), part
    assert a["epoch_rows"][0]["loss_kd"] == b["epoch_rows"][0]["loss_kd"] > 0
    other = straight / "snapshots" / "epoch_001_ema.pt"            # trained on the same split, other weights
    for changed in (["--teacher", str(other)], ["--teacher", str(teacher), "--kd-weight", "2"],
                    ["--teacher", str(teacher), "--kd-temperature", "2"], ["--teacher", str(teacher), str(teacher)],
                    []):
        with pytest.raises(ValueError, match="cannot resume"):
            train.train(_args(dataset, resumed, "--probe-every", "0", *changed))


def test_distillation_with_every_targeted_option_still_sees_the_students_crops(dataset, tmp_path):
    sensor, parts = tmp_path / "sensor.json", tmp_path / "parts.json"
    sensor.write_text(json.dumps({"gain": [0.8, 1.25], "haze_p": 1.0, "haze": [0.02, 0.05], "bloom_p": 1.0,
                                  "motion_blur_p": 1.0, "jpeg_p": 1.0}), encoding="utf-8")
    parts.write_text(json.dumps({"mirror_brightness": [0.5, 2.0], "sensor_shadow_p": 0.5}), encoding="utf-8")
    one, two = _teacher(dataset, tmp_path / "one.pt"), _teacher(dataset, tmp_path / "two.pt")
    first = []
    out = tmp_path / "all"
    assert train.train(_args(dataset, out, "--init-seed", "3", "--train-renderers", "raster", "--aug", "sensor",
                             "--sensor-config", str(sensor), "--part-config", str(parts), "--ramp-epochs", "3",
                             "--copy-paste-p", "1.0", "--teacher", str(one), str(two), "--val-every", "1"),
                       on_step=_first_step_kd(first)) == 0
    # Both teachers are the student's start: after the camera effects, part changes, ramp and paste, the views before
    # the first update cost nothing only if the teachers saw the same randomized crops.
    assert len(first) == 1 and first[0] < 1e-6
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert [teacher["path"] for teacher in config["distill"]["teachers"]] == [str(one), str(two)]
    assert config["ramp"]["epochs"] == 3 and config["copy_paste"]["p"] == 1.0 and config["parts"] is not None
    assert config["sensor"]["jpeg_p"] == 1.0
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert float(row["loss_kd"]) > 0 and row["val_mIoU_8class_raster"]


def test_parse_args_refuses_distillation_settings_out_of_place(dataset, tmp_path):
    base = ["--model", "unet_ft", "--dataset", "d", "--out", "o"]
    for extra in (["--kd-weight", "2"], ["--kd-temperature", "2"], ["--teacher", "t.pt", "--kd-weight", "0"],
                  ["--teacher", "t.pt", "--kd-temperature", "-1"], ["--teacher", "t.pt", "--kd-weight", "nan"]):
        with pytest.raises(SystemExit):
            train.parse_args([*base, *extra])
    args = train.parse_args([*base, "--teacher", "a.pt", "b.pt"])
    assert [path.name for path in args.teacher] == ["a.pt", "b.pt"]
    assert (args.kd_weight, args.kd_temperature) == (train.KD_DEFAULTS["weight"], train.KD_DEFAULTS["temperature"])
    assert train.parse_args(base).teacher is None


def test_a_turned_and_flipped_run_records_it_resumes_bitwise_and_refuses_a_change(dataset, tmp_path):
    extra = ["--probe-every", "0", "--geometry-p", "1.0"]
    straight = tmp_path / "straight"
    assert train.train(_args(dataset, straight, *extra)) == 0
    assert json.loads((straight / train.CONFIG_NAME).read_text(encoding="utf-8"))["geometry"] == {"p": 1.0}
    stop = threading.Event()

    def on_step(run):
        if run.step == 2:
            stop.set()

    resumed = tmp_path / "resumed"
    assert train.train(_args(dataset, resumed, *extra), stop_event=stop, on_step=on_step) == train.EXIT_INTERRUPTED
    assert train.train(_args(dataset, resumed, *extra)) == 0
    a, b = _state(straight), _state(resumed)
    for part in ("model", "ema"):
        assert all(torch.equal(a[part][key], b[part][key]) for key in a[part]), part
    # The same seed without flips and turns records none and ends with other weights.
    plain = tmp_path / "plain"
    assert train.train(_args(dataset, plain, "--probe-every", "0")) == 0
    assert json.loads((plain / train.CONFIG_NAME).read_text(encoding="utf-8"))["geometry"] is None
    c = _state(plain)["model"]
    assert not all(torch.equal(a["model"][key], c[key]) for key in c)
    for changed in (["--geometry-p", "0.5"], []):
        with pytest.raises(ValueError, match="cannot resume"):
            train.train(_args(dataset, resumed, "--probe-every", "0", *changed))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        train.train(_args(dataset, tmp_path / "bad", "--geometry-p", "1.5"))
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("extra", [["--aug", "sensor"], ["--aug", "strong"], ["--consistency", "js"],
                                   ["--late-crop", "64", "--late-epochs", "1"]],
                         ids=["sensor", "strong", "consistency", "late_crop"])
def test_flips_and_turns_train_with_each_other_option(dataset, tmp_path, extra):
    out = tmp_path / "run"
    assert train.train(_args(dataset, out, "--geometry-p", "1.0", "--val-every", "1", *extra)) == 0
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["geometry"] == {"p": 1.0} and _state(out)["step"] > 0
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert float(row["loss"]) > 0 and row["val_macro_8x3"] and row["probe_macro_8x3"]


def test_flips_and_turns_with_every_targeted_option_and_distillation(dataset, tmp_path):
    from tests.G2_benchmark.dataset_fixtures import write_variant_runs

    runs = write_variant_runs(dataset, tmp_path / "variants", variants=2)
    sensor, parts = tmp_path / "sensor.json", tmp_path / "parts.json"
    sensor.write_text(json.dumps({"gain": [0.8, 1.25], "haze_p": 1.0, "haze": [0.02, 0.05], "row_noise": [0.0, 0.02],
                                  "vignetting": [0.0, 0.5], "jpeg_p": 1.0}), encoding="utf-8")
    parts.write_text(json.dumps({"mirror_brightness": [0.5, 2.0], "sensor_shadow_p": 0.5}), encoding="utf-8")
    one, two = _teacher(dataset, tmp_path / "one.pt"), _teacher(dataset, tmp_path / "two.pt")
    first = []
    out = tmp_path / "all"
    assert train.train(_args(dataset, out, "--init-seed", "3", "--train-renderers", "raster", "--raster-variants",
                             *map(str, runs), "--aug", "sensor", "--sensor-config", str(sensor), "--part-config",
                             str(parts), "--ramp-epochs", "3", "--copy-paste-p", "1.0", "--geometry-p", "1.0",
                             "--teacher", str(one), str(two), "--val-every", "1"),
                       on_step=_first_step_kd(first)) == 0
    # Both teachers are the student's start: after the paste, the turn, the part changes and the camera effects, the
    # views before the first update cost nothing only if the teachers saw the same turned, randomized crops.
    assert len(first) == 1 and first[0] < 1e-6
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["geometry"] == {"p": 1.0} and config["copy_paste"]["p"] == 1.0 and config["ramp"]["epochs"] == 3
    assert config["parts"] is not None and config["raster_variants"]["variants_per_view"] == 2
    assert len(config["distill"]["teachers"]) == 2 and config["sensor"]["row_noise"] == [0.0, 0.02]
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert float(row["loss_kd"]) > 0 and row["val_mIoU_8class_raster"]


def test_parse_args_refuses_flips_and_turns_on_geo_photo(dataset, tmp_path):
    base = ["--model", "unet_ft", "--dataset", "d", "--out", "o"]
    with pytest.raises(SystemExit):
        train.parse_args([*base, "--aug", "geo_photo", "--geometry-p", "0.5"])
    assert train.parse_args([*base, "--aug", "sensor", "--geometry-p", "0.5"]).geometry_p == 0.5
    assert train.parse_args([*base, "--aug", "geo_photo"]).geometry_p == 0.0


@pytest.mark.parametrize("option", ["affine", "background", "reflection"])
def test_each_move_background_or_reflection_run_records_it_resumes_bitwise_and_refuses_a_change(dataset, tmp_path,
                                                                                               option):
    extra = ["--probe-every", "0", f"--{option}-p", "1.0"]
    straight = tmp_path / "straight"
    assert train.train(_args(dataset, straight, *extra)) == 0
    recorded = json.loads((straight / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert recorded[option]["p"] == 1.0 and all(recorded[other] is None for other in
                                                 {"affine", "background", "reflection"} - {option})
    stop = threading.Event()

    def on_step(run):
        if run.step == 2:
            stop.set()

    resumed = tmp_path / "resumed"
    assert train.train(_args(dataset, resumed, *extra), stop_event=stop, on_step=on_step) == train.EXIT_INTERRUPTED
    assert train.train(_args(dataset, resumed, *extra)) == 0
    a, b = _state(straight), _state(resumed)
    for part in ("model", "ema"):
        assert all(torch.equal(a[part][key], b[part][key]) for key in a[part]), part
    plain = tmp_path / "plain"
    assert train.train(_args(dataset, plain, "--probe-every", "0")) == 0
    c = _state(plain)["model"]
    assert not all(torch.equal(a["model"][key], c[key]) for key in c)
    for changed in ([f"--{option}-p", "0.5"], []):
        with pytest.raises(ValueError, match="cannot resume"):
            train.train(_args(dataset, resumed, "--probe-every", "0", *changed))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        train.train(_args(dataset, tmp_path / "bad", f"--{option}-p", "1.5"))
    assert not (tmp_path / "bad").exists()


def test_move_background_and_reflection_configs_are_read_recorded_and_need_their_p(dataset, tmp_path):
    configs = {"affine": {"shift": 0.1, "scale": [0.9, 1.1], "rotate_deg": 45.0},
               "background": {"stars_per_mpix": [500.0, 500.0], "speckle": [0.0, 0.0]},
               "reflection": {"parts": ["mirror"], "dark_p": 1.0}}
    extra = []
    for name, config in configs.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({**config, "p": 0.1}), encoding="utf-8")       # the flag's p wins over the file's
        extra += [f"--{name}-p", "0.75", f"--{name}-config", str(path)]
    out = tmp_path / "run"
    assert train.train(_args(dataset, out, "--probe-every", "0", *extra)) == 0
    recorded = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert recorded["affine"] == {**D.AFFINE_DEFAULTS, **configs["affine"], "p": 0.75}
    assert recorded["background"] == {**D.BACKGROUND_DEFAULTS, **configs["background"], "p": 0.75}
    assert recorded["reflection"] == {**D.REFLECTION_DEFAULTS, **configs["reflection"], "p": 0.75}
    base = ["--model", "unet_ft", "--dataset", "d", "--out", "o"]
    for name in configs:
        with pytest.raises(SystemExit):
            train.parse_args([*base, f"--{name}-config", str(tmp_path / f"{name}.json")])


@pytest.mark.parametrize("extra", [["--aug", "sensor"], ["--aug", "strong"], ["--aug", "geo_photo"],
                                   ["--consistency", "js"], ["--late-crop", "64", "--late-epochs", "1"]],
                         ids=["sensor", "strong", "geo_photo", "consistency", "late_crop"])
def test_moves_background_and_reflections_train_with_each_other_option(dataset, tmp_path, extra):
    out = tmp_path / "run"
    assert train.train(_args(dataset, out, "--affine-p", "1.0", "--background-p", "1.0", "--reflection-p", "1.0",
                             "--val-every", "1", *extra)) == 0
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["affine"]["p"] == config["background"]["p"] == config["reflection"]["p"] == 1.0
    assert _state(out)["step"] > 0
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert float(row["loss"]) > 0 and row["val_macro_8x3"] and row["probe_macro_8x3"]


def test_moves_background_and_reflections_with_every_targeted_option_and_distillation(dataset, tmp_path):
    from tests.G2_benchmark.dataset_fixtures import write_variant_runs

    runs = write_variant_runs(dataset, tmp_path / "variants", variants=2)
    sensor, parts = tmp_path / "sensor.json", tmp_path / "parts.json"
    sensor.write_text(json.dumps({"gain": [0.8, 1.25], "haze_p": 1.0, "haze": [0.02, 0.05], "row_noise": [0.0, 0.02],
                                  "vignetting": [0.0, 0.5], "jpeg_p": 1.0}), encoding="utf-8")
    parts.write_text(json.dumps({"mirror_brightness": [0.5, 2.0], "sensor_shadow_p": 0.5}), encoding="utf-8")
    one, two = _teacher(dataset, tmp_path / "one.pt"), _teacher(dataset, tmp_path / "two.pt")
    first = []
    out = tmp_path / "all"
    assert train.train(_args(dataset, out, "--init-seed", "3", "--train-renderers", "raster", "--raster-variants",
                             *map(str, runs), "--aug", "sensor", "--sensor-config", str(sensor), "--part-config",
                             str(parts), "--ramp-epochs", "3", "--copy-paste-p", "1.0", "--geometry-p", "1.0",
                             "--affine-p", "1.0", "--background-p", "1.0", "--reflection-p", "1.0",
                             "--teacher", str(one), str(two), "--val-every", "1"),
                       on_step=_first_step_kd(first)) == 0
    # The teachers are the student's start: before the first update the views cost nothing only if the teachers saw
    # the same pasted, turned, moved, starred, reflected and randomized crops as the student.
    assert len(first) == 1 and first[0] < 1e-6
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["affine"]["p"] == config["background"]["p"] == config["reflection"]["p"] == 1.0
    assert config["geometry"] == {"p": 1.0} and config["copy_paste"]["p"] == 1.0 and config["ramp"]["epochs"] == 3
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert float(row["loss_kd"]) > 0 and row["val_mIoU_8class_raster"]


def test_a_narrower_unet_trains_fresh_distils_records_its_width_and_refuses_another(dataset, tmp_path):
    out = tmp_path / "narrow"
    teacher = _teacher(dataset, tmp_path / "teacher.pt")             # Group 2's full-width UNet as the teacher
    assert train.train(_args(dataset, out, "--width", "8", "--bn", "train", "--teacher", str(teacher))) == 0
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["width"] == 8 and config["init_seed"] is None and config["bn"] == "train"
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        assert float(next(csv.DictReader(stream))["loss_kd"]) > 0
    net, meta = load_checkpoint(out / train.SNAPSHOT_DIR / "epoch_001_ema.pt")
    assert meta["arch"] == {"class": "UNetWidth", "kwargs": {"nc": 10, "width": 8}}
    assert meta["provenance"]["init_kind"] == "fresh" and meta["provenance"]["width"] == 8
    assert net.d1[0].weight.shape == (8, 3, 3, 3) and net.out.weight.shape == (10, 8, 1, 1)
    best, best_meta = load_checkpoint(select.write_best(out, 1, None, {}))     # selection keeps the network
    assert best_meta["arch"] == meta["arch"] and best.width == 8
    with pytest.raises(ValueError, match="width"):
        train.train(_args(dataset, out, "--width", "16", "--bn", "train", "--teacher", str(teacher)))
    # Without --width the same seed still starts from Group 2's UNet and records no width.
    plain = tmp_path / "plain"
    assert train.train(_args(dataset, plain, "--init-seed", "3")) == 0
    assert json.loads((plain / train.CONFIG_NAME).read_text(encoding="utf-8"))["width"] is None
    assert load_checkpoint(plain / train.SNAPSHOT_DIR / "epoch_001_ema.pt")[1]["arch"]["class"] == "UNet"


def test_parse_args_refuses_a_width_out_of_place(dataset, tmp_path):
    with pytest.raises(SystemExit):
        _args(dataset, tmp_path / "a", "--width", "8", "--init-seed", "3")      # a fresh network has no Group 2 start
    with pytest.raises(SystemExit):
        _args(dataset, tmp_path / "b", "--width", "0")
    with pytest.raises(SystemExit):
        train.parse_args(["--model", "deeplab_ft", "--dataset", str(dataset), "--out", str(tmp_path / "c"),
                          "--width", "8"])


def test_snapshot_epochs_write_only_those_and_the_last_and_train_the_same_weights(dataset, tmp_path):
    """--snapshot-epochs 2 on a 4-epoch run: snapshots after epochs 2 and 4 (the last) only, epochs.csv naming them and
    leaving the other epochs empty, the list in config.json; selection screens the snapshots there are; the weights
    after epoch 4 equal those of the same run writing every snapshot (the option changes only what is written)."""
    out = tmp_path / "sparse"
    assert train.train(_args(dataset, out, "--epochs", "4", "--snapshot-epochs", "2")) == 0
    assert sorted(p.name for p in (out / train.SNAPSHOT_DIR).iterdir()) == ["epoch_002_ema.pt", "epoch_004_ema.pt"]
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["snapshot"] for row in rows] == ["", "snapshots/epoch_002_ema.pt", "", "snapshots/epoch_004_ema.pt"]
    assert json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))["snapshot_epochs"] == [2]
    screened = select.score_snapshots(out, dataset, "val", frame_stride=2, device="cpu", workers=0)
    assert [row["epoch"] for row in screened] == [2, 4]
    every = tmp_path / "every"
    assert train.train(_args(dataset, every, "--epochs", "4")) == 0
    assert len(list((every / train.SNAPSHOT_DIR).iterdir())) == 4
    assert json.loads((every / train.CONFIG_NAME).read_text(encoding="utf-8"))["snapshot_epochs"] is None
    sparse = load_checkpoint(out / train.SNAPSHOT_DIR / "epoch_004_ema.pt")[0].state_dict()
    full = load_checkpoint(every / train.SNAPSHOT_DIR / "epoch_004_ema.pt")[0].state_dict()
    assert sparse.keys() == full.keys() and all(torch.equal(sparse[key], full[key]) for key in sparse)


def test_parse_args_refuses_snapshot_epochs_below_one(dataset, tmp_path):
    with pytest.raises(SystemExit):
        _args(dataset, tmp_path / "a", "--snapshot-epochs", "0")


def test_lr_scale_multiplies_every_parts_peak_rate_records_it_and_refuses_a_change_on_resume(dataset, tmp_path):
    """--lr-scale 2: every AdamW group's peak rate doubles with the parts' ratios kept (DeepLabV3+'s three parts); the
    run's learning-rate column is twice the default run's at every epoch (the same warm-up and cosine); config.json
    records 2.0 and the default records nothing (runs made before the option resume as before); the weights differ;
    a resume with another scale is refused."""
    from G2_benchmark.models.deeplabv3plus import DeepLabV3Plus

    recipe = train.RECIPES["deeplabv3plus"]
    base = {g["name"]: g["base_lr"] for g in train.param_groups(DeepLabV3Plus(10), "deeplabv3plus", recipe)}
    doubled = {g["name"]: g["base_lr"] for g in train.param_groups(DeepLabV3Plus(10), "deeplabv3plus", recipe, 2.0)}
    assert doubled.keys() == base.keys() and all(doubled[name] == pytest.approx(2 * base[name]) for name in base)
    default, faster = tmp_path / "default", tmp_path / "faster"
    assert train.train(_args(dataset, default, "--epochs", "2", "--probe-every", "0")) == 0
    assert train.train(_args(dataset, faster, "--epochs", "2", "--probe-every", "0", "--lr-scale", "2")) == 0
    columns = {}
    for name, out in (("default", default), ("faster", faster)):
        with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
            columns[name] = [float(row["lr_max"]) for row in csv.DictReader(stream)]
    assert len(columns["faster"]) == 2 and columns["faster"] == pytest.approx([2 * lr for lr in columns["default"]])
    assert json.loads((faster / train.CONFIG_NAME).read_text(encoding="utf-8"))["lr_scale"] == 2.0
    assert json.loads((default / train.CONFIG_NAME).read_text(encoding="utf-8"))["lr_scale"] is None
    a, b = _state(default)["model"], _state(faster)["model"]
    assert not all(torch.equal(a[key], b[key]) for key in a)
    for changed in ([], ["--lr-scale", "3"]):
        with pytest.raises(ValueError, match="cannot resume"):
            train.train(_args(dataset, faster, "--epochs", "2", "--probe-every", "0", *changed))


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_parse_args_refuses_a_learning_rate_scale_that_is_not_a_positive_number(dataset, tmp_path, value):
    with pytest.raises(SystemExit):
        _args(dataset, tmp_path / "a", "--lr-scale", value)


def test_clean_views_are_distilled_from_the_clean_teacher_and_recorded(dataset, tmp_path):
    """--clean-p 1: every view is clean, so the KD target is the clean teacher's. With the student's own start as the
    clean teacher and another network as the DR teacher, the first step's distillation costs nothing only if the clean
    teacher, not the DR teacher, saw the student's crops."""
    from G2_benchmark.capture.source_index import file_sha256
    from G2_benchmark.dataset.tables import read_dataset
    from G2_benchmark.models import checkpoints

    start = _teacher(dataset, tmp_path / "start.pt")                     # the student's own start
    _, meta = read_dataset(dataset)
    torch.manual_seed(9)
    other = tmp_path / "other.pt"
    checkpoints.save_checkpoint(other, "unet_ft", UNet(10).state_dict(), classes=meta["classes"],
                                provenance={"train_fingerprint": meta["train_fingerprint"]})
    randomized = ["--init-seed", "3", "--train-renderers", "raster", "--aug", "sensor"]
    first = []
    out = tmp_path / "clean"
    assert train.train(_args(dataset, out, *randomized, "--clean-p", "1", "--teacher", str(other),
                             "--clean-teacher", str(start)), on_step=_first_step_kd(first)) == 0
    assert len(first) == 1 and first[0] < 1e-6
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["clean"] == {"p": 1.0, "teachers": [{"path": str(start), "sha256": file_sha256(start),
                                                       "run_dir": None, "epoch": None}],
                               "weight": 1.0, "temperature": 1.0}
    assert config["distill"]["teachers"][0]["path"] == str(other)
    # The same run with the DR teacher on every view pays for the other network's predictions.
    dr_only = []
    assert train.train(_args(dataset, tmp_path / "dr", *randomized, "--clean-p", "1", "--teacher", str(other)),
                       on_step=_first_step_kd(dr_only)) == 0
    assert dr_only[0] > 1e-3
    assert json.loads((tmp_path / "dr" / train.CONFIG_NAME).read_text(encoding="utf-8"))["clean"]["teachers"] is None
    with pytest.raises(ValueError, match="clean"):                       # another share is another run
        train.train(_args(dataset, out, *randomized, "--clean-p", "0.5", "--teacher", str(other),
                          "--clean-teacher", str(start)))


def test_parse_args_refuses_clean_views_out_of_place(dataset, tmp_path):
    raster = ["--train-renderers", "raster"]
    with pytest.raises(SystemExit):
        _args(dataset, tmp_path / "a", "--clean-p", "0.5")                   # Raster-only training
    with pytest.raises(SystemExit):
        _args(dataset, tmp_path / "b", *raster, "--clean-p", "1.5")
    with pytest.raises(SystemExit):
        _args(dataset, tmp_path / "c", *raster, "--clean-teacher", str(tmp_path / "t.pt"))   # needs --clean-p
    with pytest.raises(SystemExit):
        _args(dataset, tmp_path / "d", *raster, "--aug", "geo_photo", "--clean-p", "0.5")
    with pytest.raises(SystemExit):
        _args(dataset, tmp_path / "e", *raster, "--clean-p", "0.5", "--kd-weight", "2")      # nothing to distil
    args = _args(dataset, tmp_path / "f", *raster, "--clean-p", "0.5", "--clean-teacher", str(tmp_path / "t.pt"))
    assert args.kd_weight == train.KD_DEFAULTS["weight"] and args.kd_temperature == train.KD_DEFAULTS["temperature"]


def _sharp_start(dataset, path, *, equivariant):
    """A UNet with Kaiming-normal kernels, saved as one of our snapshots: its activations keep their scale through
    the layers, so its predictions change across a crop and move when the crop is flipped (Group 2's trained UNet
    and PyTorch's default start predict nearly the same everywhere on these synthetic crops). equivariant averages
    every kernel over its flips, kept at its norm, so its prediction on a flipped crop is its prediction flipped.
    Both properties are checked here."""
    from G2_benchmark.dataset.tables import read_dataset
    from G2_benchmark.models import checkpoints

    _, meta = read_dataset(dataset)
    torch.manual_seed(11)
    model = UNet(10)
    state = model.state_dict()
    for key, value in state.items():
        if value.dim() == 4:
            kernel = torch.nn.init.kaiming_normal_(torch.empty_like(value), nonlinearity="relu")
            if equivariant:
                symmetric = (kernel + kernel.flip(-1) + kernel.flip(-2) + kernel.flip(-2, -1)) / 4
                kernel = symmetric * kernel.norm() / symmetric.norm()
            state[key] = kernel
    model.load_state_dict(state)
    model.eval()
    image = torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        probs = torch.softmax(model(image), 1)
        for dims in ([3], [2], [2, 3]):
            back = torch.flip(torch.softmax(model(torch.flip(image, dims)), 1), dims)
            assert float((torch.flip(probs, dims) - probs).abs().max()) > 0.1     # flips move the predictions
            assert (float((back - probs).abs().max()) < 1e-4) == equivariant      # undone only when equivariant
    checkpoints.save_checkpoint(path, "unet_ft", state, classes=meta["classes"],
                                provenance={"train_fingerprint": meta["train_fingerprint"]})
    return path


def test_teacher_flips_average_each_teacher_over_the_crops_flips(dataset, tmp_path):
    """--teacher-flips: each teacher's softmax is the mean over the crop and its horizontal, vertical and both flips,
    each prediction flipped back, as the scored ensembles read their members. With the student's own start as the
    teacher, the first step's distillation costs nothing without flips; with flips it still costs nothing for a
    flip-equivariant start (so every flip is undone) and costs something for an ordinary one (so the flips change the
    target). config.json records the flips; a resume without them, and the option without a teacher, are refused."""
    equivariant = _sharp_start(dataset, tmp_path / "equivariant.pt", equivariant=True)
    ordinary = _sharp_start(dataset, tmp_path / "ordinary.pt", equivariant=False)
    first = {}
    for name, start, flips in (("equivariant", equivariant, True), ("plain", ordinary, False),
                               ("ordinary", ordinary, True)):
        record = []
        assert train.train(_args(dataset, tmp_path / name, "--init-checkpoint", str(start), "--teacher", str(start),
                                 *(["--teacher-flips"] if flips else [])), on_step=_first_step_kd(record)) == 0
        first[name] = record[0]
    assert first["equivariant"] < 1e-6 and first["plain"] < 1e-6 and first["ordinary"] > 1e-3
    config = json.loads((tmp_path / "equivariant" / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["distill"]["flips"] == [[], [3], [2], [2, 3]]
    assert "flips" not in json.loads((tmp_path / "plain" / train.CONFIG_NAME).read_text(encoding="utf-8"))["distill"]
    with pytest.raises(ValueError, match="cannot resume"):
        train.train(_args(dataset, tmp_path / "equivariant", "--init-checkpoint", str(equivariant), "--teacher",
                          str(equivariant)))
    with pytest.raises(SystemExit):
        _args(dataset, tmp_path / "none", "--teacher-flips")


def test_a_run_starts_from_our_snapshot_keeps_its_network_and_refuses_other_starts(dataset, tmp_path):
    from G2_benchmark.capture.source_index import file_sha256

    narrow = tmp_path / "narrow"
    assert train.train(_args(dataset, narrow, "--width", "8", "--bn", "train")) == 0
    start = narrow / train.SNAPSHOT_DIR / "epoch_001_ema.pt"
    first = []
    out = tmp_path / "started"
    # The start as the teacher too: the first step's distillation costs nothing only if the student begins there.
    assert train.train(_args(dataset, out, "--init-checkpoint", str(start), "--teacher", str(start)),
                       on_step=_first_step_kd(first)) == 0
    assert len(first) == 1 and first[0] < 1e-6
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["init_checkpoint"]["path"] == str(start.resolve())
    assert config["init_checkpoint"]["sha256"] == file_sha256(start) and config["width"] is None
    net, meta = load_checkpoint(out / train.SNAPSHOT_DIR / "epoch_001_ema.pt")
    assert meta["arch"] == {"class": "UNetWidth", "kwargs": {"nc": 10, "width": 8}} and net.width == 8
    assert meta["provenance"]["init_kind"] == "snapshot" and meta["provenance"]["init_sha256"] == file_sha256(start)
    other = _teacher(dataset, tmp_path / "group2_start.pt")
    with pytest.raises(ValueError, match="init_checkpoint"):                # another start is another run
        train.train(_args(dataset, out, "--init-checkpoint", str(other), "--teacher", str(start)))
    foreign = _teacher(dataset, tmp_path / "foreign.pt", fingerprint="another split")
    with pytest.raises(ValueError, match="another split"):
        train.train(_args(dataset, tmp_path / "foreign_start", "--init-checkpoint", str(foreign)))
    for extra in (["--init-seed", "3"], ["--width", "8"]):
        with pytest.raises(SystemExit):
            _args(dataset, tmp_path / "x", "--init-checkpoint", str(start), *extra)


def test_the_split_family_admits_the_parent_of_a_scene_version_dataset():
    assert train.split_family({"train_fingerprint": "a"}) == {"a"}
    assert train.split_family({"train_fingerprint": "a", "derived_from": {"train_fingerprint": "b"}}) == {"a", "b"}


MIX_LOADERS = {"amp_mix": D.load_amp_mix, "randconv": D.load_randconv}


@pytest.mark.parametrize("option", ["amp_mix", "randconv"])
def test_an_amplitude_mixing_or_random_convolution_run_records_it_resumes_bitwise_and_refuses_a_change(dataset,
                                                                                                      tmp_path, option):
    flag = f"--{option.replace('_', '-')}-p"
    raster = ["--train-renderers", "raster", "--probe-every", "0"]
    extra = [*raster, flag, "1.0"]
    straight = tmp_path / "straight"
    assert train.train(_args(dataset, straight, *extra)) == 0
    recorded = json.loads((straight / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert recorded[option] == MIX_LOADERS[option]({"p": 1.0})
    assert all(recorded[other] is None for other in set(MIX_LOADERS) - {option})
    stop = threading.Event()

    def on_step(run):
        if run.step == 2:
            stop.set()

    resumed = tmp_path / "resumed"
    assert train.train(_args(dataset, resumed, *extra), stop_event=stop, on_step=on_step) == train.EXIT_INTERRUPTED
    assert train.train(_args(dataset, resumed, *extra)) == 0
    a, b = _state(straight), _state(resumed)
    for part in ("model", "ema"):
        assert all(torch.equal(a[part][key], b[part][key]) for key in a[part]), part
    plain = tmp_path / "plain"
    assert train.train(_args(dataset, plain, *raster)) == 0
    c = _state(plain)["model"]
    assert not all(torch.equal(a["model"][key], c[key]) for key in c)
    for changed in ([flag, "0.5"], []):
        with pytest.raises(ValueError, match="cannot resume"):
            train.train(_args(dataset, resumed, *raster, *changed))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        train.train(_args(dataset, tmp_path / "bad", *raster, flag, "1.5"))
    assert not (tmp_path / "bad").exists()


def test_amplitude_mixing_and_random_convolution_configs_are_read_recorded_and_need_their_p_and_raster_only(dataset,
                                                                                                          tmp_path):
    configs = {"amp_mix": {"lambda": [0.2, 0.6]}, "randconv": {"kernels": [3], "alpha": [0.5, 0.9]}}
    extra = ["--train-renderers", "raster", "--probe-every", "0"]
    for name, config in configs.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({**config, "p": 0.1}), encoding="utf-8")       # the flag's p wins over the file's
        extra += [f"--{name.replace('_', '-')}-p", "0.75", f"--{name.replace('_', '-')}-config", str(path)]
    out = tmp_path / "run"
    assert train.train(_args(dataset, out, *extra)) == 0
    recorded = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert recorded["amp_mix"] == {**D.AMP_MIX_DEFAULTS, **configs["amp_mix"], "p": 0.75}
    assert recorded["randconv"] == {**D.RANDCONV_DEFAULTS, **configs["randconv"], "p": 0.75}
    base = ["--model", "unet_ft", "--dataset", "d", "--out", "o"]
    for name in configs:
        flag = f"--{name.replace('_', '-')}"
        with pytest.raises(SystemExit):                                            # a config needs its p
            train.parse_args([*base, "--train-renderers", "raster", f"{flag}-config", str(tmp_path / f"{name}.json")])
        for renderers in ([], ["--train-renderers", "raster", "pt"], ["--train-renderers", "rt"]):
            with pytest.raises(SystemExit):                                        # Raster-only training
                train.parse_args([*base, *renderers, f"{flag}-p", "0.5"])
        assert getattr(train.parse_args([*base, "--train-renderers", "raster", f"{flag}-p", "0.5"]), f"{name}_p") == 0.5


@pytest.mark.parametrize("extra", [["--aug", "sensor"], ["--aug", "strong"], ["--aug", "geo_photo"],
                                   ["--late-crop", "64", "--late-epochs", "1"]],
                         ids=["sensor", "strong", "geo_photo", "late_crop"])
def test_amplitude_mixing_and_random_convolution_train_with_each_other_option(dataset, tmp_path, extra):
    out = tmp_path / "run"
    assert train.train(_args(dataset, out, "--train-renderers", "raster", "--amp-mix-p", "1.0", "--randconv-p", "1.0",
                             "--val-every", "1", *extra)) == 0
    config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["amp_mix"]["p"] == config["randconv"]["p"] == 1.0
    assert _state(out)["step"] > 0
    with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert float(row["loss"]) > 0 and row["val_mIoU_8class_raster"] and row["probe_macro_8x3"]


def test_amplitude_mixing_and_random_convolution_with_every_targeted_option_clean_views_and_distillation(dataset,
                                                                                                         tmp_path):
    from tests.G2_benchmark.dataset_fixtures import write_variant_runs

    runs = write_variant_runs(dataset, tmp_path / "variants", variants=2)
    parts = tmp_path / "parts.json"
    parts.write_text(json.dumps({"mirror_brightness": [0.5, 2.0], "sensor_shadow_p": 0.5}), encoding="utf-8")
    one, two = _teacher(dataset, tmp_path / "one.pt"), _teacher(dataset, tmp_path / "two.pt")
    every = ["--init-seed", "3", "--train-renderers", "raster", "--raster-variants", *map(str, runs), "--aug", "sensor",
             "--part-config", str(parts), "--ramp-epochs", "3", "--copy-paste-p", "1.0", "--geometry-p", "1.0",
             "--affine-p", "1.0", "--background-p", "1.0", "--reflection-p", "1.0", "--clean-p", "0.5",
             "--teacher", str(one), str(two), "--val-every", "1"]
    for name, chosen in (("amp_mix", ["--amp-mix-p", "1.0"]), ("randconv", ["--randconv-p", "1.0"]),
                         ("both", ["--amp-mix-p", "1.0", "--randconv-p", "1.0"])):
        first = []
        out = tmp_path / name
        assert train.train(_args(dataset, out, *every, *chosen), on_step=_first_step_kd(first)) == 0
        # The teachers are the student's start: before the first update the views cost nothing only if the teachers
        # saw the same mixed and convolved crops as the student.
        assert len(first) == 1 and first[0] < 1e-6, name
        config = json.loads((out / train.CONFIG_NAME).read_text(encoding="utf-8"))
        assert [config[key] is not None for key in MIX_LOADERS] == [name in ("amp_mix", "both"),
                                                                    name in ("randconv", "both")]
        assert config["clean"]["p"] == 0.5 and config["affine"]["p"] == config["reflection"]["p"] == 1.0
        with (out / train.EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        assert float(row["loss_kd"]) > 0 and row["val_mIoU_8class_raster"]
