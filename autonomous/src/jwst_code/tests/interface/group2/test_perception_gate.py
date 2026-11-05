"""Tests corresponding to interface/group2/perception_gate.py: settings refusals, the spec, and the real model on real frames.

The model tests load Group 2's frozen DeepLabV3-R50 seed 1 from its package and score two real archived 2464x2056
frames of the v3 worker-ladder attempt on the CPU; they skip by name when either artifact is absent.
"""

from argparse import Namespace
from pathlib import Path
import ast
import csv
import getpass
import hashlib
import inspect
import io
import json
import os

import pytest

from interface.group2 import perception_gate as gate_module
from interface.group2 import perception_gate_rule as rule
from interface.group2.group2_storage import SAVE_INTERVALS

LADDER = Path(os.environ.get("JWST_TEST_GATE_LADDER_ATTEMPT") or
              f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_g309_v3_ladder/r2p_20261027T142010Z_f76e19c7")
SIDECAR = LADDER / "perception" / "deeplabv3_r50_s1_g2_squash" / "tables" / "sidecar.json"
FRAME_RECORDS = LADDER / "exports" / "frame_records.csv"
FORBIDDEN = ("autonomous.environment", "autonomous.controllers", "interface.isaac",
             "interface.group2.group2_capture", "interface.group2.group2_storage")
THETA = 0.25


def _spec(model: dict, **changes) -> dict:
    """A gate spec in the harness's shape around the real model block of the ladder scoring."""
    classes = model["classes"]
    names = [name for name, _ in sorted(classes.items(), key=lambda item: item[1])]
    spec = {
        "schema": gate_module.SPEC_SCHEMA, "policy_id": "scripted_gated_dwell",
        "model": {"kind": model["model"], "model": model["model"], "variant": model["variant"],
                  "model_id": model["model_id"], "input_mode": model["input_mode"], "checkpoint": model["checkpoint"],
                  "checkpoint_sha256": model["checkpoint_sha256"], "classes": classes},
        "class_names": names, "target_families": names[1:-1], "excluded_families": [names[0], names[-1]],
        "theta": THETA, "max_dwell_captures": 1, "enforce": True, "counterfactual": True, "device": "cpu",
        "batch_size": 1, "cudnn_deterministic": True, "mask_png_compress": 1, "calibration_sha256": "0" * 64,
    }
    spec.update(changes)
    return spec


def _write(path: Path, spec: dict) -> Path:
    path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _model_block() -> dict:
    if not SIDECAR.is_file():
        pytest.skip(f"real artifact absent: {SIDECAR}")
    model = json.loads(SIDECAR.read_text(encoding="utf-8"))["model"]
    if not Path(model["checkpoint"]).is_file():
        pytest.skip(f"real artifact absent: {model['checkpoint']}")
    return model


def _args(**changes) -> Namespace:
    values = dict(perception_gate="spec.json", perception_stream="realtime", controller="scripted",
                  group2_factory_root="/factory", group2_capture_every=50, group2_save_mode=2,
                  legacy_capture_storage=True, observation_delay_steps=0, command_delay_steps=0, u2_handoff=False,
                  bc_dataset_dir="", flight_experiment="")
    values.update(changes)
    return Namespace(**values)


def _config(**capture) -> dict:
    return {"capture": {"option": "optionA", "semantic_gt": False, "archive": True, **capture}}


def test_default_arguments_request_no_gate():
    assert gate_module.require_gate_settings(Namespace(controller="scripted"), _config(), SAVE_INTERVALS) is None


@pytest.mark.parametrize("args, config, message", [
    (_args(perception_stream=None), _config(), "given together"),
    (_args(perception_stream="lidar"), _config(), "is not one of"),
    (_args(controller="bc"), _config(), "Scripted law only"),
    (_args(bc_dataset_dir="/demos"), _config(), "bc-dataset-dir"),
    (_args(), None, "resolved run configuration"),
    (_args(group2_factory_root=""), _config(), "automatic capture"),
    (_args(), _config(option="optionB"), "capture.option"),
    (_args(), _config(semantic_gt=True), "semantic_gt"),
    (_args(group2_save_mode=3), _config(), "archive interval 100"),
    (_args(group2_save_mode=0), _config(), "archive interval None"),
    (_args(legacy_capture_storage=False), _config(archive=False), "archive interval None"),
    (_args(observation_delay_steps=1), _config(), "observation-delay-steps"),
    (_args(command_delay_steps=2), _config(), "command-delay-steps"),
    (_args(u2_handoff=True), _config(), "u2-handoff"),
])
def test_settings_refusals_before_kit(args, config, message):
    with pytest.raises(ValueError, match=message):
        gate_module.require_gate_settings(args, config, SAVE_INTERVALS)


def test_spec_class_table_checkpoint_and_ledgers_are_refused_before_kit(tmp_path):
    """The cheap checks that need no torch: Group 2's taxonomy rules, the checkpoint's sha256 and fresh ledgers."""
    from tests.helpers import perception_gate_spec

    good = perception_gate_spec(tmp_path / "good")
    out_dir = tmp_path / "metrics"
    assert gate_module.require_gate_settings(_args(perception_gate=str(good), run_id="r", out_dir=str(out_dir)),
                                             _config(), SAVE_INTERVALS)["theta"] == 0.5
    spec = json.loads(good.read_text(encoding="utf-8"))
    swapped = {**spec["model"]["classes"], "inspector": 8, "mli": 9}
    names = [name for name, _ in sorted(swapped.items(), key=lambda item: item[1])]
    cases = (
        ({"model": {**spec["model"], "classes": swapped}, "class_names": names, "target_families": names[1:-2] + [names[-1]],
          "excluded_families": [names[0], names[-2]]}, "taxonomy rules"),
        ({"model": {**spec["model"], "checkpoint_sha256": "0" * 64}}, "hashes to"),
        ({"model": {**spec["model"], "checkpoint": str(tmp_path / "absent.pt")}}, "is not a file"),
    )
    for changes, message in cases:
        path = _write(tmp_path / "bad.json", {**spec, **changes})
        with pytest.raises(ValueError, match=message):
            gate_module.require_gate_settings(_args(perception_gate=str(path)), _config(), SAVE_INTERVALS)
    for name in (gate_module.LEDGER_FILE, gate_module.POLICY_INPUTS_FILE):
        out_dir.mkdir(exist_ok=True)
        (out_dir / name).write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="already holds"):
            gate_module.require_gate_settings(_args(perception_gate=str(good), run_id="r", out_dir=str(out_dir)),
                                              _config(), SAVE_INTERVALS)
        # without a run id the launcher appends one to the folder later, so the check waits for the adapter's call
        assert gate_module.require_gate_settings(_args(perception_gate=str(good), out_dir=str(out_dir)), _config(),
                                                 SAVE_INTERVALS) is not None
        (out_dir / name).unlink()


def test_spec_refusals(tmp_path):
    model = _model_block()
    good = _write(tmp_path / "good.json", _spec(model))
    spec, digest = gate_module.load_spec(good)
    assert digest == hashlib.sha256(good.read_bytes()).hexdigest() and spec["theta"] == THETA
    accepted = gate_module.require_gate_settings(_args(perception_gate=str(good)), _config(), SAVE_INTERVALS)
    assert accepted == spec
    names = spec["class_names"]
    for changes, message in (({"schema": "other"}, "schema"), ({"theta": float("inf")}, "theta"),
                             ({"max_dwell_captures": 0}, "max_dwell_captures"), ({"batch_size": 2}, "batch_size"),
                             ({"target_families": names[1:]}, "split the classes"), ({"enforce": 1}, "enforce"),
                             ({"mask_png_compress": 10}, "mask_png_compress")):
        path = _write(tmp_path / "bad.json", _spec(model, **changes))
        with pytest.raises(ValueError, match=message):
            gate_module.load_spec(path)
    broken = dict(_spec(model))
    broken.pop("counterfactual")
    with pytest.raises(ValueError, match="spec lacks"):
        gate_module.load_spec(_write(tmp_path / "missing.json", broken))


def test_observe_takes_two_image_paths_and_the_gate_imports_no_state():
    parameters = list(inspect.signature(gate_module.PerceptionGate.observe).parameters)
    assert parameters == ["self", "episode", "control_step", "frame_id", "acting_image", "counterfactual_image"]
    tree = ast.parse(Path(gate_module.__file__).read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported += [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
    assert not [name for name in imported if any(name == p or name.startswith(p + ".") for p in FORBIDDEN)]


@pytest.fixture(scope="module")
def frames() -> dict:
    """The first captured step of the ladder's rasterized arm: its real-time and path-traced PNGs."""
    if not FRAME_RECORDS.is_file():
        pytest.skip(f"real artifact absent: {FRAME_RECORDS}")
    with FRAME_RECORDS.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["mode"] == "closed_loop_null"]
    first = rows[0]
    step = [row for row in rows if (row["pair_id"], row["arm"], row["control_step"]) ==
            (first["pair_id"], first["arm"], first["control_step"])]
    images = {row["renderer_label"]: LADDER / row["image_path"] for row in step}
    if not all(path.is_file() for path in images.values()):
        pytest.skip(f"real artifact absent: {images}")
    return {"frame_id": int(first["frame_id"]), "step": int(first["control_step"]), "images": images,
            "sha256": {row["renderer_label"]: row["image_sha256"] for row in step}}


@pytest.fixture(scope="module")
def gate(tmp_path_factory, frames):
    """One real gate on the CPU and one observed capture, built inside a check that torch's RNG did not move."""
    torch = pytest.importorskip("torch")
    model = _model_block()
    root = tmp_path_factory.mktemp("gate")
    spec_path = _write(root / "gate_spec.json", _spec(model))
    before = torch.get_rng_state()
    built = gate_module.PerceptionGate(spec_path, root / "metrics", "realtime")
    after = torch.get_rng_state()
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
             torch.backends.cudnn.deterministic)
    built.begin_episode(1)
    built.begin_step(1, frames["step"])
    labels = sorted(frames["images"])
    row = built.observe(1, frames["step"], frames["frame_id"], frames["images"][labels[1]], frames["images"][labels[0]])
    restored = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    built.close()
    yield {"gate": built, "row": row, "rng": (before, after), "flags": (flags, restored), "root": root, "model": model}


def test_construction_leaves_the_global_rng_and_observe_restores_every_flag(gate):
    torch = pytest.importorskip("torch")
    before, after = gate["rng"]
    assert torch.equal(before, after)
    flags, restored = gate["flags"]
    assert flags == restored


def test_ledger_records_each_image_and_the_rule_decision(gate, frames):
    built, row = gate["gate"], gate["row"]
    lines = [json.loads(line) for line in built.ledger_path.read_text(encoding="utf-8").splitlines()]
    assert [line["type"] for line in lines] == ["header", "capture"] and lines[1] == row
    assert lines[0]["spec_sha256"] == built.spec_sha256 and lines[0]["stream"] == "realtime"
    assert set(lines[0]["module_sha256"]) == set(gate_module.MODULE_FILES)
    labels = sorted(frames["images"])
    for image, label in ((row["acting"], labels[1]), (row["counterfactual"], labels[0])):
        assert image["image_sha256"] == frames["sha256"][label]
        assert sum(image["class_px"]) == image["pixels"] == image["width"] * image["height"]
        mask_file = built.out_dir / image["mask_file"]
        assert hashlib.sha256(mask_file.read_bytes()).hexdigest() == image["mask_file_sha256"]
        fraction = rule.target_fraction(image["class_px"], built.classes, built.target_families)
        assert image["target_fraction"] == fraction
        assert image["decision"] == rule.gate_decision(fraction, THETA, 0, 1)[0]
    assert row["streak_before"] == 0 and row["streak_after"] == (1 if row["acting"]["decision"] == rule.DWELL else 0)
    assert built.current() == {"decision": row["acting"]["decision"], "evidence_step": frames["step"],
                               "image_sha256": row["acting"]["image_sha256"]}


def test_masks_equal_the_g2_evaluation_path(gate, frames):
    """An independent G2_benchmark evaluation load (score.ModelSpec without a net) and decode_rgb of the file path
    give the gate's network weights, the gate's decoded pixels and the gate's masks."""
    torch = pytest.importorskip("torch")
    import numpy as np
    from G2_benchmark.dataset.images import decode_rgb
    from G2_benchmark.eval import score
    from G2_benchmark.models import infer

    built, row, model = gate["gate"], gate["row"], gate["model"]
    independent = score.ModelSpec(model["model_id"], model["model"], model["variant"], model["input_mode"],
                                  Path(model["checkpoint"]), model["checkpoint_sha256"], kind=model["model"]).load("cpu")
    gate_state, own_state = built.net.state_dict(), independent.state_dict()
    assert list(gate_state) == list(own_state)
    assert all(torch.equal(gate_state[key], own_state[key]) for key in gate_state)
    labels = sorted(frames["images"])
    for image, label in ((row["acting"], labels[1]), (row["counterfactual"], labels[0])):
        path = frames["images"][label]
        rgb = decode_rgb(path)
        assert np.array_equal(rgb, decode_rgb(io.BytesIO(path.read_bytes())))
        with infer.eval_precision(False):
            mask = infer.predict(independent, infer.to_tensor(infer.prepare(rgb, model["input_mode"]), "cpu"),
                                 rgb.shape[:2]).numpy()
        assert hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest() == image["mask_sha256"]
        assert np.bincount(mask.reshape(-1), minlength=len(built.classes)).tolist() == image["class_px"]
    assert torch.backends.cudnn.deterministic is gate["flags"][0][3]


def test_archive_masks_is_an_optional_boolean_and_names_the_mask_beside_the_image(tmp_path):
    """Card 2.3 (2026-11-04): a spec may ask for each predicted mask to be copied beside its capture image; specs without
    the key behave as before, a non-boolean is refused, and the copy's path is the step folder's predicted_<stream>.png."""
    classes = {"background": 0, "mirror": 1, "structure": 2, "sunshield": 3, "bus": 4, "solar_array": 5, "antenna": 6,
               "sensor": 7, "mli": 8, "inspector": 9}
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"not a real checkpoint; load_spec reads no weights")
    model = {"model": "deeplabv3plus", "variant": "best", "model_id": "deeplabv3plus", "input_mode": "native",
             "checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
             "classes": classes}
    without = _write(tmp_path / "plain.json", _spec(model))
    spec, _digest = gate_module.load_spec(without)
    assert "archive_masks" not in spec and "archive_masks" in gate_module.OPTIONAL_SPEC_KEYS
    with_key = _write(tmp_path / "archive.json", _spec(model, archive_masks=True))
    assert gate_module.load_spec(with_key)[0]["archive_masks"] is True
    with pytest.raises(ValueError, match="archive_masks 'yes' must be true or false"):
        gate_module.load_spec(_write(tmp_path / "bad.json", _spec(model, archive_masks="yes")))
    image = tmp_path / "archive" / "episode_1" / "step_00000150" / "rgb_rt.png"
    assert gate_module.archive_mask_path(image, "realtime") == image.parent / "predicted_realtime.png"
    assert gate_module.archive_mask_path(str(image), "pathtraced").name == "predicted_pathtraced.png"
