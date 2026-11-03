"""Roman target identity, independent labels and scene-derived mission rules (no native GPU claims)."""
import json

import pytest

from autonomous.behavior_cloning.bc_model import mission_contract
from autonomous.behavior_cloning.p1_automl_search import optimization_settings
from autonomous.behavior_cloning.workflow import artifact_reference, describe_learning_workload
from autonomous.controllers.bc_controller import BCFlightController
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.evaluation.artifact_io import atomic_json
from interface import cli_runtime as cli
from interface.run_config import apply_to_args, validate_config
from interface.learning_requests import learning_base_config, prepare_learning_request, validate_learning_settings
from interface.group1.group1_adapter import GROUP1_SCENE_FILES, Group1SceneSpec, mission_config_from_group1
from interface.group1.group1_survey import (
    REGION_CLASSES, ROMAN_ASSET, ROMAN_REGION_CLASSES, _read_region_contract,
)
from launchers.run_autonomous import build_parser


@pytest.mark.parametrize("mode", ["headless", "webrtc"])
@pytest.mark.parametrize("controller", ["scripted", "bc"])
def test_dashboard_and_cli_preserve_roman_to_native_launcher(mode, controller):
    """The same submitted config reaches either worker without falling back to Solar or JWST."""
    argv = ["--scene", "roman", "--mode", mode, "--controller", controller]
    raw = {"scene": "group1", "group1_scene_mode": "roman", "stream": mode == "webrtc",
           "controller": controller}
    if controller == "bc":
        argv += ["--checkpoint", "/fixture/roman/policy.pt"]
        raw["checkpoint"] = "/fixture/roman/policy.pt"
    saved = validate_config(raw) if controller == "bc" else {}
    config = cli.flight_config(vars(cli.build_parser().parse_args(argv)), saved)
    assert config == validate_config(raw)
    native = build_parser().parse_args([])
    apply_to_args(native, raw_config=config)
    assert native.scene_source == "group1" and native.group1_scene_mode == "roman"
    assert GROUP1_SCENE_FILES[native.group1_scene_mode].name == "roman_scene.usda"


def test_bc_roman_search_and_later_workloads_use_the_selected_teacher(tmp_path):
    """Later stages read pinned Roman artifacts even when an unrelated scene remains in the form."""
    # Roman exports no viewpoint table, so its studies select the two families it can fly.
    args = vars(cli.build_parser().parse_args(["--stage", "all", "--scene", "roman",
                                               "--scenarios", "nominal", "maneuvers"]))
    request = prepare_learning_request(cli.learning_body(args, {}))
    assert request["stages"] == ["optimize", "collect", "train", "dagger", "validate"]
    study = optimization_settings(request["settings"])
    config = study["base_config"]
    assert config["group1_scene_mode"] == "roman"
    assert learning_base_config("roman")["group1_scene_mode"] == "roman"
    optimized = describe_learning_workload(request, stage="optimize")
    assert optimized["config"]["group1_scene_mode"] == "roman"
    teacher = tmp_path / "roman_teacher"
    for name, value in {"settings.json": study, "result.json": {"teacher_exported": True},
                        "teacher_run_config.json": config, "teacher_experiment.json": {"parameters": {}},
                        "acceptance_limits.json": study["limits"]}.items():
        atomic_json(teacher / name, value)
    teacher_ref = artifact_reference("teacher", teacher)
    dataset = tmp_path / "roman_dataset"
    atomic_json(dataset / "manifest.json", {"schema": "jwst-bc-demonstrations-v2", "status": "completed",
                "episodes": [{"completed": True, "qualified": True, "samples": 12}] * 4})
    atomic_json(dataset / "learning_context.json", {"teacher": teacher_ref})
    dataset_ref = artifact_reference("dataset", dataset)
    model = tmp_path / "roman_model"
    atomic_json(model / "bc_run_config.json", {**config, "controller": "bc"})
    atomic_json(model / "training_report.json", {"fixture_only": True})
    atomic_json(model / "learning_context.json", {"teacher": teacher_ref, "dataset": dataset_ref})
    (model / "policy.pt").write_bytes(b"fixture identity only; not a trained checkpoint")
    model_ref = artifact_reference("model", model)
    task = {"settings": validate_learning_settings({"scene": "jwst"}),
            "inputs": {"teacher": teacher_ref, "dataset": dataset_ref, "model": model_ref}}
    for stage in ("collect", "validate"):
        workload = describe_learning_workload(task, stage=stage)
        assert workload["config"]["group1_scene_mode"] == "roman"
    training = describe_learning_workload(task, stage="train")
    assert training["dataset"] == str(dataset)
    assert training["identity"]["dataset"] == dataset_ref


def test_roman_uses_its_zones_and_rejects_jwst_checkpoint():
    """A smaller published shell changes approach/abort distances and BC's normalization contract."""
    roman = Group1SceneSpec(ROMAN_ASSET, "/World", (0., 0., 0.),
                           8.9593058648, 12.4651212031, 18.6976818047, 10.5174460152, 10.5174460152,
                           (-.208, .001, 0.))
    cfg = mission_config_from_group1(FreeFlyerConfig(), roman)
    assert cfg.keepout_m == roman.keepout_m and cfg.standoff_m == roman.standoff_m
    assert cfg.standoff_m < cfg.abort_clearance_m < cfg.max_range_m
    assert cfg.standoff_m < cfg.approach_start_min_m <= cfg.approach_start_max_m < cfg.max_range_m
    jwst = Group1SceneSpec("jwst_scene.usda", "/World", (0., 0., 0.), 19.69, 27.39, 41.09, 23.11, 23.11)
    payload = {"mission_contract": mission_contract(mission_config_from_group1(FreeFlyerConfig(), jwst))}
    with pytest.raises(ValueError, match="physics/observation contract differs"):
        BCFlightController(cfg, "unused.pt", checkpoint_payload=payload)


def test_roman_semantics_are_independent_and_contract_changes_fail(tmp_path):
    registry = {"schema_version": "semantic_labels_v1", "label_attribute": "semantic:class", "classes": {
        "primary_mirror": {"group2_mask": "mirror"}, "secondary_mirror": {"group2_mask": "mirror"},
        "solar_array_sunshield": {"group2_mask": "solar"}}}
    path = tmp_path / "semantic_labels_v1.json"
    path.write_text(json.dumps(registry))
    classes, provenance = _read_region_contract("roman", path)
    assert classes == ROMAN_REGION_CLASSES and classes != REGION_CLASSES
    assert provenance["target"] == "roman" and provenance["asset"] == ROMAN_ASSET
    with pytest.raises(ValueError, match="Unsupported Group 1"):
        _read_region_contract("jwst", path)
    registry["classes"]["solar_array_sunshield"]["group2_mask"] = "mirror"
    path.write_text(json.dumps(registry))
    with pytest.raises(ValueError, match="solar_array_sunshield"):
        _read_region_contract("roman", path)


def test_solar_retains_jwst_region_contract(tmp_path):
    path = tmp_path / "surface_registry_v2.json"
    path.write_text(json.dumps({"schema": "surface-registry-v2", "frame": "/World", "regions": [
        {"name": "mirror_survey_zone", "classes": REGION_CLASSES[0]},
        {"name": "sunshield_survey_zone", "classes": REGION_CLASSES[1]}]}))
    assert _read_region_contract("solar", path) == _read_region_contract("jwst", path)
    with pytest.raises(ValueError, match="Unsupported Roman"):
        _read_region_contract("roman", path)
