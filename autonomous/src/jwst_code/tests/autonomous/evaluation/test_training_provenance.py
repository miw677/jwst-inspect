"""Tests corresponding to autonomous/evaluation/training_provenance.py and launchers/record_training_env.py."""

from autonomous.evaluation.training_provenance import TRAINING_ENV_SCHEMA
from autonomous.evaluation.training_provenance import bc_training_environment
from autonomous.evaluation.training_provenance import ppo_training_environment
from autonomous.evaluation.training_provenance import read_training_sidecar
from autonomous.evaluation.training_provenance import validate_training_environment
from autonomous.evaluation.training_provenance import write_training_sidecar
from launchers import record_training_env as cli
import json
import pytest


def test_old_bc_payload_still_yields_a_state_record_with_its_split_seeds():
    record = bc_training_environment({"feature_schema": "f-v1", "training_source": "scripted_truth_demonstrations",
                                      "splits": {"train": {"seeds": [3, 1]}, "test": {"seeds": [9]}}})
    assert record["render_condition"] == "not_in_loop" and record["observation"] == "state"
    assert record["seeds"] == {"train": [3, 1], "test": [9]}
    assert bc_training_environment({})["seeds"] == {}


def test_ppo_without_a_sidecar_is_reported_unknown_never_guessed(tmp_path):
    checkpoint = tmp_path / "model_10.pt"
    checkpoint.write_bytes(b"x")
    assert read_training_sidecar(checkpoint) is None
    assert ppo_training_environment(checkpoint)["render_condition"] == "unknown"


def test_sidecar_round_trip_refuses_silent_overwrite_and_bad_values(tmp_path):
    checkpoint = tmp_path / "model_10.pt"
    checkpoint.write_bytes(b"x")
    record = {"schema": TRAINING_ENV_SCHEMA, "policy": "ppo", "render_condition": "rasterized",
              "seeds": {"train": [1, 2]}}
    write_training_sidecar(checkpoint, record)
    assert ppo_training_environment(checkpoint) == record
    with pytest.raises(FileExistsError):
        write_training_sidecar(checkpoint, record)
    for bad in ({**record, "render_condition": "raytraced"}, {**record, "seeds": {"train": ["1"]}},
                {**record, "schema": "other"}):
        with pytest.raises(ValueError):
            validate_training_environment(bad)


def test_record_training_env_cli(tmp_path, capsys):
    checkpoint = tmp_path / "model_10.pt"
    checkpoint.write_bytes(b"x")
    argv = ["--checkpoint", str(checkpoint), "--render-condition", "path_traced", "--scene", "jwst",
            "--train-seeds", "1", "2", "--source", "rsl_rl PPO run 7"]
    assert cli.main(argv) == 0
    saved = json.loads((tmp_path / "training_env.json").read_text(encoding="utf-8"))
    assert saved["render_condition"] == "path_traced" and saved["seeds"]["train"] == [1, 2]
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    assert stop.value.code == 2 and "already exists" in capsys.readouterr().err
    assert cli.main([*argv, "--overwrite"]) == 0
