"""Real small CPU searches verify held-out isolation; fixtures do not certify flight performance."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from autonomous.behavior_cloning.p2_dataset import load_demonstrations
from autonomous.evaluation.artifact_io import atomic_json
from autonomous.behavior_cloning.bc_model import FRAME_SIZE, load_checkpoint
from autonomous.behavior_cloning.p3_train import evaluate_final_test, train_candidate
from autonomous.behavior_cloning.p3_automl_search import tune_bc
from tests.autonomous.behavior_cloning.fixtures import fixture_dataset


def test_parallel_cpu_candidates_keep_one_split_and_resumable_study(tmp_path, monkeypatch):
    """Exercise actual spawned numerical workers; GPU performance remains a separate native measurement."""
    data, output = tmp_path / 'data', tmp_path / 'models'
    fixture_dataset(data, episodes=8)
    monkeypatch.setenv('JWST_GPU_WORKERS', '2')
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    settings = dict(trials=2, epochs=1, patience=2, seed=8, shortlist=2, device='cpu',
        space={'hidden_width': {'choices': [32, 64], 'value': 32},
               'hidden_layers': {'choices': [1, 2], 'value': 1}})
    state = tune_bc(data, output, **settings)
    reports = [json.loads((Path(entry['directory']) / 'training_report.json').read_text())
               for entry in state['trials']]
    assert state['workers'] == 2 and len(reports) == 2
    assert reports[0]['splits'] == reports[1]['splits']
    assert all(report['test'] is None for report in reports)
    assert tune_bc(data, output, resume=True, **settings)['trials'] == state['trials']


def test_real_tpe_training_reserves_test_and_resumes_without_new_trials(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    data, output = tmp_path / 'data', tmp_path / 'models'
    fixture_dataset(data, episodes=10)
    from autonomous.behavior_cloning import p3_train
    reads, networks = [], []
    original_read, original_network = p3_train.load_demonstrations, p3_train.BCNetwork

    def read_once(source):
        reads.append(source)
        return original_read(source)

    def fresh_network(*args, **kwargs):
        model = original_network(*args, **kwargs)
        networks.append(model)
        return model

    monkeypatch.setattr(p3_train, 'load_demonstrations', read_once)
    monkeypatch.setattr(p3_train, 'BCNetwork', fresh_network)
    space = {'hidden_width': {'choices': [32, 64], 'value': 32},
             'hidden_layers': {'choices': [1, 2], 'value': 1}}
    args = dict(space=space, trials=3, epochs=2, patience=2, seed=23, shortlist=2, device='cpu')
    state = tune_bc(data, output, **args)
    assert state['state'] == 'completed' and len(state['shortlist']) == 2
    reports = [json.loads((Path(t['directory']) / 'training_report.json').read_text())
               for t in state['trials']]
    assert all(report['test'] is None for report in reports)
    assert all(report['splits'] == reports[0]['splits'] for report in reports)
    assert len({report['seed'] for report in reports}) == 3
    assert tune_bc(data, output, resume=True, **args)['trials'] == state['trials']
    assert len(reads) == 1 and len(networks) == 3
    assert len({id(model) for model in networks}) == 3
    assert evaluate_final_test(data, output / 'policy.pt')['mse'] >= 0
    with pytest.raises(ValueError, match='configuration changed'):
        tune_bc(data, output, resume=True, **{**args, 'seed': 24})
    # Recover the narrow SQLite-committed / JSON-not-committed crash window.
    state['trials'][-1]['state'] = 'interrupted'
    atomic_json(output / 'automl_search.json', state, nonfinite="error")
    recovered = tune_bc(data, output, resume=True, **args)
    assert recovered['trials'][-1]['state'] == 'completed'
    assert len(recovered['trials'][-1]['attempts']) == 1


def test_prepared_data_derives_frames_once_and_caches_split_tensors(tmp_path):
    from autonomous.behavior_cloning.p3_train import PreparedTrainingData

    fixture_dataset(tmp_path / 'data', episodes=6)
    manifest, original = load_demonstrations(tmp_path / 'data')
    data = PreparedTrainingData(tmp_path / 'data', 9)
    tensors = data.tensors()
    first = tensors['train'][0]
    expected = [data.encoder.frame(torch.from_numpy(entry['inputs'])).numpy() for entry in original
                if entry['seed'] in data.split_report['train']['seeds']]
    np.testing.assert_array_equal(first.numpy(), np.concatenate(expected))
    assert first.shape[1] == FRAME_SIZE and data.tensors()['train'][0] is first
    assert 'test' not in tensors
    assert not data.splits['train'][0]['features'].flags.writeable
    assert not data.splits['train'][0]['inputs'].flags.writeable
    assert 'test' in data.tensors(include_test=True) and len(data._tensors) == 3
    with pytest.raises(ValueError, match='split seed'):
        train_candidate(tmp_path / 'data', tmp_path / 'invalid', split_seed=10, training_data=data)


def test_gate_failed_candidates_are_excluded_from_selection_and_can_fail_the_search(tmp_path, monkeypatch):
    """A trial whose feedback gate failed is never published, however low its validation error."""
    from autonomous.behavior_cloning import p3_automl_search as search_module
    data = tmp_path / 'data'
    fixture_dataset(data, episodes=8)
    monkeypatch.setenv('JWST_GPU_WORKERS', '1')
    original, failing = search_module.train_candidate, set()

    def train(source, folder, **kwargs):
        report = original(source, folder, **kwargs)
        if Path(folder).name in failing:
            report['feedback_sensitivity'] = {'status': 'failed', 'failures': ['velocity_x_+0.01mps force: fixture']}
            atomic_json(Path(folder) / 'training_report.json', report)
        return report
    monkeypatch.setattr(search_module, 'train_candidate', train)
    settings = dict(trials=2, epochs=1, patience=2, seed=8, shortlist=2, device='cpu',
                    space={'hidden_width': {'choices': [32, 64], 'value': 32}})
    failing.add('trial_0000_attempt_01')
    state = tune_bc(data, tmp_path / 'one_failed', **settings)
    assert [t['feedback_gate'] for t in state['trials']] == ['failed', 'not_evaluated']
    assert state['selected'] == 1 and [t['index'] for t in state['shortlist']] == [1]
    published = json.loads((tmp_path / 'one_failed/training_report.json').read_text())
    assert published['feedback_sensitivity']['status'] == 'not_evaluated'
    failing.add('trial_0001_attempt_01')
    with pytest.raises(RuntimeError, match='passed the feedback-sensitivity gate'):
        tune_bc(data, tmp_path / 'all_failed', **settings)
    assert json.loads((tmp_path / 'all_failed/automl_search.json').read_text())['state'] == 'failed'
    assert not (tmp_path / 'all_failed/policy.pt').exists()


def test_five_layer_mlp_trains_and_records_the_unevaluated_feedback_gate(tmp_path):
    """Small numerical fixtures exercise the model bounds without claiming flight quality."""
    torch.set_num_threads(2)
    fixture_dataset(tmp_path / 'data', episodes=10)
    report = train_candidate(tmp_path / 'data', tmp_path / 'model', epochs=1, patience=15, device='cpu',
                      hidden_sizes=(32,) * 5, batch_size=32,
                      learning_rate=.0003, weight_decay=.0001, evaluate_test=False)
    assert report['hidden_sizes'] == [32] * 5 and report['frame_size'] == FRAME_SIZE
    assert report['feedback_sensitivity']['status'] == 'not_evaluated'
    assert np.isfinite(report['best_validation_mse']) and report['test'] is None
    model, payload = load_checkpoint(tmp_path / 'model/policy.pt')
    assert payload['feedback_sensitivity']['status'] == 'not_evaluated'
    prediction = model(torch.zeros(1, FRAME_SIZE))
    assert prediction.shape == (1, 6) and torch.isfinite(prediction).all() and prediction.abs().max() <= 1
    assert payload['hidden_sizes'] == [32] * 5


def test_published_candidate_keeps_its_training_environment_record(tmp_path):
    """publish_candidate copies training_env.json with the model, and still works for older candidates."""
    from autonomous.behavior_cloning.p3_automl_search import publish_candidate

    source = tmp_path / "candidate"
    source.mkdir()
    for name, text in (("policy.pt", "weights"), ("training_report.json", "{}"),
                       ("bc_run_config.json", '{"controller": "bc", "checkpoint": "old"}'),
                       ("training_env.json", '{"render_condition": "not_in_loop"}')):
        (source / name).write_text(text, encoding="utf-8")
    publish_candidate(source, tmp_path / "model")
    assert json.loads((tmp_path / "model/training_env.json").read_text()) == {"render_condition": "not_in_loop"}
    assert json.loads((tmp_path / "model/bc_run_config.json").read_text())["checkpoint"] == str(
        (tmp_path / "model/policy.pt").resolve())
    (source / "training_env.json").unlink()
    publish_candidate(source, tmp_path / "older")
    assert (tmp_path / "older/policy.pt").is_file() and not (tmp_path / "older/training_env.json").exists()
