"""We test the seed derivation for determinism, 32-bit range, time independence, digest sensitivity and the per-episode reseed ceiling."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

import pytest

from r2p_harness import streams

SETTINGS = {
    "scene_source": "group1",
    "group1_scene_mode": "jwst",
    "controller": "scripted",
    "checkpoint": "",
    "episodes": 1,
    "max_steps": 2400,
    "abort_every": 0,
    "abort_trigger_step": 600,
    "display_speed": 4,
    "capture_every": 100,
    "resolution_w": 2464,
    "resolution_h": 2056,
    "pt_spp": 128,
    "save_mode": 3,
    "keep_episodes": 5,
    "device": "cuda:0",
}


def test_constants_match_contract():
    # README section 5 fixes the derivation version and the four substreams; numpy fixes the seed ceiling
    assert streams.DERIVATION_VERSION == "r2p-seeds-v1"
    assert streams.STREAMS == ("initial_conditions", "faults", "sensing_noise", "policy_sampling")
    assert streams.SEED_MAX == 2**32 - 1


def test_canonical_json_sorted_and_compact():
    # key order and whitespace must not influence the digest input
    text = streams.canonical_json({"b": [1, 2], "a": {"z": True, "y": None}})
    assert text == '{"a":{"y":null,"z":true},"b":[1,2]}'
    assert streams.canonical_json({"a": 1, "b": 2}) == streams.canonical_json({"b": 2, "a": 1})
    assert json.loads(text) == {"b": [1, 2], "a": {"z": True, "y": None}}


def test_canonical_json_refuses_unserializable():
    # a Path or NaN must fail loudly rather than silently stringify
    with pytest.raises(ValueError):
        streams.canonical_json({"p": object()})
    with pytest.raises(ValueError):
        streams.canonical_json({"x": float("nan")})


def test_digest16_matches_sha256_prefix():
    # digest16 is the first 16 hex of sha256 over utf-8 bytes
    text = "r2p|probe"
    assert streams.digest16(text) == hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    assert len(streams.digest16("")) == 16


def test_scenario_digest_sensitive_to_every_setting():
    # every single setting change must change the digest, and no change must not
    base = streams.scenario_digest(SETTINGS)
    assert base == streams.scenario_digest(dict(reversed(list(SETTINGS.items()))))
    changed = []
    for key, value in SETTINGS.items():
        perturbed = dict(SETTINGS)
        if isinstance(value, bool):
            perturbed[key] = not value
        elif isinstance(value, int):
            perturbed[key] = value + 1
        else:
            perturbed[key] = f"{value}_x"
        digest = streams.scenario_digest(perturbed)
        assert digest != base, f"setting {key} did not change the scenario digest"
        changed.append(digest)
    assert len(set(changed)) == len(SETTINGS)
    print(f"scenario_digest base={base} perturbations={len(changed)} all distinct")


def test_scenario_digest_refuses_empty():
    # an empty or non-dict settings object is a defect, never a valid digest
    with pytest.raises(ValueError):
        streams.scenario_digest({})
    with pytest.raises(ValueError):
        streams.scenario_digest(["a"])


def test_pair_id_formula_and_independence_from_time(monkeypatch):
    # pair_id depends on digest, policy and index only; repeated calls across time and env changes agree
    digest = streams.scenario_digest(SETTINGS)
    expected = hashlib.sha256(f"{digest}|scripted|0".encode("utf-8")).hexdigest()[:16]
    first = streams.pair_id(digest, "scripted", 0)
    assert first == expected
    time.sleep(0.01)
    monkeypatch.setenv("R2P_TEST_NOISE", str(time.time_ns()))
    second = streams.pair_id(digest, "scripted", 0)
    assert first == second
    assert streams.pair_id(digest, "scripted", 1) != first
    assert streams.pair_id(digest, "ppo", 0) != first
    assert streams.pair_id(streams.scenario_digest({**SETTINGS, "pt_spp": 64}), "scripted", 0) != first


def test_pair_id_and_seeds_identical_in_another_process():
    # a fresh interpreter with a different hash seed must derive the same identifiers and seeds
    digest = streams.scenario_digest(SETTINGS)
    pid = streams.pair_id(digest, "scripted", 3)
    seeds = streams.substream_seeds(50, pid)
    code = (
        "import json, sys; from r2p_harness import streams; "
        f"d = streams.scenario_digest(json.loads(sys.argv[1])); p = streams.pair_id(d, 'scripted', 3); "
        "print(json.dumps({'digest': d, 'pair_id': p, 'seeds': streams.substream_seeds(50, p)}))"
    )
    env = dict(os.environ, PYTHONHASHSEED=str(int(time.time()) % 4000), PYTHONPATH=os.pathsep.join(sys.path))
    out = subprocess.run([sys.executable, "-c", code, json.dumps(SETTINGS)], capture_output=True, text=True, env=env, check=True)
    remote = json.loads(out.stdout.strip().splitlines()[-1])
    assert remote["digest"] == digest
    assert remote["pair_id"] == pid
    assert remote["seeds"] == seeds


def test_pair_id_refuses_bad_inputs():
    # malformed digest, empty policy and non-int index are refused
    digest = streams.scenario_digest(SETTINGS)
    with pytest.raises(ValueError):
        streams.pair_id("abc", "scripted", 0)
    with pytest.raises(ValueError):
        streams.pair_id(digest, "", 0)
    with pytest.raises(ValueError):
        streams.pair_id(digest, "scripted", -1)
    with pytest.raises(ValueError):
        streams.pair_id(digest, "scripted", True)


def test_substream_seeds_deterministic_32bit_and_distinct():
    # seeds follow the documented sha256 formula, fit 32 bits and differ across streams
    pid = streams.pair_id(streams.scenario_digest(SETTINGS), "scripted", 0)
    seeds = streams.substream_seeds(50, pid)
    assert tuple(seeds) == streams.STREAMS
    for stream, seed in seeds.items():
        expected = int(hashlib.sha256(f"50|{pid}|{stream}".encode("utf-8")).hexdigest()[:8], 16)
        assert seed == expected
        assert isinstance(seed, int) and 0 <= seed <= streams.SEED_MAX
    assert len(set(seeds.values())) == len(streams.STREAMS)
    assert streams.substream_seeds(50, pid) == seeds
    assert streams.substream_seeds(51, pid) != seeds
    print(f"substream_seeds pair_id={pid} seeds={seeds}")


def test_substream_seeds_range_over_many_pairs():
    # the 8 hex prefix keeps every seed inside 32 bits across a spread of pairs
    digest = streams.scenario_digest(SETTINGS)
    for index in range(256):
        for seed in streams.substream_seeds(50, streams.pair_id(digest, "scripted", index)).values():
            assert 0 <= seed <= streams.SEED_MAX


def test_substream_seeds_refuses_bad_inputs():
    # a bool project seed or a malformed pair_id is refused
    with pytest.raises(ValueError):
        streams.substream_seeds(True, "0" * 16)
    with pytest.raises(ValueError):
        streams.substream_seeds(50, "nothex")


def test_episode_seeds_follow_base_code_rule_and_refuse_overflow():
    # the base code reseeds episode e with launcher_seed + e - 1; the last episode must stay at or below numpy's ceiling
    assert streams.episode_seeds(50, 1) == [50]
    assert streams.episode_seeds(50, 3) == [50, 51, 52]
    assert streams.episode_seeds(streams.SEED_MAX - 1, 2) == [streams.SEED_MAX - 1, streams.SEED_MAX]
    assert streams.episode_seeds(streams.SEED_MAX, 1) == [streams.SEED_MAX]
    with pytest.raises(ValueError, match="above numpy's ceiling"):
        streams.episode_seeds(streams.SEED_MAX, 2)
    with pytest.raises(ValueError, match="above numpy's ceiling"):
        streams.episode_seeds(streams.SEED_MAX - 3, 5)
    with pytest.raises(ValueError, match="episodes >= 1"):
        streams.episode_seeds(50, 0)
    with pytest.raises(ValueError, match="non-negative int launcher_seed"):
        streams.episode_seeds(-1, 1)
    with pytest.raises(ValueError, match="non-negative int launcher_seed"):
        streams.episode_seeds(True, 1)


def test_episode_seeds_overflow_matches_numpy_refusal():
    # the ceiling we enforce is exactly the one np.random.seed enforces in the Isaac Lab interpreter
    np = pytest.importorskip("numpy")
    np.random.seed(streams.SEED_MAX)
    with pytest.raises(ValueError):
        np.random.seed(streams.SEED_MAX + 1)


def test_seed_records_shape_and_consumption_labels():
    # one record per stream, launcher seed is the initial_conditions seed, the faults note carries the abort schedule digest
    pid = streams.pair_id(streams.scenario_digest(SETTINGS), "scripted", 0)
    records = streams.seed_records(50, pid, 0, 600)
    assert [r["stream"] for r in records] == list(streams.STREAMS)
    for record in records:
        assert tuple(record) == streams.SEED_RECORD_COLUMNS
        assert record["pair_id"] == pid
        assert record["project_seed"] == 50
        assert record["derivation_version"] == streams.DERIVATION_VERSION
    by_stream = {r["stream"]: r for r in records}
    assert by_stream["initial_conditions"]["consumed_by"] == "launcher_seed"
    assert by_stream["initial_conditions"]["seed"] == streams.substream_seeds(50, pid)["initial_conditions"]
    assert "launcher_seed + e - 1" in by_stream["initial_conditions"]["note"]
    assert by_stream["faults"]["consumed_by"] == "abort_schedule"
    assert streams.abort_schedule_digest(0, 600) in by_stream["faults"]["note"]
    assert by_stream["sensing_noise"]["consumed_by"] == "unused_v1_recorded"
    assert by_stream["policy_sampling"]["consumed_by"] == "unused_v1_recorded"


def test_sensing_noise_note_states_the_condition_not_a_fact():
    # the note names where the live condition is read instead of asserting a value the harness never checks
    pid = streams.pair_id(streams.scenario_digest(SETTINGS), "scripted", 0)
    note = [r for r in streams.seed_records(50, pid, 0, 600) if r["stream"] == "sensing_noise"][0]["note"]
    assert "manifest.json" in note and "sensor_noise_std" in note
    assert "is zero" not in note


def test_abort_schedule_digest_sensitive():
    # changing either abort setting changes the schedule digest written into the faults note
    base = streams.abort_schedule_digest(0, 600)
    assert streams.abort_schedule_digest(2, 600) != base
    assert streams.abort_schedule_digest(0, 601) != base
    assert streams.abort_schedule_digest(0, 600) == base
    pid = streams.pair_id(streams.scenario_digest(SETTINGS), "scripted", 0)
    faults_a = [r for r in streams.seed_records(50, pid, 0, 600) if r["stream"] == "faults"][0]
    faults_b = [r for r in streams.seed_records(50, pid, 2, 600) if r["stream"] == "faults"][0]
    assert faults_a["seed"] == faults_b["seed"]
    assert faults_a["note"] != faults_b["note"]
