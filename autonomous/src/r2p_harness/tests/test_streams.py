"""We test the seed derivation for determinism, the modulus rule that keeps every episode seed inside the base seed range, time independence, digest sensitivity and the consumption notes against real base code and real run outputs."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from r2p_harness import base, streams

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
# O interface/dashboard/dashboard_config.py:61 / N interface/run_config.py:79: the seed range both bases declare; test_base_seed_range_matches_real_base_code reads it from the real source
BASE_SEED_MAX = 2147483647
PROJECT_SEED = 50
# v1 proof scenario (V1 plan.json, job 10451) and its pair indices 0 and 2 from the plan's Check 5
V1_SCENARIO_DIGEST = "7a2e52a274caffb2"
V1_PAIR0 = ("d8885337608b48cb", 194284856)
V1_PAIR2 = ("823cb591437f8a2d", 2507959553, 360475905)
ACCEPTANCE_PAIR_INDICES = 10000
# the plan's launch verdict L4: share 0.5063 of v1 pair indices 0 to 9999 carry a seed the base refuses
V1_REFUSED_OF_10000 = 5063
ACCEPTANCE_EPISODES = (1, 5)
# the shared conftest fixtures for the base under test (in-tree or R2P_BASE_ROOT) and the GitLab base (R2P_TEST_OLD_BASE_ROOT)
BASE_FIXTURES = ("base_root", "old_base_root")
# real attempts by name: the v1 proof on the GitLab base (job 10451) and the v1.1 probes on the in-tree base (jobs 11103 and 11109), each reached through a conftest fixture and the arm key it returns
REAL_ATTEMPT_SOURCES = {
    "v1_proof": ("v1_arm_roots", "rasterized"),
    "v11_livestream": ("probe_arm_roots", "livestream"),
    "v11_headless_cameras": ("probe_arm_roots", "headless_cameras"),
}
# the manifest key paths each seed record note names as the field its post-run check reads
NOTE_MANIFEST_PATHS = {
    "initial_conditions": ("config.seed", "arguments.flight_experiment"),
    "faults": ("arguments.abort_every", "arguments.abort_trigger_step"),
    "sensing_noise": ("mission.sensor_noise_std",),
    "policy_sampling": ("config.controller",),
}
_SKIP_PARTS = {"tests", "__pycache__"}
# the base source text that makes the reseed rule conditional: the episode loop falls back to it only without a scenario scheduler, and a scenario plan loads only for a non-empty --flight-experiment
RESEED_CONDITION = "if scenario_scheduler is not None else args.seed + episode - 1"
PLAN_GATE = 'load_experiment(args.flight_experiment) if getattr(args, "flight_experiment", "") else None'


def _modulus(episodes: int = 1) -> int:
    """We return the modulus for the base seed range and EPISODES."""
    return streams.seed_modulus(BASE_SEED_MAX, episodes)


def _raw32(project_seed: int, pid: str, stream: str) -> int:
    """We recompute the v1 32-bit value, the first 8 hex of the documented sha256, independently of streams."""
    return int(hashlib.sha256(f"{project_seed}|{pid}|{stream}".encode("utf-8")).hexdigest()[:8], 16)


def _dotted(doc: dict, dotted: str):
    """We read a dotted key path from a manifest, failing with the path and the keys found when any key is absent."""
    current = doc
    for key in dotted.split("."):
        if not isinstance(current, dict) or key not in current:
            pytest.fail(f"manifest lacks {dotted}: key {key!r} absent, detected keys {sorted(current) if isinstance(current, dict) else type(current).__name__}")
        current = current[key]
    return current


def _python_sources(root: Path):
    """We yield every Python source under ROOT outside tests and bytecode folders, in sorted order."""
    for path in sorted(root.rglob("*.py")):
        if not _SKIP_PARTS.intersection(path.relative_to(root).parts):
            yield path


def _declared_seed_ranges(base_root: Path) -> dict[str, tuple[int, int]]:
    """We parse every module-level RUN_INTEGER_RANGES of the base without importing it and return the seed bounds each declares."""
    found = {}
    for path in _python_sources(base_root / "interface"):
        text = path.read_text(encoding="utf-8")
        if "RUN_INTEGER_RANGES" not in text:
            continue
        for node in ast.parse(text, filename=path.as_posix()).body:
            if not isinstance(node, ast.Assign) or not any(isinstance(t, ast.Name) and t.id == "RUN_INTEGER_RANGES" for t in node.targets):
                continue
            for entry in node.value.elts:
                if isinstance(entry, ast.Tuple) and isinstance(entry.elts[0], ast.Constant) and entry.elts[0].value == "seed":
                    found[path.relative_to(base_root).as_posix()] = (ast.literal_eval(entry.elts[1]), ast.literal_eval(entry.elts[2]))
    return found


def test_constants_match_contract():
    # plan section 9 fixes the derivation version and the four substreams; the seed ceiling is no longer a module constant
    assert streams.DERIVATION_VERSION == "r2p-seeds-v2"
    assert streams.STREAMS == ("initial_conditions", "faults", "sensing_noise", "policy_sampling")
    assert streams.SEED_RECORD_COLUMNS == ("pair_id", "project_seed", "derivation_version", "stream", "seed", "consumed_by", "note")
    assert not hasattr(streams, "SEED_MAX")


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


def test_seed_modulus_formula():
    # the modulus is seed_max - episodes + 2; one episode under the base range gives 2**31, the 31-bit mask
    assert streams.seed_modulus(BASE_SEED_MAX, 1) == 2**31
    assert streams.seed_modulus(BASE_SEED_MAX, 5) == BASE_SEED_MAX - 3
    assert streams.seed_modulus(1, 1) == 2
    assert streams.seed_modulus(10, 10) == 2


def test_seed_modulus_refuses_degenerate_and_bad_inputs():
    # a modulus below 2 would give every pair one launcher seed; non-int, bool and negative inputs are refused
    with pytest.raises(ValueError, match="modulus detected 1, required at least 2"):
        streams.seed_modulus(0, 1)
    with pytest.raises(ValueError, match="modulus detected 1, required at least 2"):
        streams.seed_modulus(9, 10)
    with pytest.raises(ValueError, match="modulus detected -1"):
        streams.seed_modulus(1, 4)
    with pytest.raises(ValueError, match="non-negative int seed_max"):
        streams.seed_modulus(-1, 1)
    with pytest.raises(ValueError, match="non-negative int seed_max"):
        streams.seed_modulus(True, 1)
    with pytest.raises(ValueError, match="non-negative int seed_max"):
        streams.seed_modulus(float(BASE_SEED_MAX), 1)
    with pytest.raises(ValueError, match="episodes >= 1"):
        streams.seed_modulus(BASE_SEED_MAX, 0)
    with pytest.raises(ValueError, match="episodes >= 1"):
        streams.seed_modulus(BASE_SEED_MAX, True)


def test_modulus_is_exactly_the_count_of_plannable_launcher_seeds():
    # over small ranges every launcher seed below the modulus keeps its last episode at or below seed_max, and the modulus itself does not
    checked = 0
    for seed_max in range(1, 40):
        for episodes in range(1, seed_max + 1):
            modulus = streams.seed_modulus(seed_max, episodes)
            for launcher_seed in range(modulus):
                assert streams.episode_seeds(launcher_seed, episodes, seed_max)[-1] <= seed_max
                checked += 1
            with pytest.raises(ValueError, match="above seed_max"):
                streams.episode_seeds(modulus, episodes, seed_max)
    print(f"modulus tightness checked launcher seeds={checked}")


def test_v1_scenario_launcher_seeds_stay_inside_base_range():
    # plan W02 acceptance: every launcher seed of pair indices 0 to 9999 is at most seed_max - (episodes - 1), so every episode seed is plannable
    for episodes in ACCEPTANCE_EPISODES:
        modulus = _modulus(episodes)
        bound = BASE_SEED_MAX - (episodes - 1)
        launcher = [streams.substream_seeds(PROJECT_SEED, streams.pair_id(V1_SCENARIO_DIGEST, "scripted", index), modulus)["initial_conditions"] for index in range(ACCEPTANCE_PAIR_INDICES)]
        assert max(launcher) <= bound, f"episodes={episodes}: detected max launcher seed {max(launcher)}, expected at most {bound}"
        assert min(launcher) >= 0
        for seed in launcher:
            assert streams.episode_seeds(seed, episodes, BASE_SEED_MAX)[-1] <= BASE_SEED_MAX
        print(f"v1 scenario episodes={episodes} modulus={modulus} pairs={len(launcher)} max_launcher_seed={max(launcher)} bound={bound} distinct={len(set(launcher))}")


def test_v1_proof_pair_keeps_its_seed_and_formerly_refused_pair_reduces():
    # with one episode the modulus is 2**31, so a v1 seed below it keeps its value and one above loses its top bit
    modulus = _modulus(1)
    pid0 = streams.pair_id(V1_SCENARIO_DIGEST, "scripted", 0)
    pid2 = streams.pair_id(V1_SCENARIO_DIGEST, "scripted", 2)
    assert pid0 == V1_PAIR0[0] and pid2 == V1_PAIR2[0]
    assert streams.substream_seeds(PROJECT_SEED, pid0, modulus)["initial_conditions"] == V1_PAIR0[1]
    assert _raw32(PROJECT_SEED, pid2, "initial_conditions") == V1_PAIR2[1]
    assert streams.substream_seeds(PROJECT_SEED, pid2, modulus)["initial_conditions"] == V1_PAIR2[2] == V1_PAIR2[1] - 2**31
    kept = reduced = 0
    for index in range(ACCEPTANCE_PAIR_INDICES):
        pid = streams.pair_id(V1_SCENARIO_DIGEST, "scripted", index)
        raw, derived = _raw32(PROJECT_SEED, pid, "initial_conditions"), streams.substream_seeds(PROJECT_SEED, pid, modulus)["initial_conditions"]
        assert derived == (raw if raw <= BASE_SEED_MAX else raw - 2**31)
        kept, reduced = kept + (raw == derived), reduced + (raw != derived)
    print(f"v1 scenario one episode: kept={kept} reduced={reduced} of {ACCEPTANCE_PAIR_INDICES}")
    # the reduced pairs are exactly the v1 seeds the base refused, share 0.5063 of indices 0 to 9999 in the plan's launch verdict L4
    assert reduced == V1_REFUSED_OF_10000


def test_pair_id_and_seeds_identical_in_another_process():
    # a fresh interpreter with a different hash seed must derive the same identifiers and seeds for both acceptance episode counts
    digest = streams.scenario_digest(SETTINGS)
    local = {}
    for episodes in ACCEPTANCE_EPISODES:
        modulus = _modulus(episodes)
        local[str(episodes)] = {str(index): streams.substream_seeds(PROJECT_SEED, streams.pair_id(V1_SCENARIO_DIGEST, "scripted", index), modulus) for index in range(4)}
    pid = streams.pair_id(digest, "scripted", 3)
    code = (
        "import json, sys; from r2p_harness import streams; "
        "a = json.loads(sys.argv[1]); d = streams.scenario_digest(a['settings']); p = streams.pair_id(d, 'scripted', 3); "
        "out = {str(e): {str(i): streams.substream_seeds(a['project_seed'], streams.pair_id(a['v1_digest'], 'scripted', i), streams.seed_modulus(a['seed_max'], e)) for i in range(4)} for e in a['episodes']}; "
        "print(json.dumps({'digest': d, 'pair_id': p, 'seeds': out}))"
    )
    payload = json.dumps({"settings": SETTINGS, "project_seed": PROJECT_SEED, "v1_digest": V1_SCENARIO_DIGEST, "seed_max": BASE_SEED_MAX, "episodes": list(ACCEPTANCE_EPISODES)})
    env = dict(os.environ, PYTHONHASHSEED=str(int(time.time()) % 4000), PYTHONPATH=os.pathsep.join(sys.path), PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, "-B", "-c", code, payload], capture_output=True, text=True, env=env, check=True)
    remote = json.loads(out.stdout.strip().splitlines()[-1])
    assert remote["digest"] == digest
    assert remote["pair_id"] == pid
    assert remote["seeds"] == local
    print(f"cross-process derivation agrees digest={digest} pair_id={pid} episodes={list(ACCEPTANCE_EPISODES)}")


def test_substream_seeds_follow_formula_and_differ_across_streams():
    # seeds are the first 8 hex of sha256 over project_seed|pair_id|stream reduced modulo the modulus, and differ across streams
    pid = streams.pair_id(streams.scenario_digest(SETTINGS), "scripted", 0)
    modulus = _modulus(1)
    seeds = streams.substream_seeds(PROJECT_SEED, pid, modulus)
    assert tuple(seeds) == streams.STREAMS
    for stream, seed in seeds.items():
        assert seed == _raw32(PROJECT_SEED, pid, stream) % modulus
        assert isinstance(seed, int) and 0 <= seed < modulus
    assert len(set(seeds.values())) == len(streams.STREAMS)
    assert streams.substream_seeds(PROJECT_SEED, pid, modulus) == seeds
    assert streams.substream_seeds(PROJECT_SEED + 1, pid, modulus) != seeds
    print(f"substream_seeds pair_id={pid} modulus={modulus} seeds={seeds}")


def test_substream_seeds_range_over_many_pairs_and_moduli():
    # every stream's seed lies in 0..modulus - 1 for the base range, a five-episode range and tiny moduli
    digest = streams.scenario_digest(SETTINGS)
    moduli = (_modulus(1), _modulus(5), 2, 7, 1000)
    for index in range(256):
        pid = streams.pair_id(digest, "scripted", index)
        for modulus in moduli:
            for seed in streams.substream_seeds(PROJECT_SEED, pid, modulus).values():
                assert 0 <= seed < modulus


def test_substream_seeds_refuses_bad_inputs():
    # a bool project seed, a malformed pair_id or a modulus seed_modulus could not return is refused
    pid = streams.pair_id(streams.scenario_digest(SETTINGS), "scripted", 0)
    with pytest.raises(ValueError, match="int project_seed"):
        streams.substream_seeds(True, pid, _modulus())
    with pytest.raises(ValueError, match="16 hex pair_id"):
        streams.substream_seeds(PROJECT_SEED, "nothex", _modulus())
    for bad in (1, 0, -5, True, float(_modulus()), None):
        with pytest.raises(ValueError, match="modulus of at least 2"):
            streams.substream_seeds(PROJECT_SEED, pid, bad)


def test_episode_seeds_follow_base_code_rule_and_refuse_overflow():
    # with no flight experiment loaded the base code reseeds episode e with launcher_seed + e - 1; the last episode must stay at or below seed_max
    assert streams.episode_seeds(50, 1, BASE_SEED_MAX) == [50]
    assert streams.episode_seeds(50, 3, BASE_SEED_MAX) == [50, 51, 52]
    assert streams.episode_seeds(BASE_SEED_MAX - 1, 2, BASE_SEED_MAX) == [BASE_SEED_MAX - 1, BASE_SEED_MAX]
    assert streams.episode_seeds(BASE_SEED_MAX, 1, BASE_SEED_MAX) == [BASE_SEED_MAX]
    assert streams.episode_seeds(_modulus(5) - 1, 5, BASE_SEED_MAX)[-1] == BASE_SEED_MAX
    with pytest.raises(ValueError, match="above seed_max"):
        streams.episode_seeds(BASE_SEED_MAX + 1, 1, BASE_SEED_MAX)
    with pytest.raises(ValueError, match="above seed_max"):
        streams.episode_seeds(BASE_SEED_MAX, 2, BASE_SEED_MAX)
    with pytest.raises(ValueError, match="above seed_max"):
        streams.episode_seeds(_modulus(5), 5, BASE_SEED_MAX)
    with pytest.raises(ValueError, match="episodes >= 1"):
        streams.episode_seeds(50, 0, BASE_SEED_MAX)
    with pytest.raises(ValueError, match="non-negative int launcher_seed"):
        streams.episode_seeds(-1, 1, BASE_SEED_MAX)
    with pytest.raises(ValueError, match="non-negative int launcher_seed"):
        streams.episode_seeds(True, 1, BASE_SEED_MAX)
    with pytest.raises(ValueError, match="non-negative int seed_max"):
        streams.episode_seeds(50, 1, -1)
    with pytest.raises(ValueError, match="non-negative int seed_max"):
        streams.episode_seeds(50, 1, True)


def test_episode_seeds_refusal_states_the_base_rationale():
    # the refusal names the base's parser.error before Kit and the unchecked reseed, not numpy or a crash after exit 0
    with pytest.raises(ValueError) as caught:
        streams.episode_seeds(BASE_SEED_MAX, 2, BASE_SEED_MAX)
    message = str(caught.value)
    assert "parser.error before Kit starts" in message
    assert "reseeds later episodes unchecked" in message
    assert "seed_modulus(seed_max, episodes)" in message
    assert f"would reset with seed {BASE_SEED_MAX + 1}" in message
    assert "numpy" not in message and "exit 0" not in message


def test_seed_records_shape_and_consumption_labels():
    # one record per stream, launcher seed is the initial_conditions seed, the faults note carries the abort schedule digest
    pid = streams.pair_id(streams.scenario_digest(SETTINGS), "scripted", 0)
    modulus = _modulus(1)
    records = streams.seed_records(PROJECT_SEED, pid, 0, 600, modulus)
    assert [r["stream"] for r in records] == list(streams.STREAMS)
    for record in records:
        assert tuple(record) == streams.SEED_RECORD_COLUMNS
        assert record["pair_id"] == pid
        assert record["project_seed"] == PROJECT_SEED
        assert record["derivation_version"] == streams.DERIVATION_VERSION
        assert "numpy" not in record["note"]
    by_stream = {r["stream"]: r for r in records}
    seeds = streams.substream_seeds(PROJECT_SEED, pid, modulus)
    assert {stream: by_stream[stream]["seed"] for stream in streams.STREAMS} == seeds
    assert by_stream["initial_conditions"]["consumed_by"] == "launcher_seed"
    assert "launcher_seed + e - 1" in by_stream["initial_conditions"]["note"]
    assert f"modulo {modulus}" in by_stream["initial_conditions"]["note"]
    assert by_stream["faults"]["consumed_by"] == "abort_schedule"
    assert streams.abort_schedule_digest(0, 600) in by_stream["faults"]["note"]
    assert by_stream["sensing_noise"]["consumed_by"] == "unused_v1_recorded"
    assert by_stream["policy_sampling"]["consumed_by"] == "unused_v1_recorded"


def test_seed_records_notes_name_the_post_run_check():
    # each note names the check that holds its claim after the run and the manifest field that check reads
    pid = streams.pair_id(streams.scenario_digest(SETTINGS), "scripted", 0)
    notes = {r["stream"]: r["note"] for r in streams.seed_records(PROJECT_SEED, pid, 0, 600, _modulus(1))}
    checks = {"initial_conditions": "matching_start", "faults": "matching_start", "sensing_noise": "verify_arm", "policy_sampling": "matching_start"}
    assert set(notes) == set(checks) == set(NOTE_MANIFEST_PATHS)
    assert "telemetry seed column" in notes["initial_conditions"]
    for stream, note in notes.items():
        assert checks[stream] in note and "manifest.json" in note
        for path in NOTE_MANIFEST_PATHS[stream]:
            assert path in note, f"stream {stream}: note names no {path}: {note}"


def test_sensing_noise_note_states_the_condition_not_a_fact():
    # the note names where the live condition is read instead of asserting a value the harness never checks
    pid = streams.pair_id(streams.scenario_digest(SETTINGS), "scripted", 0)
    note = [r for r in streams.seed_records(PROJECT_SEED, pid, 0, 600, _modulus(1)) if r["stream"] == "sensing_noise"][0]["note"]
    assert "manifest.json" in note and "sensor_noise_std" in note
    assert "is zero" not in note


def test_seed_records_follow_the_modulus():
    # the episode count reaches the records through the modulus, and the recorded seeds are exactly substream_seeds under it
    pid = streams.pair_id(streams.scenario_digest(SETTINGS), "scripted", 0)
    for modulus in (_modulus(1), _modulus(5), 7):
        records = streams.seed_records(PROJECT_SEED, pid, 0, 600, modulus)
        assert {r["stream"]: r["seed"] for r in records} == streams.substream_seeds(PROJECT_SEED, pid, modulus)
    with pytest.raises(ValueError, match="modulus of at least 2"):
        streams.seed_records(PROJECT_SEED, pid, 0, 600, 1)


def test_seed_floor_zero_is_the_v2_derivation():
    # D-jwei-076: an unset R2P_SEED_MIN is the floor 0, under which modulus, seeds and seed records equal the derivation before the floor existed, the v1 proof seed included
    pid0 = streams.pair_id(V1_SCENARIO_DIGEST, "scripted", 0)
    for episodes in ACCEPTANCE_EPISODES:
        assert streams.seed_modulus(BASE_SEED_MAX, episodes, 0) == streams.seed_modulus(BASE_SEED_MAX, episodes) == BASE_SEED_MAX - episodes + 2
    modulus = _modulus(1)
    for index in range(ACCEPTANCE_PAIR_INDICES // 100):
        pid = streams.pair_id(V1_SCENARIO_DIGEST, "scripted", index)
        assert streams.substream_seeds(PROJECT_SEED, pid, modulus, 0) == streams.substream_seeds(PROJECT_SEED, pid, modulus)
        assert streams.seed_records(PROJECT_SEED, pid, 0, 600, modulus, 0) == streams.seed_records(PROJECT_SEED, pid, 0, 600, modulus)
    assert streams.substream_seeds(PROJECT_SEED, pid0, modulus, 0)["initial_conditions"] == V1_PAIR0[1]
    note = {r["stream"]: r["note"] for r in streams.seed_records(PROJECT_SEED, pid0, 0, 600, modulus)}["initial_conditions"]
    assert note.startswith(f"passed to the launcher as --seed after reduction modulo {modulus}; ") and "seed floor" not in note


def test_seed_floor_draws_every_seed_inside_its_range():
    # with a floor every substream seed lies in [seed_min, seed_max - episodes + 1], so every episode seed stays in [seed_min, seed_max], and both ends are reached over small ranges
    held_out_min = (BASE_SEED_MAX + 1) // 2
    for episodes in ACCEPTANCE_EPISODES:
        modulus = streams.seed_modulus(BASE_SEED_MAX, episodes, held_out_min)
        assert modulus == BASE_SEED_MAX - held_out_min - episodes + 2
        for index in range(ACCEPTANCE_PAIR_INDICES // 10):
            seeds = streams.substream_seeds(PROJECT_SEED, streams.pair_id(V1_SCENARIO_DIGEST, "scripted", index), modulus, held_out_min)
            assert all(held_out_min <= seed <= BASE_SEED_MAX - episodes + 1 for seed in seeds.values()), seeds
            assert streams.episode_seeds(seeds["initial_conditions"], episodes, BASE_SEED_MAX)[-1] <= BASE_SEED_MAX
    seed_min, seed_max, episodes = 100, 110, 3
    modulus = streams.seed_modulus(seed_max, episodes, seed_min)
    launchers = {streams.substream_seeds(PROJECT_SEED, streams.pair_id(V1_SCENARIO_DIGEST, "scripted", index), modulus, seed_min)["initial_conditions"] for index in range(200)}
    assert launchers == set(range(seed_min, seed_max - episodes + 2)), sorted(launchers)
    assert max(streams.episode_seeds(seed, episodes, seed_max)[-1] for seed in launchers) == seed_max


def test_seed_floor_offsets_the_reduction_and_names_itself_in_the_record():
    # the floor adds to the same reduction, so a floored seed minus the floor is the hash reduced under the narrower modulus, and the launcher note names the floor
    seed_min = 1 << 30
    pid = streams.pair_id(V1_SCENARIO_DIGEST, "scripted", 0)
    modulus = streams.seed_modulus(BASE_SEED_MAX, 1, seed_min)
    floored = streams.substream_seeds(PROJECT_SEED, pid, modulus, seed_min)
    assert {stream: seed - seed_min for stream, seed in floored.items()} == streams.substream_seeds(PROJECT_SEED, pid, modulus)
    records = streams.seed_records(PROJECT_SEED, pid, 0, 600, modulus, seed_min)
    assert {r["stream"]: r["seed"] for r in records} == floored
    note = {r["stream"]: r["note"] for r in records}["initial_conditions"]
    assert note.startswith(f"passed to the launcher as --seed after reduction modulo {modulus} plus the seed floor {seed_min}; ")


def test_seed_floor_refusals():
    # a floor above the ceiling, a range too narrow for the episodes, and a floor that is not a non-negative int are refused
    pid = streams.pair_id(V1_SCENARIO_DIGEST, "scripted", 0)
    with pytest.raises(ValueError, match="refuses seed_min=11 above seed_max=10"):
        streams.seed_modulus(10, 1, 11)
    with pytest.raises(ValueError, match="refuses seed_max=10 and seed_min=7 with episodes=5: modulus detected 0, required at least 2"):
        streams.seed_modulus(10, 5, 7)
    with pytest.raises(ValueError, match="refuses seed_max=10 and seed_min=10 with episodes=1: modulus detected 1"):
        streams.seed_modulus(10, 1, 10)
    assert streams.seed_modulus(10, 1, 9) == 2
    for bad in (-1, True, 1.0, "0"):
        with pytest.raises(ValueError, match="non-negative int seed_min"):
            streams.seed_modulus(BASE_SEED_MAX, 1, bad)
        with pytest.raises(ValueError, match="non-negative int seed_min"):
            streams.substream_seeds(PROJECT_SEED, pid, _modulus(1), bad)


def test_abort_schedule_digest_sensitive():
    # changing either abort setting changes the schedule digest written into the faults note
    base = streams.abort_schedule_digest(0, 600)
    assert streams.abort_schedule_digest(2, 600) != base
    assert streams.abort_schedule_digest(0, 601) != base
    assert streams.abort_schedule_digest(0, 600) == base
    pid = streams.pair_id(streams.scenario_digest(SETTINGS), "scripted", 0)
    faults_a = [r for r in streams.seed_records(PROJECT_SEED, pid, 0, 600, _modulus()) if r["stream"] == "faults"][0]
    faults_b = [r for r in streams.seed_records(PROJECT_SEED, pid, 2, 600, _modulus()) if r["stream"] == "faults"][0]
    assert faults_a["seed"] == faults_b["seed"]
    assert faults_a["note"] != faults_b["note"]


@pytest.mark.parametrize("fixture", BASE_FIXTURES)
def test_base_seed_range_matches_real_base_code(request, fixture):
    # the real base source declares the seed range we derive inside, and its episode loop reseeds with args.seed + episode - 1 in exactly one module
    base_root = request.getfixturevalue(fixture).path
    ranges = _declared_seed_ranges(base_root)
    print(f"base {base_root} declared seed ranges {ranges}")
    assert len(ranges) == 1, f"base {base_root}: detected {len(ranges)} RUN_INTEGER_RANGES seed declarations {ranges}, expected exactly 1"
    (module, (low, high)), = ranges.items()
    assert (low, high) == (0, BASE_SEED_MAX), f"base {base_root} {module}: detected seed range {(low, high)}, expected {(0, BASE_SEED_MAX)}"
    reseed = [path.relative_to(base_root).as_posix() for path in _python_sources(base_root) if "args.seed + episode - 1" in path.read_text(encoding="utf-8")]
    print(f"base {base_root} reseed rule found in {reseed}")
    assert len(reseed) == 1, f"base {base_root}: detected the reseed rule in {reseed}, expected exactly one module"
    # the rule holds only with no scenario plan loaded, which the harness guarantees by never passing --flight-experiment
    (reseed_module,) = reseed
    assert RESEED_CONDITION in (base_root / reseed_module).read_text(encoding="utf-8"), f"base {base_root} {reseed_module}: reseed rule detected without the expected scenario-scheduler condition {RESEED_CONDITION!r}"
    gates = [path.relative_to(base_root).as_posix() for path in _python_sources(base_root) if PLAN_GATE in path.read_text(encoding="utf-8")]
    print(f"base {base_root} reseed condition in {reseed_module}, flight experiment gate found in {gates}")
    assert len(gates) == 1, f"base {base_root}: detected the flight experiment gate in {gates}, expected exactly one module"


@pytest.mark.parametrize("fixture", BASE_FIXTURES)
def test_modulus_fits_every_episode_count_the_probed_base_accepts(request, fixture):
    # the base's own validator, read by the plan-time probe, bounds seeds and episodes; for every episode count it accepts, the largest derived launcher seed reaches seed_max exactly in its last episode and one more does not fit
    root = request.getfixturevalue(fixture)
    profile = base.run_probe(root, "profile")
    low, high = base.seed_range(profile)
    ranges = {row[0]: (int(row[1]), int(row[2])) for row in profile["run_config"]["RUN_INTEGER_RANGES"]}
    episodes_low, episodes_high = ranges[base.RANGE_SETTINGS["episodes"]]
    print(f"probed base {root.path} source={root.source} seed_range={[low, high]} episodes_range={[episodes_low, episodes_high]} run_config={(profile.get('modules') or {}).get('run_config')}")
    assert low <= 0, f"base {root.path}: detected seed low {low}, expected at most 0 because derived launcher seeds start at 0"
    assert high == BASE_SEED_MAX, f"base {root.path}: detected seed high {high}, expected {BASE_SEED_MAX}, the value the fixed-number tests here assume"
    for episodes in range(episodes_low, episodes_high + 1):
        modulus = streams.seed_modulus(high, episodes)
        assert streams.episode_seeds(modulus - 1, episodes, high)[-1] == high
        with pytest.raises(ValueError, match="above seed_max"):
            streams.episode_seeds(modulus, episodes, high)
    print(f"probed base {root.path} modulus checked for episodes {episodes_low} to {episodes_high}")


@pytest.mark.parametrize("source", sorted(REAL_ATTEMPT_SOURCES))
def test_real_runs_keep_their_seeds_and_record_the_noted_fields(request, source):
    # every pair the base accepted keeps its launcher seed under v2, and each arm's manifest and telemetry carry the fields the notes name with the planned values
    fixture, key = REAL_ATTEMPT_SOURCES[source]
    # an arm root is <attempt>/pairs/<pair_id>/<arm>
    attempt = request.getfixturevalue(fixture)[key].parents[2]
    plan = json.loads((attempt / "plan.json").read_text(encoding="utf-8"))
    settings = plan["settings"]
    modulus = _modulus(settings["episodes"])
    arms_checked = 0
    for pair in plan["pairs"]:
        launcher_seed = pair["launcher_seed"]
        assert streams.substream_seeds(plan["project_seed"], pair["pair_id"], modulus)["initial_conditions"] == launcher_seed, f"pair {pair['pair_id']}: v1 launcher seed {launcher_seed} changes under v2"
        expected_episode_seeds = streams.episode_seeds(launcher_seed, settings["episodes"], BASE_SEED_MAX)
        notes = {r["stream"]: r["note"] for r in streams.seed_records(plan["project_seed"], pair["pair_id"], settings["abort_every"], settings["abort_trigger_step"], modulus)}
        # the sensing_noise note describes runs with sensor noise off, and the initial_conditions note runs with no flight experiment loaded
        expected = {"config.seed": launcher_seed, "arguments.flight_experiment": "", "arguments.abort_every": settings["abort_every"], "arguments.abort_trigger_step": settings["abort_trigger_step"], "mission.sensor_noise_std": 0, "config.controller": settings["controller"]}
        assert set(expected) == {path for paths in NOTE_MANIFEST_PATHS.values() for path in paths}
        for metrics in sorted((attempt / "pairs" / pair["pair_id"]).glob("*/run/*/metrics")):
            outputs = base.output_map(metrics, require=("manifest", "telemetry"))
            manifest = json.loads(outputs["manifest"].read_text(encoding="utf-8"))
            for stream, paths in NOTE_MANIFEST_PATHS.items():
                for path in paths:
                    assert path in notes[stream]
                    detected = _dotted(manifest, path)
                    assert detected == expected[path], f"arm {metrics.parent.name}: manifest {path} detected {detected!r}, expected {expected[path]!r}"
            with open(outputs["telemetry"], encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                roles = base.resolve_roles(reader.fieldnames or [], {role: base.TELEMETRY_ROLES[role] for role in ("episode_id", "seed")})
                rows = list(reader)
            assert rows, f"empty telemetry {outputs['telemetry']}"
            for row in rows:
                episode = int(row[roles["episode_id"]])
                assert int(row[roles["seed"]]) == expected_episode_seeds[episode - 1], f"arm {metrics.parent.name} episode {episode}: telemetry seed detected {row[roles['seed']]}, expected {expected_episode_seeds[episode - 1]}"
            arms_checked += 1
            print(f"real arm {metrics.parent.name} launcher_seed={launcher_seed} telemetry_rows={len(rows)} telemetry_schema={base.manifest_field(manifest, 'telemetry_schema')} noted_fields={len(expected)}")
    assert arms_checked >= 1, f"no arm metrics directory under {attempt}/pairs"
    print(f"real attempt {source} {attempt.name} derivation={plan['derivation_version']} pairs={len(plan['pairs'])} arms_checked={arms_checked} modulus={modulus}")
