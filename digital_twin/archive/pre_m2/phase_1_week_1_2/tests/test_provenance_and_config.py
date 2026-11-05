"""Hashing, configuration, and the checkpoint contract, exercised on the notebook's own helpers.

These are the parts of the notebook nothing else can check. A wrong digest still looks like a digest, a knob
that silently ignores its environment override still prints a value, and a checkpoint that accepts a stale
pickle produces a run that reads as complete while carrying numbers from a different configuration. Each
function below is the notebook's, compiled into a namespace this file controls.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import pickle
import re
import time
from pathlib import Path

import pytest

import nbsource


@pytest.fixture
def hashing():
    """The notebook's hashing helpers over a fresh cache."""
    cache = {}
    env = {"hashlib": hashlib, "json": json, "Path": Path, "_SHA_CACHE": cache}
    fns = nbsource.load_functions(["sha256_file", "sha256_cached", "stable_sha256"], env)
    return fns, cache


def test_chunked_hashing_matches_the_one_shot_digest(hashing, tmp_path):
    """The chunk loop exists for multi-gigabyte sources, so it has to agree with the obvious implementation."""
    fns, _ = hashing
    payload = os.urandom(3 * 1024 * 1024 + 7)
    path = tmp_path / "blob.bin"
    path.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert fns["sha256_file"](path) == expected
    for chunk in (1, 17, 4096, 1 << 20, len(payload) * 2):
        assert fns["sha256_file"](path, chunk_bytes=chunk) == expected, f"chunk size {chunk} changed the digest"


def test_an_empty_file_hashes_to_the_empty_digest(hashing, tmp_path):
    """A zero-byte artifact is a real outcome, and it must hash rather than raise."""
    fns, _ = hashing
    path = tmp_path / "empty.bin"
    path.write_bytes(b"")
    assert fns["sha256_file"](path) == hashlib.sha256(b"").hexdigest()


def test_the_cache_returns_a_new_digest_when_the_file_changes(hashing, tmp_path):
    """The cache key is path, size and mtime, so an edit must miss it.

    The registry hashes the same source files repeatedly, and caching that is the difference between a fast
    run and one that re-reads a gigabyte of textures per artifact. It is also the classic place to introduce a
    stale-provenance bug: a rewritten file whose digest is served from memory is recorded under its old hash.
    """
    fns, cache = hashing
    path = tmp_path / "source.txt"
    path.write_text("first")
    first = fns["sha256_cached"](path)
    assert first == hashlib.sha256(b"first").hexdigest()
    assert len(cache) == 1
    assert fns["sha256_cached"](path) == first and len(cache) == 1, "a second read of an unchanged file must be served from the cache"

    time.sleep(0.01)
    path.write_text("second content, a different length")
    second = fns["sha256_cached"](path)
    assert second == hashlib.sha256(b"second content, a different length").hexdigest()
    assert second != first and len(cache) == 2

    # Same length as the previous content, so only the modification time distinguishes them.
    time.sleep(0.01)
    path.write_text("SECOND content, a different length")
    third = fns["sha256_cached"](path)
    assert third == hashlib.sha256(b"SECOND content, a different length").hexdigest()
    assert third != second, "a same-size rewrite must still miss the cache, or provenance can serve a stale digest"


def test_the_stable_hash_ignores_only_the_volatile_provenance_keys(hashing):
    """Reviewed content must stay hash-comparable across runs while any change to it moves the hash."""
    fns, _ = hashing
    base = {"rule": "no_unresolved_assets", "severity": "error", "generated_utc": "2026-08-01T00:00:00Z", "generator": "run A"}
    later = {"rule": "no_unresolved_assets", "severity": "error", "generated_utc": "2026-08-08T12:00:00Z", "generator": "run B"}
    assert fns["stable_sha256"](base) == fns["stable_sha256"](later), "a rerun that changes nothing but its timestamp must not reopen a review"
    assert fns["stable_sha256"](base) != fns["stable_sha256"]({**base, "severity": "warning"}), "a severity change must move the hash"
    reordered = {"severity": "error", "generated_utc": "x", "rule": "no_unresolved_assets", "generator": "y"}
    assert fns["stable_sha256"](reordered) == fns["stable_sha256"](base), "key insertion order is not content"


def test_a_knob_reads_its_environment_override_through_its_cast(monkeypatch):
    """Every parameter in the run is a knob, so the override path is the run's whole configuration surface."""
    rows = []
    env = {"os": os, "_KNOBS_FROZEN": False, "_CONFIG_ROWS": rows}
    fns = nbsource.load_functions(["knob", "as_bool"], env)
    knob, as_bool = fns["knob"], fns["as_bool"]

    assert knob("RENDER_W", 1280, int) == 1280
    assert rows[-1]["source"] == "default"
    monkeypatch.setenv("DT_P1_RENDER_W", "960")
    assert knob("RENDER_W", 1280, int) == 960, "an env override must be read and cast, not returned as a string"
    assert rows[-1] == {"knob": "RENDER_W", "value": "960", "source": "env", "units": "", "valid": "", "note": ""}

    monkeypatch.setenv("DT_P1_FLAG", "  YES ")
    assert knob("FLAG", False, as_bool) is True
    for truthy in ("1", "true", "TRUE", "yes", "on"):
        assert as_bool(truthy) is True, truthy
    for falsy in ("0", "false", "no", "off", "", "maybe"):
        assert as_bool(falsy) is False, falsy


def test_no_knob_may_be_registered_after_the_freeze():
    """The config table is the provenance of every number in the reports, so late registration is a failure."""
    env = {"os": os, "_KNOBS_FROZEN": True, "_CONFIG_ROWS": []}
    knob = nbsource.load_function("knob", env)
    with pytest.raises(AssertionError, match="after the configuration freeze"):
        knob("LATE", 1, int)


def test_a_render_container_gets_its_cache_and_its_denoiser_weights_from_one_builder(tmp_path):
    """The three mounts a contained render always needs, decided once instead of once per launch site.

    A missing cache mount is invisible: the container starts, compiles every shader and pipeline from nothing,
    renders correctly, and throws the result away, so it reads as a slow renderer rather than as a mount that was
    never written. The builder also creates the directory, because a bind of a path that does not exist is bound
    as an empty one and pays that cost on every launch forever.

    A mount that is present and holds someone else's conversions is worse than a missing one, because it is
    fast and wrong, so the builder also marks what it binds with the key of the inputs that derived it.
    """
    weights = tmp_path / "nvoptix.bin"
    weights.write_bytes(b"\0")
    cache = tmp_path / "cache" / "brdf_calibration__abc123"
    render_mounts = nbsource.load_function("render_mounts", {
        "Path": Path, "OPTIX_CACHE_BIN": weights, "json": json, "KIT_CACHE_MOUNT": "/isaac-sim/kit/cache",
        "CACHE_KEY": "abc123", "RUN_ID": "MINE", "CACHE_KEY_SOURCES": {"stable_config_hash": "s"}})

    mounts = render_mounts(cache)
    assert cache.is_dir(), "the builder creates the cache directory, since an absent one is bound empty and stays cold"
    assert mounts.split(",") == ["/data:/data", f"{cache}:/isaac-sim/kit/cache", f"{weights}:{weights}"]
    assert render_mounts(cache, extra="/opt/x:/opt/x").endswith(",/opt/x:/opt/x"), \
        "a step with one more mount to make must not have to rebuild the other three"

    mark = json.loads((cache / "dt_p1_cache.json").read_text())
    assert mark["cache_key"] == "abc123" and mark["run_id"] == "MINE", (
        "the process that reads this cache has no other way to say which one it read; the deployment path spent a "
        "day looking like a calibration difference for want of this line")


def test_the_cold_cache_reclaim_takes_only_what_no_run_can_still_be_using(tmp_path):
    """A cold-launch measurement needs an empty cache per run, which makes its directory garbage the moment it ends.

    Fourteen of them, 240 MB each, had accumulated in the shared per-user root. The reclaim is bounded by two rules
    rather than by a name pattern alone: this run's own directories are never candidates, and neither is anything
    young enough that a concurrently executing run could still be launching into it.

    Naming every other cache after the inputs that derived it made a second kind of garbage, one directory per
    purpose per configuration that has ever run here, so the same pass collects the keys nothing answers to and
    leaves this run's key alone.
    """
    root = tmp_path / "ov-cache"
    ages = {"latency_OLDRUN_scene": 72.0, "latency_MINE_scene": 72.0, "latency_OTHER_scene": 0.5,
            "asset_validator__stale1": 72.0, "capture_lane0__stale1": 72.0,
            "asset_validator__mykey": 72.0, "brdf_calibration__stale2": 0.5}
    for name, age_h in ages.items():
        directory = root / name
        directory.mkdir(parents=True)
        (directory / "shader.bin").write_bytes(b"x" * 1024)
        stamp = time.time() - age_h * 3600.0
        os.utime(directory, (stamp, stamp))

    reclaim = nbsource.load_function("reclaim_cold_caches", {
        "Path": Path, "time": time, "shutil": __import__("shutil"),
        "OV_CACHE_ROOT": root, "OV_CACHE_RETIRE_AFTER_H": 24.0, "RUN_ID": "MINE", "CACHE_KEY": "mykey"})
    reclaimed, freed = reclaim()

    assert reclaimed == ["asset_validator__stale1", "capture_lane0__stale1", "latency_OLDRUN_scene"], (
        "a finished run's cold cache and the keys no configuration here answers to are the candidates, and nothing else")
    assert freed == 3072, "the reclaim reports the bytes it returned, since that is the reason it exists"
    assert (root / "latency_MINE_scene").is_dir(), "this run is still launching into its own cache"
    assert (root / "latency_OTHER_scene").is_dir(), "a cache this young may belong to a run executing right now"
    assert (root / "asset_validator__mykey").is_dir(), (
        "this run's own key is the one being filled; collecting it would make every step cold for no reason")
    assert (root / "brdf_calibration__stale2").is_dir(), (
        "a superseded key this young may still belong to a run that is executing right now")


def test_every_contained_render_takes_its_mounts_from_the_builder():
    """Eight steps launch a Kit container, and each hand-written mount string is a chance to omit one.

    Two of them did omit the shader cache and five hard-coded the weights path around the knob that exists for
    it, so the knob was honoured by three call sites out of eight. Spelling the mounts out anywhere else is the
    defect, and it is only visible as one when read against all eight at once.
    """
    builder, offenders = _builder_cell(), []
    for index, _kind, source in nbsource.cells():
        if index == builder:
            continue
        for number, line in enumerate(source.splitlines(), start=1):
            if re.search(r"isaac-sim/kit/cache|nvoptix\.bin", line):
                offenders.append(f"cell {index} line {number}: {line.strip()[:120]}")
    assert not offenders, ("a render container's mounts are built by render_mounts(cache); these spell them out "
                           "instead:\n  " + "\n  ".join(offenders))


def _builder_cell():
    """The one cell allowed to name the cache mount point and the weights: the one defining the builder."""
    for index, _kind, source in nbsource.cells():
        if "def render_mounts(" in source:
            return index
    raise AssertionError("no cell defines render_mounts(), so no cell owns what a render container mounts")


@pytest.mark.parametrize("mode,expected", [("test", 4), ("member_reproducible", 64), ("full_scientific", 64)])
def test_the_mode_default_reduces_only_in_test_mode(mode, expected):
    """Two modes share the full value; only test mode gets the reduced one."""
    moded = nbsource.load_function("moded", {"RUN_MODE": mode})
    assert moded(64, 4) == expected


def test_no_submission_path_holds_a_gpu_card_whole():
    """Every path that asks the scheduler for a GPU asks for slices of the team card.

    A whole card is a claim on 95 GiB for the length of the run; the run's measured peak is 27.1 GiB. Holding
    one also puts this work in front of whoever the card belongs to, which is how a day of iteration ended up
    scheduled around the owner's own training job. The dual profile is the one documented exception and takes
    its whole card by an explicit resubmission, not from a script in this folder.
    """
    root = Path(nbsource.NB_PATH).parent
    scripts = sorted(root.glob("*.sbatch")) + sorted((root / "assets").glob("*.sh"))
    assert scripts, "no submission script found, so this bar is checking nothing"
    requests, offenders = [], []
    for script in scripts:
        for number, line in enumerate(script.read_text().splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") and not stripped.startswith("#SBATCH"):
                continue
            for value in re.findall(r"--gres[= ]\"?([^\s\"]+)", stripped):
                if "$" in value:  # a shell variable; its default is the literal checked on its own line
                    continue
                # A request is types and counts separated by commas. Anything else on a --gres= line is a
                # script reading its own directive back, which run_full.sbatch does to check the count it
                # states against what the site currently says a slice is worth.
                if not all(re.fullmatch(r"[a-z]+(:[a-z]+)?:\d+", part) for part in value.split(",")):
                    continue
                requests.append((script.name, number, value))
                if "gpu:" in value:
                    offenders.append(f"{script.name}:{number} requests {value}")
    assert requests, "no --gres request found in any submission script, so this bar is checking nothing"
    assert not offenders, ("these submission paths take a GPU whole instead of slices of the team card:\n  "
                           + "\n  ".join(offenders))

    site = Path("/etc/jwst/gpu-shard.env")
    if site.exists():
        numbers = dict(l.split("=", 1) for l in site.read_text().splitlines() if "=" in l and not l.startswith("#"))
        ceiling = int(numbers["GPU_SHARD_MAX_PER_JOB"])
        # Above the ceiling the scheduler has two answers and neither is loud: it clamps an ordinary member's
        # request down to the ceiling at submit, and the ordinary qos denies it outright. Either way the run
        # does not hold what it was sized for. A script may still ask for more, but only against a recorded
        # grant and a qos that permits it, because an allocation nobody has to justify is how eight slices went
        # four months without anyone noticing they were sized from a device reading.
        ungranted = []
        for name, number, value in requests:
            slices = max((int(part.rsplit(":", 1)[-1]) for part in value.split(",") if part.startswith("shard:")),
                         default=0)
            if slices <= ceiling:
                continue
            text = next(s.read_text() for s in scripts if s.name == name)
            if "DT_P1_SHARD_CEILING_GRANT" in text and re.search(r"--qos[= ]\"?(admin|bigslice|wholegpu)", text):
                continue
            ungranted.append(f"{name}:{number} asks for {value}, above the site ceiling of {ceiling} slice(s) "
                             f"per job, with no recorded grant and no qos that permits it")
        assert not ungranted, (
            "these submission paths ask for more of the shared card than the site publishes to a member, and "
            "nothing in them says who allowed it:\n  " + "\n  ".join(ungranted))


def test_no_submission_path_states_an_allocation_the_site_can_revalue():
    """A slice count is a fraction of a card, and what the fraction is worth is a site knob that has moved.

    On 2026-08-10T18:50Z the shared card was republished from 16 slices to 32. Every `shard:user:8` in this
    folder went from meaning 45.8 GiB to meaning 22.9 GiB, and from sitting at the per-job ceiling to sitting
    at twice it, without a line of this repository changing. So a script that names slices must also name the
    memory it believes it is getting, and derive one from the other against the site file at run time.
    """
    root = Path(nbsource.NB_PATH).parent
    scripts = [s for s in sorted(root.glob("*.sbatch")) + sorted((root / "assets").glob("*.sh"))
               if re.search(r"--gres[= ]\"?[^\s\"]*shard:", s.read_text())]
    assert scripts, "no script requests shards, so this bar is checking nothing"
    silent = [s.name for s in scripts
              if "GPU_SHARD_BUDGET_MIB" not in s.read_text() and "GPU_MEM_MIB" not in s.read_text()]
    assert not silent, (
        "these scripts state a slice count and never say what they expect it to be worth, so the next "
        "re-slicing changes what they hold and nothing notices:\n  " + "\n  ".join(silent))


def test_the_default_configuration_asks_for_typed_team_slices():
    """The notebook's own default, for a run outside any allocation, must land where the scripts land.

    Typed, because gres.conf types the shards precisely so an untyped request cannot reach the administrative
    card; the submit plugin adds the type only for members.
    """
    source = "\n".join(source for _index, _kind, source in nbsource.cells() if "STANDALONE_GRES = knob(" in source)
    assert source, "no cell defines STANDALONE_GRES"
    single = re.search(r'else f?"([^"]*shard[^"]*)"', source)
    assert single, f"the single-profile default is not a shard request: {source.strip()[:200]}"
    assert "shard:user:" in single.group(1), (
        f"the single-profile default requests {single.group(1)!r}; an untyped shard request can land on the "
        "administrative card, which is exactly what the typing in gres.conf exists to prevent")
    assert "gpu:" not in single.group(1), f"the single profile takes a card whole: {single.group(1)!r}"


def test_every_guarded_step_is_a_registered_pipeline_step():
    """`step_done` refuses a step that is not on the bar, and it refuses it after the step has already run.

    `collider_lods` was guarded, checkpointed and doing real work while absent from `PIPELINE_STEPS`, so it
    failed on its closing line every time it executed. Two lists have to agree and nothing was comparing them.
    """
    raw = json.loads(nbsource.NB_PATH.read_text())["cells"]
    guarded = []
    for cell in raw:
        if cell["cell_type"] != "code":
            continue
        match = re.match(r"%%step_checkpoint +(\w+)", "".join(cell["source"]))
        if match:
            guarded.append(match.group(1))
    registered = []
    for _index, _kind, source in nbsource.cells():
        if "PIPELINE_STEPS = [" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "PIPELINE_STEPS":
                registered = ast.literal_eval(node.value)

    assert guarded and registered, "no guarded steps or no pipeline steps found, so this bar is checking nothing"
    missing = sorted(set(guarded) - set(registered))
    assert not missing, (f"these steps are guarded by the checkpoint magic but are not registered in "
                         f"PIPELINE_STEPS, so step_done() raises after their work is finished: {missing}")


def test_every_checkpointed_step_has_a_fragment_that_commits_it():
    """A region that never reaches a committing fragment is a step that can never be resumed.

    `first` opens a region and only `last` (or a lone `only`) calls `step_ckpt_commit`. Three steps had opened
    with `first` and no cell carried the `last`: the two calibration probes and the factorial lane, which are
    among the most expensive steps in the run. They wrote no checkpoint, so every re-entry relaunched their
    containers from nothing, and the resume machinery looked healthy the whole time because the steps that did
    commit committed correctly. Nothing was reading the roles as a sequence, which is the only way to see it.
    """
    raw = json.loads(nbsource.NB_PATH.read_text())["cells"]
    regions = {}
    for index, cell in enumerate(raw):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        match = re.match(r"%%step_checkpoint +(\w+) *(\w*)", source)
        if match:
            regions.setdefault(match.group(1), []).append((index, match.group(2) or "only"))

    assert regions, "no cell carries the step-checkpoint magic, so nothing in the run is resumable"
    known = {"only", "first", "middle", "last"}
    offenders = []
    for step, fragments in regions.items():
        roles = [role for _, role in fragments]
        unknown = sorted(set(roles) - known)
        terminated = roles == ["only"] or (
            len(roles) >= 2 and roles[0] == "first" and roles[-1] == "last"
            and all(role == "middle" for role in roles[1:-1]))
        if unknown or not terminated:
            cells = ", ".join(str(index) for index, _ in fragments)
            offenders.append(f"{step}: roles {roles} across cell(s) {cells}")
    assert not offenders, ("a step's fragments must read `only`, or `first` then any number of `middle` then "
                           "`last`; these never reach a fragment that commits, so the step re-runs on every "
                           "attempt:\n  " + "\n  ".join(offenders))


@pytest.fixture
def checkpoint(tmp_path):
    """The step-checkpoint helpers over a temporary checkpoint directory and a fake kernel namespace."""
    user_ns = {}
    calls = {"step_done": [], "logged": []}

    class _Shell:
        user_ns = None

    shell = _Shell()
    shell.user_ns = user_ns

    class _Logger:
        @staticmethod
        def info(message):
            calls["logged"].append(message)

    def step_done(name, **fields):
        calls["step_done"].append((name, fields))

    def atomic_write_text(path, text, register=True, **_):
        Path(path).write_text(text)

    env = {
        "json": json, "pickle": pickle, "os": os, "time": time, "Path": Path,
        "DIR_CKPT": tmp_path, "STEP_CKPT_HASH": "hash_A", "RUN_ID": "TESTRUN",
        "STEP_CKPT_PROVIDES": {"render": ["frames", "wall_s"]}, "STEP_CKPT_TASK_ENDS": {},
        # A checkpoint answers to the code that produced it as well as to the frozen configuration: a defect fixed
        # in a container script moves no knob, so the configuration hash cannot see it.
        "STEP_CODE_KEYS": {"render": "code_A"}, "STEP_CODE_DETAIL": {"render": {"depends_on_names": [], "depends_on_steps": []}},
        "_STEP_CKPT_ACTIVE": {}, "_STEP_CKPT_T0": {}, "MLFLOW_ON": False,
        "get_ipython": lambda: shell, "logger": _Logger(), "step_done": step_done,
        "atomic_write_text": atomic_write_text, "utc_now": lambda: "2026-08-08T00:00:00+00:00",
        "hashlib": hashlib,
    }
    fns = nbsource.load_functions(["sha256_file", "step_ckpt_path", "step_ckpt_valid", "step_ckpt_begin", "step_ckpt_commit"], env)
    return fns, env, user_ns, calls


def test_a_committed_step_resumes_with_exactly_the_variables_it_promised(checkpoint):
    """The round trip: commit under one configuration, then resume into a fresh namespace."""
    fns, env, user_ns, calls = checkpoint
    user_ns.update({"frames": [1, 2, 3], "wall_s": 12.5, "scratch": "not in the contract"})
    assert fns["step_ckpt_begin"]("render") is False, "an absent checkpoint must execute"
    fns["step_ckpt_commit"]("render")

    user_ns.clear()
    assert fns["step_ckpt_begin"]("render") is True, "a valid checkpoint must skip the work"
    assert user_ns == {"frames": [1, 2, 3], "wall_s": 12.5}, "resume must restore the contract and nothing else"
    assert calls["step_done"][-1][0] == "render"
    assert "resumed_from_checkpoint" in calls["step_done"][-1][1]


def test_a_checkpoint_from_another_configuration_is_not_reused(checkpoint):
    """The parameter hash is what makes a resumed run comparable to a fresh one."""
    fns, env, user_ns, _ = checkpoint
    user_ns.update({"frames": [1], "wall_s": 1.0})
    fns["step_ckpt_begin"]("render")
    fns["step_ckpt_commit"]("render")

    state = json.loads((env["DIR_CKPT"] / "step_render.json").read_text())
    state["param_hash"] = "hash_B"
    (env["DIR_CKPT"] / "step_render.json").write_text(json.dumps(state))
    assert fns["step_ckpt_valid"]("render") is None, "a checkpoint written under a different parameter hash must be ignored"


def test_a_checkpoint_from_before_a_fix_is_not_reused(checkpoint):
    """A defect fixed in a step's code moves no knob, so the parameter hash cannot see it.

    This is the failure mode the sample-count ladder came within one assertion of: had the 256-sample rung
    committed a wrong number instead of raising, the fix would have left that number in the run's evidence.
    """
    fns, env, user_ns, _ = checkpoint
    user_ns.update({"frames": [1], "wall_s": 1.0})
    fns["step_ckpt_begin"]("render")
    fns["step_ckpt_commit"]("render")
    assert fns["step_ckpt_valid"]("render") is not None, "the checkpoint has to validate before the fix, or this proves nothing"

    env["STEP_CODE_KEYS"]["render"] = "code_B"
    assert fns["step_ckpt_valid"]("render") is None, \
        "a step whose code changed since it committed holds a result this notebook would no longer produce"


def test_a_checkpoint_predating_the_code_key_says_so(checkpoint):
    """An older layer wrote no key, which is a different thing from a key that disagrees."""
    fns, env, user_ns, calls = checkpoint
    user_ns.update({"frames": [1], "wall_s": 1.0})
    fns["step_ckpt_begin"]("render")
    fns["step_ckpt_commit"]("render")
    state = json.loads((env["DIR_CKPT"] / "step_render.json").read_text())
    del state["code_hash"]
    (env["DIR_CKPT"] / "step_render.json").write_text(json.dumps(state))
    assert fns["step_ckpt_valid"]("render") is None
    assert any("predates this check" in message for message in calls["logged"]), \
        f"the reason has to distinguish an old checkpoint from a changed one, got {calls['logged']}"


@pytest.mark.parametrize("damage", ["truncate", "rewrite", "delete"])
def test_a_damaged_pickle_invalidates_the_checkpoint(checkpoint, damage):
    """The state file records the pickle's digest, so a resumed run cannot read a half-written one."""
    fns, env, user_ns, _ = checkpoint
    user_ns.update({"frames": list(range(50)), "wall_s": 3.0})
    fns["step_ckpt_begin"]("render")
    fns["step_ckpt_commit"]("render")
    pkl = env["DIR_CKPT"] / "step_render.pkl"
    if damage == "truncate":
        pkl.write_bytes(pkl.read_bytes()[:-5])
    elif damage == "rewrite":
        with open(pkl, "wb") as handle:
            pickle.dump({"frames": [], "wall_s": 0.0}, handle)
    else:
        pkl.unlink()
    assert fns["step_ckpt_valid"]("render") is None, f"a {damage}d pickle must not satisfy the checkpoint"


def test_a_corrupt_state_file_is_a_miss_rather_than_a_crash(checkpoint):
    """A run killed mid-write leaves a partial JSON file, and the next attempt must simply redo the step."""
    fns, env, _, _ = checkpoint
    (env["DIR_CKPT"] / "step_render.json").write_text('{"status": "do')
    assert fns["step_ckpt_valid"]("render") is None
    (env["DIR_CKPT"] / "step_render.json").write_text(json.dumps({"status": "running", "param_hash": "hash_A"}))
    assert fns["step_ckpt_valid"]("render") is None, "only a completed step may be resumed"


def test_committing_without_the_contracted_variables_fails_loudly(checkpoint):
    """A stale contract must stop the run at the step that broke it, not at the cell that later reads a name."""
    fns, _, user_ns, _ = checkpoint
    user_ns.update({"frames": [1]})
    fns["step_ckpt_begin"]("render")
    with pytest.raises(AssertionError, match=r"finished without defining \['wall_s'\]"):
        fns["step_ckpt_commit"]("render")


def test_resume_answers_to_what_a_knob_does_and_not_to_the_prose_about_it():
    """A note is an explanation of a value. Hashing it made a comment edit cost every finished step.

    Measured: correcting one tolerance's source note, its value untouched, logged `config drifted at
    PHYSICS_ROTATION_TOL` on the resume and re-executed six committed steps including a 150-second probe. The
    fields that decide what the run does are hashed; the prose that explains them is kept in the configuration
    record and in CONFIG_HASH, which is where a reviewer reads it.
    """
    import hashlib

    import yaml

    stable = nbsource.cell_containing("STABLE_CONFIG_YAML_TEXT = ")[1]
    assert '("value", "units", "valid")' in stable, \
        "the stable hash is built from some other field set; if that set includes the note, a comment invalidates a run"

    rows = {"PHYSICS_ROTATION_TOL": {"value": "0.02", "source": "default", "units": "fraction", "valid": "",
                                     "note": "why this number is what it is"}}

    def stable_text(config):
        cfg = {knob: {field: entry[field] for field in ("value", "units", "valid")} for knob, entry in config.items()}
        return yaml.safe_dump(cfg, sort_keys=True)

    reworded = {"PHYSICS_ROTATION_TOL": dict(rows["PHYSICS_ROTATION_TOL"], note="the same number, better explained")}
    loosened = {"PHYSICS_ROTATION_TOL": dict(rows["PHYSICS_ROTATION_TOL"], value="0.05")}
    def digest(config):
        return hashlib.sha256(stable_text(config).encode()).hexdigest()

    assert digest(reworded) == digest(rows), "rewriting a note must not invalidate a single finished step"
    assert digest(loosened) != digest(rows), \
        "changing a bar has to invalidate every checkpoint measured under the old one, and this no longer does"


def test_a_private_name_that_crosses_a_region_is_still_a_dependency_of_it():
    """The contract is derived, so what the deriving pass agrees to ignore is what a resume fails on.

    It ignored every name beginning with an underscore, on the convention that such a name is a cell-local
    temporary. Six regions have one that is not, and the first of them ended a resumed run with a NameError
    twelve steps past the region that built it.
    """
    import subprocess
    import sys

    checker = Path(__file__).resolve().parents[1] / "assets/rework/ckpt_provides.py"
    source = checker.read_text()
    assert 'if not n.startswith("_")' not in source, \
        "the contract checker excludes private names again, so a private name crossing a region is invisible to it"

    done = subprocess.run([sys.executable, str(checker), "--check"], capture_output=True, text=True)
    assert done.returncode == 0, \
        f"the derived checkpoint contract is not satisfied by the notebook's own STEP_CKPT_PROVIDES:\n{done.stdout}"

    contract = nbsource.cell_containing("STEP_CKPT_PROVIDES = {")[1]
    for name in ("_patch_tangent_normals", "_factorial_levels", "_physics_default_prim", "_authored_row", "_radio_raw"):
        assert f'"{name}"' in contract, f"{name} crosses a checkpoint boundary and has to be restored with its step"


def test_a_checkpoint_that_predates_its_contract_is_a_miss():
    """Every other validity check can pass on a pickle that carries too little to satisfy the current contract.

    W34 added five names to the contract. Without this, the next resume restores the same older pickles, which
    were written before those names existed, and fails on exactly the NameError the resume was fixing.
    """
    guard = nbsource.cell_containing("def step_ckpt_valid")[1]
    assert '_short = sorted(set(STEP_CKPT_PROVIDES.get(name, [])) - set(state.get("provides", [])))' in guard, \
        "a checkpoint's coverage of the current contract is not checked, so a contract change silently under-restores"
    assert guard.index("_short") < guard.index("return state"), \
        "the coverage check has to run before the checkpoint is accepted"


def test_every_knob_declares_a_validity_set_the_frozen_configuration_can_hold():
    """The whole configuration is written out as YAML before anything else runs, so a knob that cannot be
    represented there ends the run in its first half-minute with a YAML error and no mention of the knob.

    That is a cheap failure and a confusing one. A validity set is a statement to a reader about what values
    are allowed, and in this notebook it is written as prose or as an alternation; the trap is expressing it as
    a Python object that happens to read well in source, such as a `range`, which the safe dumper refuses.
    """
    import yaml

    offenders = []
    for _index, _kind, source in nbsource.cells():
        if "knob(" not in source:
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "knob"):
                continue
            valid = next((kw.value for kw in node.keywords if kw.arg == "valid"), None)
            if valid is None:
                continue
            name = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else "?"
            if isinstance(valid, ast.Call) and getattr(valid.func, "id", None) == "range":
                offenders.append(f"{name} declares its validity as a range object, which safe YAML cannot represent")
                continue
            try:
                literal = ast.literal_eval(valid)
            except ValueError:
                continue
            try:
                yaml.safe_dump(literal)
            except yaml.YAMLError:
                offenders.append(f"{name} declares a validity set of type {type(literal).__name__}, which safe YAML cannot represent")
    assert not offenders, "the frozen configuration would fail to write: " + "; ".join(offenders)


def test_no_table_name_is_bound_to_two_different_tables():
    """The notebook's globals are one namespace from the first cell to the last.

    Section 8.1 built the rebuild plan and section 8.2 built the rebuild queue, and both bound `rebuild_df`.
    Section 8.4's coverage re-check then asked the queue for a column only the plan has and died on
    `KeyError: 'class'` — a real check on real evidence that had quietly lost its subject. The derived
    checkpoint contract had picked the collision up too, recording that the queue step provides the name the
    plan's reader wanted, so a resumed run would have restored the wrong table and believed itself correct.

    The rule is stricter than that defect requires on purpose: two `dframe(...)` results may not share a name
    anywhere, whether or not anything currently reads the loser. `audit_df` and `ndf_match_df` were each two
    tables as well and had cost nothing yet, which is not a property a name keeps.
    """
    bound = {}
    for index, source in nbsource.code_cells():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Assign) and "dframe(" in ast.unparse(node.value)):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    bound.setdefault(target.id, set()).add(index)
    collisions = {name: sorted(cells) for name, cells in bound.items() if len(cells) > 1}
    assert not collisions, ("a table name is built in more than one cell, so which table it holds depends on "
                            "execution order: " + "; ".join(f"{name} in cells {cells}" for name, cells in sorted(collisions.items())))
