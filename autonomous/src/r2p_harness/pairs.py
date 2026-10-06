"""We turn the scenario knobs into a plan of pairs and arms with derived seeds, and we write and read that plan."""

from __future__ import annotations

import datetime
import getpass
import json
import os
import secrets
from pathlib import Path

from r2p_harness import schema, streams
from r2p_harness.knobs import knob_int, knob_str

POLICIES = {
    "scripted": {"policy_kind": "scripted", "consumes_images": False},
    "bc": {"policy_kind": "learned", "consumes_images": False},
    "ppo": {"policy_kind": "learned", "consumes_images": False},
}
ARMS = ("rasterized", "path_traced")
# README section 5: the base code's renderer tokens recorded in frame.json beside the protocol labels; Group 2 confirms the mapping.
RENDERER_CODE_NAMES = {"rasterized": "RealTimePathTracing", "path_traced": "PathTracing"}
MODES = ("replay", "closed_loop_null", "closed_loop")
# Base code acceptance sets mirrored so a refusal arrives at plan time instead of inside the GPU allocation: Group2Storage.__init__ refuses other cadences, save modes and kept counts (group2_storage.py:68-72) and dashboard_config.py:464-468 validates the same sets; the launcher's --group2-capture-every is a bare positive int (run_autonomous.py:342, agent4.md section 2 lines 60-62).
CAPTURE_EVERY_ACCEPTED = (1, 10, 50, 100)
SAVE_MODE_ACCEPTED = (0, 1, 2, 3)
KEEP_EPISODES_ACCEPTED = (1, 2, 3, 4, 5)
# dashboard_config.py:469-474 validates each resolution axis to 64..4096 and pt_spp to 1..2048 before Kit starts.
RESOLUTION_RANGE = (64, 4096)
PT_SPP_RANGE = (1, 2048)
_ATTEMPT_PREFIX = "r2p_"
_ATTEMPT_HEX_BYTES = 4
_TMP_HEX_BYTES = 6
_REFUSED_PREFIXES = ("/data/shared",)
_GROUP_ROOT_PARENT = "/data/groups"
_RECORDS_COMPONENT = "records"
_TEAM_RUNS_ROOT = "/data/groups/autonomous/runs"
_SCRATCH_PARENT = "/data/scratch"
_PROJECT_SEED_KNOB = "JWST_PROJECT_SEED"


def scenario_settings() -> dict:
    """We read every scenario-defining knob of README section 3 and return the dict the scenario digest covers."""
    resolution_text = knob_str("R2P_RESOLUTION", "2464 2056")
    parts = resolution_text.split()
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"R2P_RESOLUTION expects two positive integers separated by whitespace, detected {resolution_text!r}")
    settings = {
        "scene_source": knob_str("R2P_SCENE_SOURCE", "group1"),
        "group1_scene_mode": knob_str("R2P_GROUP1_SCENE_MODE", "jwst"),
        "controller": knob_str("R2P_CONTROLLER", "scripted"),
        "checkpoint": knob_str("R2P_CHECKPOINT", ""),
        "episodes": knob_int("R2P_EPISODES", 1),
        "max_steps": knob_int("R2P_MAX_STEPS", 2400),
        "abort_every": knob_int("R2P_ABORT_EVERY", 0),
        "abort_trigger_step": knob_int("R2P_ABORT_TRIGGER_STEP", 600),
        "display_speed": knob_int("R2P_DISPLAY_SPEED", 4),
        "capture_every": knob_int("R2P_CAPTURE_EVERY", 100),
        "resolution_w": int(parts[0]),
        "resolution_h": int(parts[1]),
        "pt_spp": knob_int("R2P_PT_SPP", 128),
        "save_mode": knob_int("R2P_SAVE_MODE", 3),
        "keep_episodes": knob_int("R2P_KEEP_EPISODES", 5),
        "device": knob_str("R2P_DEVICE", "cuda:0"),
    }
    if settings["controller"] not in POLICIES:
        raise ValueError(f"R2P_CONTROLLER={settings['controller']!r} is not a known policy; known {sorted(POLICIES)}")
    if settings["capture_every"] not in CAPTURE_EVERY_ACCEPTED:
        raise ValueError(f"R2P_CAPTURE_EVERY={settings['capture_every']} is not accepted by the base code (group2_storage.py:71); accepted {CAPTURE_EVERY_ACCEPTED}")
    if settings["save_mode"] not in SAVE_MODE_ACCEPTED:
        raise ValueError(f"R2P_SAVE_MODE={settings['save_mode']} is not accepted by the base code (group2_storage.py:67); accepted {SAVE_MODE_ACCEPTED}")
    if settings["keep_episodes"] not in KEEP_EPISODES_ACCEPTED:
        raise ValueError(f"R2P_KEEP_EPISODES={settings['keep_episodes']} is not accepted by the base code (group2_storage.py:69); accepted {KEEP_EPISODES_ACCEPTED}")
    for name in ("episodes", "max_steps", "display_speed"):
        if settings[name] < 1:
            raise ValueError(f"scenario setting {name}={settings[name]} must be at least 1")
    for name in ("resolution_w", "resolution_h"):
        if not RESOLUTION_RANGE[0] <= settings[name] <= RESOLUTION_RANGE[1]:
            raise ValueError(f"R2P_RESOLUTION axis {name}={settings[name]} is outside the base code range {RESOLUTION_RANGE[0]}..{RESOLUTION_RANGE[1]} (dashboard_config.py:471-473); the launcher would refuse it only after Kit starts")
    if not PT_SPP_RANGE[0] <= settings["pt_spp"] <= PT_SPP_RANGE[1]:
        raise ValueError(f"R2P_PT_SPP={settings['pt_spp']} is outside the base code range {PT_SPP_RANGE[0]}..{PT_SPP_RANGE[1]} (dashboard_config.py:474); the launcher would refuse it only after Kit starts")
    if settings["abort_every"] < 0 or settings["abort_trigger_step"] < 0:
        raise ValueError(f"abort settings must be non-negative, detected abort_every={settings['abort_every']} abort_trigger_step={settings['abort_trigger_step']}")
    # group2_storage.py:279-280 evicts archives down to keep_episodes when a new episode is admitted, so frames of earlier episodes vanish before verification when episodes exceed it.
    if settings["episodes"] > settings["keep_episodes"]:
        raise ValueError(f"R2P_EPISODES={settings['episodes']} exceeds R2P_KEEP_EPISODES={settings['keep_episodes']}: the base code retention keeps only the newest keep_episodes episode archives per arm run (group2_storage.py:243-280), so verify_arm would find fewer frame pairs than {settings['episodes']} episodes produce; raise R2P_KEEP_EPISODES (accepted {KEEP_EPISODES_ACCEPTED}) or plan more pairs with fewer episodes each")
    print(f"scenario_settings scene={settings['scene_source']}/{settings['group1_scene_mode']} controller={settings['controller']} episodes={settings['episodes']} keep_episodes={settings['keep_episodes']} max_steps={settings['max_steps']} capture_every={settings['capture_every']} resolution={settings['resolution_w']}x{settings['resolution_h']} pt_spp={settings['pt_spp']} save_mode={settings['save_mode']} device={settings['device']}", flush=True)
    return settings


def default_run_root() -> Path:
    """We resolve the attempt root parent from R2P_RUN_ROOT, defaulting to the member's private scratch."""
    return Path(knob_str("R2P_RUN_ROOT", f"{_SCRATCH_PARENT}/{getpass.getuser()}/jwst_output/r2p_harness"))


def refuse_forbidden_root(path: Path, purpose: str) -> Path:
    """We refuse PATH when it lies under the shared tree, any records tree or any group tree other than our team run folder, checking the path as given and as resolved."""
    given = Path(os.path.abspath(os.path.expanduser(str(path))))
    candidates = {given, given.resolve(strict=False)}
    group_parts = Path(_GROUP_ROOT_PARENT).parts
    runs_root = Path(_TEAM_RUNS_ROOT)
    for candidate in sorted(candidates):
        text = candidate.as_posix()
        parts = candidate.parts
        for prefix in _REFUSED_PREFIXES:
            if text == prefix or text.startswith(prefix + "/"):
                raise ValueError(f"{purpose} refuses {given} (resolves to {candidate}): it lies under {prefix}, which is the published copy")
        if _RECORDS_COMPONENT in parts:
            raise ValueError(f"{purpose} refuses {given} (resolves to {candidate}): it lies in a records tree")
        if parts[: len(group_parts)] == group_parts:
            if candidate == runs_root or runs_root in candidate.parents:
                continue
            team_root = Path(*parts[: len(group_parts) + 1]) if len(parts) > len(group_parts) else candidate
            raise ValueError(f"{purpose} refuses {given} (resolves to {candidate}): it lies under the published group root {team_root}; the only group tree the harness writes is {runs_root}")
    return given


def check_run_root(path: Path) -> Path:
    """We accept a run root only inside the member's private scratch or the team run folder, after the forbidden-tree check."""
    given = refuse_forbidden_root(path, "run root")
    allowed = (Path(_SCRATCH_PARENT) / getpass.getuser(), Path(_TEAM_RUNS_ROOT))
    for root in allowed:
        if given == root or root in given.parents:
            print(f"run root accepted path={given} under={root}", flush=True)
            return given
    raise ValueError(f"run root refuses {given}: allowed roots are {[r.as_posix() for r in allowed]}")


def new_attempt_id(now_utc: datetime.datetime | None = None) -> str:
    """We mint an attempt id from the UTC clock and a short random hex, used only when no attempt root is given."""
    stamp = (now_utc or datetime.datetime.now(datetime.timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"{_ATTEMPT_PREFIX}{stamp}_{secrets.token_hex(_ATTEMPT_HEX_BYTES)}"


def plan_mode(policy: dict) -> str:
    """We derive the plan mode from the policy table: closed_loop_null unless the policy consumes images."""
    return "closed_loop" if policy["consumes_images"] else "closed_loop_null"


def arm_root_for(attempt_root: Path, pair_id: str, arm: str) -> str:
    """We derive the arm root of README section 4 from the attempt root, the pair id and the arm label."""
    return (Path(attempt_root) / "pairs" / pair_id / arm).as_posix()


def build_plan(scenario_id: str, pairs: int, policy_id: str, attempt_root: Path | None, knob_snapshot: dict) -> dict:
    """We build the plan document for PAIRS pairs of POLICY_ID under ATTEMPT_ROOT, refusing the perception-action mode in version one."""
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ValueError(f"build_plan expects a non-empty scenario_id, detected {scenario_id!r}")
    if isinstance(pairs, bool) or not isinstance(pairs, int) or pairs < 1:
        raise ValueError(f"build_plan expects pairs >= 1, detected {pairs!r}")
    if policy_id not in POLICIES:
        raise ValueError(f"build_plan refuses policy_id={policy_id!r}; known policies {sorted(POLICIES)}")
    if not isinstance(knob_snapshot, dict):
        raise ValueError(f"build_plan expects a dict knob_snapshot, detected {type(knob_snapshot).__name__}")
    policy = {"policy_id": policy_id, **POLICIES[policy_id]}
    mode = plan_mode(policy)
    if mode == "closed_loop":
        print(f"build_plan refuses mode={mode} policy_id={policy_id}: version one has no perception-action path; the harness launches identically configured arms only (README section 1)", flush=True)
        raise ValueError(f"mode {mode!r} refused in version one for policy {policy_id!r}; only closed_loop_null (plus derived replay) is supported")
    settings = scenario_settings()
    if settings["controller"] != policy_id:
        raise ValueError(f"policy_id={policy_id!r} (argument) disagrees with R2P_CONTROLLER={settings['controller']!r} (knob); set both to the same policy")
    project_seed = knob_int(_PROJECT_SEED_KNOB, 50)
    if attempt_root is None:
        run_root = check_run_root(default_run_root())
        attempt_id = new_attempt_id()
        root = run_root / attempt_id
    else:
        root = check_run_root(Path(attempt_root))
        attempt_id = root.name
    digest = streams.scenario_digest(settings)
    print(f"build_plan scenario_id={scenario_id} scenario_digest={digest} policy={policy_id} mode={mode} pairs={pairs} project_seed={project_seed} attempt_root={root}", flush=True)
    plan_pairs = []
    for pair_index in range(pairs):
        pid = streams.pair_id(digest, policy_id, pair_index)
        seeds = streams.substream_seeds(project_seed, pid)
        per_episode = streams.episode_seeds(seeds["initial_conditions"], settings["episodes"])
        records = streams.seed_records(project_seed, pid, settings["abort_every"], settings["abort_trigger_step"])
        arms = []
        for arm in ARMS:
            arms.append({
                "arm": arm,
                "renderer_code_name": RENDERER_CODE_NAMES[arm],
                "run_id": f"{pid}_{arm}",
                "arm_root": arm_root_for(root, pid, arm),
            })
        plan_pairs.append({
            "pair_id": pid,
            "pair_index": pair_index,
            "launcher_seed": seeds["initial_conditions"],
            "seeds": seeds,
            "seed_records": records,
            "arms": arms,
        })
        print(f"build_plan pair {pair_index + 1}/{pairs} pair_id={pid} launcher_seed={seeds['initial_conditions']} episode_seeds={per_episode[0]}..{per_episode[-1]} arms={[a['run_id'] for a in arms]}", flush=True)
    plan = {
        "attempt_id": attempt_id,
        "attempt_root": root.as_posix(),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scenario_id": scenario_id,
        "scenario_digest": digest,
        "policy": policy,
        "mode": mode,
        "derivation_version": streams.DERIVATION_VERSION,
        "schema_version": schema.SCHEMA_VERSION,
        "project_seed": project_seed,
        "settings": settings,
        "knob_snapshot": knob_snapshot,
        "pairs": plan_pairs,
    }
    schema.validate_document("plan", plan)
    print(f"build_plan done attempt_id={attempt_id} pairs={len(plan_pairs)} arms={len(plan_pairs) * len(ARMS)}", flush=True)
    return plan


def write_plan(plan: dict, path: Path) -> Path:
    """We validate PLAN and write it to PATH through a temporary file and os.replace, honoring the umask so teammates can read it, never under a forbidden tree."""
    target = refuse_forbidden_root(Path(path), "write_plan")
    schema.validate_document("plan", plan)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plan, indent=2, sort_keys=False) + "\n"
    tmp = target.parent / f".{target.name}.{secrets.token_hex(_TMP_HEX_BYTES)}.tmp"
    # os.open with mode 0o666 lets the process umask decide the final bits, unlike mkstemp which fixes 0o600 and would hide the plan from teammates under the team run folder.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, target)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    print(f"write_plan path={target} bytes={target.stat().st_size} mode={oct(target.stat().st_mode & 0o777)} attempt_id={plan['attempt_id']} pairs={len(plan['pairs'])}", flush=True)
    return target


def load_plan(path: Path) -> dict:
    """We read a plan, validate its shape, and refuse one whose digests, ids, seeds, roots, policy or mode no longer follow from its own settings."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"load_plan: no plan at {source}")
    with open(source, encoding="utf-8") as fh:
        plan = json.load(fh)
    schema.validate_document("plan", plan)
    if plan["derivation_version"] != streams.DERIVATION_VERSION:
        raise ValueError(f"load_plan {source}: derivation_version {plan['derivation_version']!r} differs from this harness {streams.DERIVATION_VERSION!r}")
    if plan["schema_version"] != schema.SCHEMA_VERSION:
        raise ValueError(f"load_plan {source}: schema_version {plan['schema_version']!r} differs from this harness {schema.SCHEMA_VERSION!r}")
    policy = plan["policy"]
    policy_id = policy["policy_id"]
    if policy_id not in POLICIES:
        raise ValueError(f"load_plan {source}: policy_id {policy_id!r} is not in the policy table {sorted(POLICIES)}")
    expected_policy = {"policy_id": policy_id, **POLICIES[policy_id]}
    if policy != expected_policy:
        raise ValueError(f"load_plan {source}: policy recorded {policy} but the policy table gives {expected_policy}")
    settings = plan["settings"]
    if settings.get("controller") != policy_id:
        raise ValueError(f"load_plan {source}: settings.controller {settings.get('controller')!r} disagrees with policy_id {policy_id!r}")
    expected_mode = plan_mode(policy)
    if plan["mode"] != expected_mode:
        raise ValueError(f"load_plan {source}: mode recorded {plan['mode']!r} but the policy (consumes_images={policy['consumes_images']}) derives {expected_mode!r}")
    if expected_mode == "closed_loop":
        raise ValueError(f"load_plan {source}: mode {expected_mode!r} is refused in version one; no policy consumes images (README section 1)")
    expected_digest = streams.scenario_digest(settings)
    if plan["scenario_digest"] != expected_digest:
        raise ValueError(f"load_plan {source}: scenario_digest recorded {plan['scenario_digest']} but settings digest to {expected_digest}")
    project_seed = plan["project_seed"]
    if isinstance(project_seed, bool) or not isinstance(project_seed, int):
        raise ValueError(f"load_plan {source}: project_seed {project_seed!r} is not an int")
    snapshot_seed = _project_seed_from_snapshot(plan["knob_snapshot"], source)
    if snapshot_seed is not None and snapshot_seed != project_seed:
        raise ValueError(f"load_plan {source}: project_seed recorded {project_seed} but the knob snapshot resolves {_PROJECT_SEED_KNOB} to {snapshot_seed}")
    root = check_run_root(Path(plan["attempt_root"]))
    if root.as_posix() != plan["attempt_root"]:
        raise ValueError(f"load_plan {source}: attempt_root {plan['attempt_root']!r} is not the normalized path {root.as_posix()!r}")
    if root.name != plan["attempt_id"]:
        raise ValueError(f"load_plan {source}: attempt_id {plan['attempt_id']!r} differs from the attempt_root name {root.name!r}")
    for position, pair in enumerate(plan["pairs"]):
        if pair["pair_index"] != position:
            raise ValueError(f"load_plan {source}: pairs[{position}] records pair_index {pair['pair_index']!r}, expected {position}; pairs are written in index order without gaps or repeats")
        expected_pid = streams.pair_id(expected_digest, policy_id, position)
        if pair["pair_id"] != expected_pid:
            raise ValueError(f"load_plan {source}: pair_index {position} records pair_id {pair['pair_id']} but derives {expected_pid}")
        expected_seeds = streams.substream_seeds(project_seed, expected_pid)
        if pair["seeds"] != expected_seeds:
            raise ValueError(f"load_plan {source}: pair {expected_pid} records seeds {pair['seeds']} but derives {expected_seeds}")
        if pair["launcher_seed"] != expected_seeds["initial_conditions"]:
            raise ValueError(f"load_plan {source}: pair {expected_pid} records launcher_seed {pair['launcher_seed']!r} but its initial_conditions seed is {expected_seeds['initial_conditions']}")
        streams.episode_seeds(expected_seeds["initial_conditions"], settings["episodes"])
        expected_records = streams.seed_records(project_seed, expected_pid, settings["abort_every"], settings["abort_trigger_step"])
        if pair["seed_records"] != expected_records:
            differing = [(index, [c for c in streams.SEED_RECORD_COLUMNS if index >= len(pair["seed_records"]) or pair["seed_records"][index].get(c) != expected[c]]) for index, expected in enumerate(expected_records)]
            raise ValueError(f"load_plan {source}: pair {expected_pid} seed_records differ from the derivation at {[d for d in differing if d[1]]}; recorded {len(pair['seed_records'])} records, derived {len(expected_records)}")
        arm_labels = tuple(a["arm"] for a in pair["arms"])
        if arm_labels != ARMS:
            raise ValueError(f"load_plan {source}: pair {expected_pid} arms {arm_labels} differ from {ARMS}")
        for arm in pair["arms"]:
            expected_run_id = f"{expected_pid}_{arm['arm']}"
            if arm["run_id"] != expected_run_id:
                raise ValueError(f"load_plan {source}: arm run_id {arm['run_id']!r} differs from {expected_run_id!r}")
            if arm["renderer_code_name"] != RENDERER_CODE_NAMES[arm["arm"]]:
                raise ValueError(f"load_plan {source}: arm {arm['arm']} records renderer_code_name {arm['renderer_code_name']!r} but the token table gives {RENDERER_CODE_NAMES[arm['arm']]!r}")
            expected_arm_root = arm_root_for(root, expected_pid, arm["arm"])
            if arm["arm_root"] != expected_arm_root:
                raise ValueError(f"load_plan {source}: arm {arm['arm']} of pair {expected_pid} records arm_root {arm['arm_root']!r} but the attempt root derives {expected_arm_root!r}")
    print(f"load_plan path={source} attempt_id={plan['attempt_id']} attempt_root={root} scenario_digest={plan['scenario_digest']} policy={policy_id} pairs={len(plan['pairs'])} mode={plan['mode']} project_seed={project_seed}", flush=True)
    return plan


def _project_seed_from_snapshot(knob_snapshot: dict, source: Path) -> int | None:
    """We resolve the project seed the knob snapshot implies, or None when the snapshot does not carry that knob."""
    if not isinstance(knob_snapshot, dict) or _PROJECT_SEED_KNOB not in knob_snapshot:
        return None
    raw = knob_snapshot[_PROJECT_SEED_KNOB]
    if raw is None or raw == "":
        return 50
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"load_plan {source}: knob snapshot {_PROJECT_SEED_KNOB}={raw!r} does not cast to int") from exc
