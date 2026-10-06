"""We build, supervise and verify one renderer arm of a pair as an external launcher process, judging it by its outputs and never by its exit code."""

from __future__ import annotations

import csv
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image  # decode and size check of every archived PNG
from tqdm import tqdm  # progress over the archived step folders

from r2p_harness import pairs, slurm, streams
from r2p_harness.knobs import knob_bool, knob_float, knob_int, knob_str

LAUNCH_MODES = ("livestream", "viz_kit", "headless_cameras")
LAUNCHER_MODULE = "launchers.run_autonomous"
ARGV_NAME = "launcher.argv.json"
LOG_NAME = "launcher.log"
RECEIPT_NAME = "arm_receipt.json"
RUN_DIR = "run"
METRICS_DIR = "metrics"
STORAGE_DIR = "group2_capture"
STATUS_NAME = "status.json"
EPISODES_NAME = "episodes.csv"
EPISODE_PREFIX = "episode_"
STEP_PREFIX = "step_"
FRAME_FILES = ("rgb_rt.png", "rgb_pt.png", "frame.json")
COMPLETED_STATE = "completed"
# agent4.md (question set 1, launcher) section 2: truth is the launcher's only observation-source choice, and the run-verified template of section 10 passes it explicitly.
OBSERVATION_SOURCE = "truth"
RECEIPT_REQUIRED = ("pair_id", "arm", "run_id", "wall_s", "exit_status", "started_utc", "ended_utc", "accepted", "reasons", "paths")
# agent0.md (question set 2, record schemas) section 3.1: the base code archives a captured step when step % SAVE_INTERVALS[save_mode] == 0, and save mode 0 archives nothing.
SAVE_INTERVAL_STEPS = {0: None, 1: 1, 2: 10, 3: 100}
SETTINGS_KEYS = (
    "scene_source", "group1_scene_mode", "controller", "checkpoint", "episodes", "max_steps", "abort_every",
    "abort_trigger_step", "display_speed", "capture_every", "resolution_w", "resolution_h", "pt_spp", "save_mode",
    "keep_episodes", "device",
)
_LIVESTREAM_PREFIX = "--/exts/omni.kit.livestream.app/primaryStream/"
_EULA_ENV = {"OMNI_KIT_ACCEPT_EULA": "Y", "ACCEPT_EULA": "Y", "PRIVACY_CONSENT": "Y"}
_PASSTHROUGH_ENV = ("KIT_PORTABLE_ROOT",)
_TAILSCALE_INTERFACE = "tailscale0"
_INET_PATTERN = re.compile(r"\binet\s+(\d{1,3}(?:\.\d{1,3}){3})/\d+")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")


def base_root() -> Path:
    """We resolve the jwst_code package directory of README section 2 and refuse one that lacks the launcher module."""
    default = os.environ.get("INSPECTION_ROOT") or str(Path.home() / "jwst_inspect" / "autonomous" / "src" / "jwst_code")
    root = Path(knob_str("R2P_BASE_ROOT", default)).expanduser()
    launcher = root.joinpath(*LAUNCHER_MODULE.split(".")).with_suffix(".py")
    if not launcher.is_file():
        raise FileNotFoundError(f"base root {root} has no {launcher.relative_to(root)}; set R2P_BASE_ROOT to the jwst_code directory")
    return root


def interpreter() -> Path:
    """We resolve the Isaac Lab interpreter under R2P_ISAACLAB_ROOT and refuse a missing one."""
    root = Path(knob_str("R2P_ISAACLAB_ROOT", "/data/shared/env/IsaacLab"))
    python = root / "env_isaaclab" / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(f"Isaac Lab interpreter missing at {python}; detected R2P_ISAACLAB_ROOT={root}")
    return python


def launch_mode() -> str:
    """We read the launch mode knob and refuse a value outside the three modes of README section 3."""
    mode = knob_str("R2P_LAUNCH_MODE", "livestream")
    if mode not in LAUNCH_MODES:
        raise ValueError(f"R2P_LAUNCH_MODE={mode!r} is not one of {LAUNCH_MODES}")
    return mode


def stream_public_ip() -> str:
    """We take the livestream public IP from R2P_STREAM_PUBLIC_IP or read it from the tailscale0 interface, failing loudly when neither yields one."""
    configured = knob_str("R2P_STREAM_PUBLIC_IP", "")
    if configured:
        return configured
    tool = shutil.which("ip")
    if tool is None:
        raise RuntimeError(f"R2P_STREAM_PUBLIC_IP is unset and no ip tool is on PATH, so the {_TAILSCALE_INTERFACE} address cannot be read")
    command = [tool, "-4", "-o", "addr", "show", _TAILSCALE_INTERFACE]
    print(f"stream_public_ip detecting address with {' '.join(command)}", flush=True)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    match = _INET_PATTERN.search(result.stdout)
    if result.returncode != 0 or match is None:
        raise RuntimeError(f"no IPv4 address on {_TAILSCALE_INTERFACE}: exit={result.returncode} stdout={result.stdout.strip()!r} stderr={result.stderr.strip()!r}; set R2P_STREAM_PUBLIC_IP")
    print(f"stream_public_ip detected {match.group(1)} on {_TAILSCALE_INTERFACE}", flush=True)
    return match.group(1)


def kit_args() -> str:
    """We build the livestream kit arguments of the run-verified template (agent4.md, question set 1, section 10) from the stream knobs."""
    address = stream_public_ip()
    signal_port = knob_int("R2P_STREAM_SIGNAL_PORT", 49100)
    udp_port = knob_int("R2P_STREAM_UDP_PORT", 47998)
    width = knob_int("R2P_STREAM_WIDTH", 1920)
    height = knob_int("R2P_STREAM_HEIGHT", 1080)
    if min(signal_port, udp_port, width, height) < 1:
        raise ValueError(f"stream knobs must be positive, detected signal_port={signal_port} udp_port={udp_port} width={width} height={height}")
    parts = [
        f"{_LIVESTREAM_PREFIX}publicIp={address}",
        f"{_LIVESTREAM_PREFIX}signalPort={signal_port}",
        f"{_LIVESTREAM_PREFIX}streamPort={udp_port}",
        f"{_LIVESTREAM_PREFIX}allowDynamicResize=false",
        f"--/app/window/width={width}",
        f"--/app/window/height={height}",
        f"--/app/renderer/resolution/width={width}",
        f"--/app/renderer/resolution/height={height}",
    ]
    return " ".join(parts)


def arm_paths(arm_root: Path, run_id: str) -> dict:
    """We derive every path of README section 4 for one arm from its root and run id."""
    root = Path(arm_root)
    run_dir = root / RUN_DIR / run_id
    return {
        "arm_root": root,
        "argv_json": root / ARGV_NAME,
        "launcher_log": root / LOG_NAME,
        "receipt": root / RECEIPT_NAME,
        "retention_root": root / RUN_DIR,
        "run_dir": run_dir,
        "out_dir": run_dir / METRICS_DIR,
        "status_json": run_dir / METRICS_DIR / STATUS_NAME,
        "episodes_csv": run_dir / METRICS_DIR / EPISODES_NAME,
        "storage_root": run_dir / STORAGE_DIR,
    }


def arm_run_id(arm_root: Path) -> str:
    """We read the run id back from an arm root, which README section 4 fixes as pairs/<pair_id>/<arm>."""
    root = Path(arm_root)
    arm = root.name
    pair_id = root.parent.name
    if arm not in pairs.ARMS or not _HEX16.match(pair_id):
        raise ValueError(f"arm root {root} is not pairs/<pair_id>/<arm>: detected pair_id={pair_id!r} arm={arm!r}, arms {pairs.ARMS}")
    return f"{pair_id}_{arm}"


def archived_steps(max_steps: int, capture_every: int, save_mode: int) -> list[int]:
    """We list the control steps whose frame pair the base code archives under one episode for these settings."""
    if save_mode not in SAVE_INTERVAL_STEPS:
        raise ValueError(f"save_mode={save_mode!r} is not one of {sorted(SAVE_INTERVAL_STEPS)}")
    if max_steps < 1 or capture_every < 1:
        raise ValueError(f"max_steps={max_steps} and capture_every={capture_every} must both be at least 1")
    interval = SAVE_INTERVAL_STEPS[save_mode]
    if interval is None:
        return []
    # agent1.md section 4.2: capture runs at on_step_start for control steps 0 .. max_steps-1, so the step equal to max_steps never renders.
    return [step for step in range(0, max_steps, capture_every) if step % interval == 0]


def launcher_argv(plan: dict, pair: dict, arm, settings: dict) -> dict:
    """We build the exact argv, cwd and environment that launch one arm in the configured mode, following the run-verified template of agent4.md (question set 1) section 10."""
    _check_settings(settings)
    _check_pair_in_plan(plan, pair, settings)
    entry = _arm_entry(pair, arm)
    label = entry["arm"]
    run_id = entry["run_id"]
    expected_run_id = f"{pair['pair_id']}_{label}"
    if run_id != expected_run_id:
        raise ValueError(f"arm run_id {run_id!r} differs from {expected_run_id!r} required by README section 4")
    seed = int(pair["seeds"]["initial_conditions"])
    if int(pair.get("launcher_seed", seed)) != seed:
        raise ValueError(f"pair {pair['pair_id']} launcher_seed {pair.get('launcher_seed')} differs from its initial_conditions seed {seed}")
    paths = arm_paths(Path(entry["arm_root"]), run_id)
    root = base_root()
    python = interpreter()
    mode = launch_mode()
    factory_root = knob_str("R2P_FACTORY_ROOT", "/data/groups/benchmark/source/src/generation")
    argv = [str(python), "-u", "-B", "-m", LAUNCHER_MODULE]
    device = str(settings["device"])
    if mode == "livestream":
        argv += ["--livestream", "2", "--viz", "kit", "--device", device, "--kit_args", kit_args()]
    elif mode == "viz_kit":
        argv += ["--viz", "kit", "--device", device]
    else:
        argv += ["--enable_cameras", "--device", device]
    argv += ["--scene-source", str(settings["scene_source"]), "--group1-scene-mode", str(settings["group1_scene_mode"])]
    argv += ["--controller", str(settings["controller"]), "--observation-source", OBSERVATION_SOURCE]
    if settings["checkpoint"]:
        argv += ["--checkpoint", str(settings["checkpoint"])]
    argv += ["--episodes", str(settings["episodes"]), "--seed", str(seed), "--max-steps", str(settings["max_steps"])]
    argv += ["--abort-every", str(settings["abort_every"]), "--abort-trigger-step", str(settings["abort_trigger_step"])]
    # the team batch template gates on every episode of the run (agent4.md, question set 1, section 3), so the gate minimum follows the episode count
    argv += ["--display-speed", str(settings["display_speed"]), "--gate-min-episodes", str(settings["episodes"])]
    argv += ["--run-id", run_id, "--out-dir", str(paths["out_dir"])]
    argv += ["--group2-factory-root", factory_root, "--group2-capture-every", str(settings["capture_every"])]
    argv += ["--group2-resolution", str(settings["resolution_w"]), str(settings["resolution_h"]), "--group2-pt-spp", str(settings["pt_spp"])]
    argv += ["--group2-save-mode", str(settings["save_mode"]), "--group2-keep-episodes", str(settings["keep_episodes"])]
    argv += ["--group2-storage-root", str(paths["storage_root"]), "--group2-retention-root", str(paths["retention_root"])]
    env = dict(os.environ)
    env.update(_EULA_ENV)
    existing = os.environ.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{root}:{existing}" if existing else str(root)
    env_subset = {**_EULA_ENV, "PYTHONPATH": env["PYTHONPATH"]}
    for name in _PASSTHROUGH_ENV:
        if name in os.environ:
            env_subset[name] = os.environ[name]
    print(f"launcher_argv pair_id={pair['pair_id']} arm={label} run_id={run_id} mode={mode} seed={seed} argv_len={len(argv)} cwd={root} out_dir={paths['out_dir']} storage_root={paths['storage_root']}", flush=True)
    return {
        "pair_id": pair["pair_id"],
        "arm": label,
        "run_id": run_id,
        "launch_mode": mode,
        "seed": seed,
        "argv": argv,
        "cwd": str(root),
        "env": env,
        "env_subset": env_subset,
        "interpreter": str(python),
        "paths": {key: str(value) for key, value in paths.items()},
    }


def write_argv(arm_root: Path, spec: dict) -> Path:
    """We record the exact argv, cwd and environment subset of a launch before it starts."""
    doc = {key: spec[key] for key in ("pair_id", "arm", "run_id", "launch_mode", "seed", "argv", "cwd", "env_subset", "interpreter", "paths")}
    doc["written_utc"] = _utc_now()
    path = _atomic_write_json(Path(arm_root) / ARGV_NAME, doc)
    print(f"write_argv path={path} bytes={path.stat().st_size} run_id={spec['run_id']} mode={spec['launch_mode']}", flush=True)
    return path


def supervision_knobs() -> dict:
    """We resolve the supervision knobs in one place so plans record them and runs use the same documented defaults."""
    values = {
        "skip_completed": knob_bool("R2P_SKIP_COMPLETED", True),
        "poll_s": knob_float("R2P_POLL_S", 10.0),
        "stall_window_s": knob_float("R2P_STALL_WINDOW_S", 900.0),
        "kill_grace_s": slurm.kill_grace_s(),
    }
    if values["poll_s"] <= 0 or values["stall_window_s"] <= 0:
        raise ValueError(f"R2P_POLL_S={values['poll_s']} and R2P_STALL_WINDOW_S={values['stall_window_s']} must both be positive")
    return values


def run_arm(plan: dict, pair: dict, arm, settings: dict) -> dict:
    """We launch one arm, watch its liveness on a stall window, verify its outputs and write the receipt; elapsed time alone never ends a run."""
    spec = launcher_argv(plan, pair, arm, settings)
    paths = {key: Path(value) for key, value in spec["paths"].items()}
    arm_root = pairs.refuse_forbidden_root(paths["arm_root"], "run_arm")
    label, run_id, pair_id = spec["arm"], spec["run_id"], spec["pair_id"]
    supervision = supervision_knobs()
    skip_completed = supervision["skip_completed"]
    previous = load_receipt(arm_root)
    if previous is not None and previous.get("accepted") is True and skip_completed:
        print(f"arm skip pair_id={pair_id} arm={label} run_id={run_id}: receipt {paths['receipt']} says accepted and R2P_SKIP_COMPLETED={skip_completed}", flush=True)
        return previous
    if paths["run_dir"].exists():
        previous_accepted = None if previous is None else previous.get("accepted")
        raise FileExistsError(f"run_arm refuses to launch into existing {paths['run_dir']}: the launcher opens its telemetry files exclusively (agent4.md, question set 1, section 4); move the stale run directory aside first, previous receipt accepted={previous_accepted}")
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise RuntimeError(f"run_arm refuses to launch pair_id={pair_id} arm={label} outside a Slurm job: SLURM_JOB_ID is unset and GPU access comes from the scheduler")
    poll_s, stall_window_s, kill_grace_s = supervision["poll_s"], supervision["stall_window_s"], supervision["kill_grace_s"]
    # the granted card is pinned by UUID before launch so the liveness probe samples that card and never an ordinal
    gpus = slurm.query_gpus()
    granted, granted_via = slurm.granted_gpu(gpus, os.environ.get("CUDA_VISIBLE_DEVICES"))
    gpu_uuid = granted["uuid"]
    _check_device_index(str(settings["device"]), len(gpus))
    print(f"arm device pair_id={pair_id} arm={label} gpu_uuid={gpu_uuid} via={granted_via} name={granted['name']!r} vram_mib={granted['memory_total_mib']} driver={granted['driver_version']} visible={len(gpus)} configured_device={settings['device']}", flush=True)
    arm_root.mkdir(parents=True, exist_ok=True)
    paths["retention_root"].mkdir(parents=True, exist_ok=True)
    write_argv(arm_root, spec)
    started = time.time()
    started_utc = _utc_now()
    print(f"arm start pair_id={pair_id} arm={label} run_id={run_id} mode={spec['launch_mode']} seed={spec['seed']} slurm_job_id={job_id} gpu_uuid={gpu_uuid} cwd={spec['cwd']} log={paths['launcher_log']} poll_s={poll_s} stall_window_s={stall_window_s} kill_grace_s={kill_grace_s}", flush=True)
    with open(paths["launcher_log"], "ab") as log:
        proc = subprocess.Popen(spec["argv"], cwd=spec["cwd"], env=spec["env"], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"arm launched pair_id={pair_id} arm={label} pid={proc.pid} argv_json={paths['argv_json']}", flush=True)
        termination = _supervise(proc, paths, started, poll_s, stall_window_s, kill_grace_s, pair_id, label, gpu_uuid, job_id)
    ended = time.time()
    ended_utc = _utc_now()
    exit_status = proc.returncode
    verdict = verify_arm(arm_root, settings)
    reasons = list(verdict["reasons"])
    if termination is not None:
        reasons.append(f"harness terminated the launcher after {termination['stall_s']:.0f} s without a log, status or image change (stall window {stall_window_s} s)")
    if exit_status != 0:
        reasons.append(f"launcher exit status {exit_status} is not 0; exit 0 would not have counted as success either (README section 2)")
    accepted = verdict["accepted"] and termination is None and exit_status == 0
    receipt = {
        "pair_id": pair_id,
        "arm": label,
        "run_id": run_id,
        "launch_mode": spec["launch_mode"],
        "seed": spec["seed"],
        "wall_s": round(ended - started, 3),
        "exit_status": exit_status,
        "started_utc": started_utc,
        "ended_utc": ended_utc,
        "accepted": accepted,
        "reasons": reasons,
        "paths": {**spec["paths"], **verdict["paths"]},
        "counts": verdict["counts"],
        "terminated": termination is not None,
        "termination": termination,
        "pid": proc.pid,
        "slurm_job_id": job_id,
        "gpu_uuid": gpu_uuid,
        "gpu_granted_via": granted_via,
        "poll_s": poll_s,
        "stall_window_s": stall_window_s,
        "kill_grace_s": kill_grace_s,
    }
    write_receipt(arm_root, receipt)
    print(f"arm finish pair_id={pair_id} arm={label} run_id={run_id} elapsed={receipt['wall_s']:.1f}s exit_status={exit_status} accepted={accepted} reasons={len(reasons)} saved_rows={verdict['counts']['saved_rows']} frame_pairs={verdict['counts']['frame_pairs']} receipt={paths['receipt']}", flush=True)
    return receipt


def verify_arm(arm_root: Path, settings: dict) -> dict:
    """We apply the acceptance list of README section 2 to one arm's outputs and return the verdict with every reason, path and count."""
    _check_settings(settings)
    root = Path(arm_root)
    run_id = arm_run_id(root)
    paths = arm_paths(root, run_id)
    episodes = int(settings["episodes"])
    max_steps = int(settings["max_steps"])
    capture_every = int(settings["capture_every"])
    save_mode = int(settings["save_mode"])
    width, height = int(settings["resolution_w"]), int(settings["resolution_h"])
    expected_rows = episodes * max_steps
    expected_pairs = episodes * len(archived_steps(max_steps, capture_every, save_mode))
    reasons: list[str] = []
    counts = {
        "expected_rows": expected_rows,
        "expected_episodes": episodes,
        "expected_frame_pairs": expected_pairs,
        "expected_resolution": [width, height],
        "status_state": None,
        "status_run_id": None,
        "saved_rows": None,
        "episode_rows": None,
        "frame_pairs": None,
        "png_checked": None,
    }
    print(f"verify_arm start arm_root={root} run_id={run_id} expected_rows={expected_rows} expected_episodes={episodes} expected_frame_pairs={expected_pairs} resolution={width}x{height}", flush=True)
    if expected_pairs < 1:
        reasons.append(f"configuration archives no frames: save_mode={save_mode} capture_every={capture_every} max_steps={max_steps} give {expected_pairs} expected pairs and the harness needs at least 1")
    if not paths["run_dir"].is_dir():
        reasons.append(f"run directory missing: {paths['run_dir']}")
    status = _read_json(paths["status_json"])
    if status is None:
        reasons.append(f"status.json missing or unreadable: {paths['status_json']}")
    else:
        counts["status_state"] = status.get("state")
        counts["status_run_id"] = status.get("run_id")
        counts["saved_rows"] = status.get("saved_rows")
        if status.get("state") != COMPLETED_STATE:
            reasons.append(f"status state detected {status.get('state')!r} expected {COMPLETED_STATE!r} (error={status.get('error')!r})")
        if status.get("saved_rows") != expected_rows:
            reasons.append(f"saved_rows detected {status.get('saved_rows')} expected {expected_rows} (episodes {episodes} x max_steps {max_steps})")
    if not paths["episodes_csv"].is_file():
        reasons.append(f"episodes.csv missing: {paths['episodes_csv']}")
    else:
        rows = _csv_data_rows(paths["episodes_csv"])
        counts["episode_rows"] = rows
        if rows is None:
            reasons.append(f"episodes.csv has no header row: {paths['episodes_csv']}")
        elif rows != episodes:
            reasons.append(f"episodes.csv rows detected {rows} expected {episodes}")
    if not paths["storage_root"].is_dir():
        reasons.append(f"capture storage root missing: {paths['storage_root']}")
    else:
        step_dirs = _step_dirs(paths["storage_root"])
        counts["frame_pairs"] = len(step_dirs)
        if len(step_dirs) != expected_pairs:
            reasons.append(f"frame pairs detected {len(step_dirs)} expected {expected_pairs} (episodes {episodes} x archived steps {len(archived_steps(max_steps, capture_every, save_mode))} at capture_every {capture_every} save_mode {save_mode})")
        checked = 0
        for step_dir in tqdm(step_dirs, desc=f"verify {run_id} frames", unit="pair"):
            for name in FRAME_FILES:
                target = step_dir / name
                if not target.is_file():
                    reasons.append(f"{step_dir.parent.name}/{step_dir.name} lacks {name}")
                    continue
                if name.endswith(".png"):
                    problem = _check_png(target, width, height)
                    if problem is None:
                        checked += 1
                    else:
                        reasons.append(problem)
                elif _read_json(target) is None:
                    reasons.append(f"{step_dir.parent.name}/{step_dir.name}/{name} is not readable JSON")
        counts["png_checked"] = checked
        paths["step_dirs"] = step_dirs
    accepted = not reasons
    print(f"verify_arm finish run_id={run_id} accepted={accepted} reasons={len(reasons)} status_state={counts['status_state']} saved_rows={counts['saved_rows']} episode_rows={counts['episode_rows']} frame_pairs={counts['frame_pairs']} png_checked={counts['png_checked']}", flush=True)
    for reason in reasons:
        print(f"verify_arm reason run_id={run_id} {reason}", flush=True)
    out_paths = {key: ([str(p) for p in value] if isinstance(value, list) else str(value)) for key, value in paths.items()}
    return {"accepted": accepted, "reasons": reasons, "paths": out_paths, "counts": counts, "run_id": run_id}


def write_receipt(arm_root: Path, receipt: dict) -> Path:
    """We write the arm receipt atomically beside the launcher log after checking it carries every contract key."""
    missing = [key for key in RECEIPT_REQUIRED if key not in receipt]
    if missing:
        raise ValueError(f"receipt lacks required keys {missing}; required {list(RECEIPT_REQUIRED)}")
    path = _atomic_write_json(Path(arm_root) / RECEIPT_NAME, receipt)
    print(f"write_receipt path={path} bytes={path.stat().st_size} run_id={receipt['run_id']} accepted={receipt['accepted']} reasons={len(receipt['reasons'])}", flush=True)
    return path


def load_receipt(arm_root: Path):
    """We read the arm receipt when one exists and return None with a printed note otherwise."""
    path = Path(arm_root) / RECEIPT_NAME
    if not path.is_file():
        print(f"load_receipt none at {path}", flush=True)
        return None
    with open(path, encoding="utf-8") as fh:
        receipt = json.load(fh)
    print(f"load_receipt path={path} run_id={receipt.get('run_id')} accepted={receipt.get('accepted')} ended_utc={receipt.get('ended_utc')}", flush=True)
    return receipt


def _supervise(proc: subprocess.Popen, paths: dict, started: float, poll_s: float, stall_window_s: float, kill_grace_s: float, pair_id: str, label: str, gpu_uuid=None, job_id=None):
    """We poll the launcher every poll, print progress, and after the stall window passes with no file change we probe liveness and terminate only a process the probe still finds alive."""
    while True:
        try:
            proc.wait(timeout=poll_s)
            exited = True
        except subprocess.TimeoutExpired:
            exited = False
        now = time.time()
        newest, newest_path = _newest_change(paths)
        last_change = max(started, newest) if newest is not None else started
        idle_s = max(0.0, now - last_change)
        status = _read_json(paths["status_json"])
        saved_rows = status.get("saved_rows") if status else None
        state = status.get("state") if status else None
        step_dirs = _step_dirs(paths["storage_root"])
        print(f"arm progress pair_id={pair_id} arm={label} pid={proc.pid} elapsed={now - started:.0f}s state={state} saved_rows={saved_rows} step_dirs={len(step_dirs)} idle_s={idle_s:.0f} newest={newest_path}", flush=True)
        if exited:
            print(f"arm exited pair_id={pair_id} arm={label} pid={proc.pid} exit_status={proc.returncode} elapsed={now - started:.0f}s", flush=True)
            return None
        if idle_s > stall_window_s:
            probe = _liveness_probe(proc, paths, now, gpu_uuid, job_id)
            gpu = probe["gpu"] or {}
            scheduler = probe["scheduler"] or {}
            verdict = "stalled" if probe["alive"] else "exited"
            print(f"arm liveness pair_id={pair_id} arm={label} pid={proc.pid} idle_s={idle_s:.0f} stall_window_s={stall_window_s} alive={probe['alive']} process_state={probe['process_state']} tree_pids={[entry['pid'] for entry in probe['process_tree']]} tree_states={[entry['state'] for entry in probe['process_tree']]} tree_cpu_s={probe['tree_cpu_s']} tree_gpu_mib={probe['tree_gpu_mib']} device_util_pct={gpu.get('util_pct')} device_memory_used_mib={gpu.get('memory_used_mib')} gpu_error={gpu.get('error')} scheduler_state={scheduler.get('state')} scheduler_detail={scheduler.get('detail')} log_bytes={probe['log_bytes']} status_age_s={probe['status_age_s']} newest_image_age_s={probe['newest_image_age_s']} verdict={verdict}", flush=True)
            if not probe["alive"]:
                proc.wait()
                print(f"arm exited pair_id={pair_id} arm={label} pid={proc.pid} exit_status={proc.returncode} elapsed={now - started:.0f}s found gone by the liveness probe after idle_s={idle_s:.0f}", flush=True)
                return None
            signals = _terminate(proc, kill_grace_s, pair_id, label)
            return {"stall_s": idle_s, "probe": probe, "signals": signals, "exit_status": proc.returncode}


def _liveness_probe(proc: subprocess.Popen, paths: dict, now: float, gpu_uuid=None, job_id=None) -> dict:
    """We gather the launcher's process tree with states and CPU seconds, the pinned card's compute-apps and device rows, the scheduler job state, the log size, the status.json age and the newest image age before any termination."""
    tree = _process_tree(proc.pid)
    tree_pids = {entry["pid"] for entry in tree}
    gpu = slurm.gpu_probe(gpu_uuid) if gpu_uuid else None
    tree_gpu_mib = None
    if gpu is not None and gpu["compute_apps"] is not None:
        tree_gpu_mib = sum(row["used_mib"] for row in gpu["compute_apps"] if row["pid"] in tree_pids)
    scheduler = slurm.scheduler_job_state(job_id) if job_id else None
    log_bytes = paths["launcher_log"].stat().st_size if paths["launcher_log"].exists() else None
    status_age = round(now - paths["status_json"].stat().st_mtime, 1) if paths["status_json"].exists() else None
    newest_image = None
    if paths["storage_root"].is_dir():
        for dirpath, _dirnames, filenames in os.walk(paths["storage_root"]):
            for name in filenames:
                if name.endswith(".png"):
                    mtime = os.path.getmtime(os.path.join(dirpath, name))
                    newest_image = mtime if newest_image is None or mtime > newest_image else newest_image
    root_entry = tree[0] if tree and tree[0]["pid"] == proc.pid else None
    return {
        "pid": proc.pid,
        "alive": proc.poll() is None,
        "process_state": None if root_entry is None else root_entry["state"],
        "process_tree": tree,
        "tree_cpu_s": round(sum(entry["cpu_s"] for entry in tree), 2) if tree else None,
        "gpu": gpu,
        "tree_gpu_mib": tree_gpu_mib,
        "scheduler": scheduler,
        "log_bytes": log_bytes,
        "status_age_s": status_age,
        "newest_image_age_s": None if newest_image is None else round(now - newest_image, 1),
        "probed_utc": _utc_now(),
    }


def _process_tree(root_pid: int) -> list[dict]:
    """We list the root process and every descendant from /proc with pid, parent, state and CPU seconds, root first."""
    clock = os.sysconf("SC_CLK_TCK")
    entries: dict[int, dict] = {}
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            text = stat_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        # the command name sits in parentheses and may hold spaces, so the fixed fields start after the last closing parenthesis
        head, _sep, tail = text.rpartition(")")
        fields = tail.split()
        if not head or len(fields) < 13:
            continue
        pid = int(head.split(" ", 1)[0])
        entries[pid] = {"pid": pid, "ppid": int(fields[1]), "state": fields[0], "cpu_s": round((int(fields[11]) + int(fields[12])) / clock, 2)}
    found = []
    pending = [root_pid]
    while pending:
        pid = pending.pop(0)
        entry = entries.get(pid)
        if entry is None:
            continue
        found.append(entry)
        pending.extend(sorted(child for child, candidate in entries.items() if candidate["ppid"] == pid))
    return found


def _terminate(proc: subprocess.Popen, kill_grace_s: float, pair_id: str, label: str) -> list[str]:
    """We send SIGTERM to the launcher's process group, wait the grace knob, then SIGKILL whatever remains."""
    sent = []
    if proc.poll() is None:
        _signal_group(proc, signal.SIGTERM)
        sent.append("SIGTERM")
        print(f"arm terminate pair_id={pair_id} arm={label} pid={proc.pid} signal=SIGTERM grace_s={kill_grace_s}", flush=True)
        try:
            proc.wait(timeout=kill_grace_s)
        except subprocess.TimeoutExpired:
            _signal_group(proc, signal.SIGKILL)
            sent.append("SIGKILL")
            print(f"arm terminate pair_id={pair_id} arm={label} pid={proc.pid} signal=SIGKILL after grace_s={kill_grace_s}", flush=True)
            proc.wait()
    print(f"arm terminated pair_id={pair_id} arm={label} pid={proc.pid} exit_status={proc.returncode} signals={sent}", flush=True)
    return sent


def _signal_group(proc: subprocess.Popen, sig: signal.Signals) -> None:
    """We signal the whole session the launcher started, tolerating a group that already exited."""
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def _newest_change(paths: dict):
    """We return the newest mtime and its path among the launcher log, status.json and every file under the storage root."""
    newest, newest_path = None, None
    candidates = [paths["launcher_log"], paths["status_json"]]
    if paths["storage_root"].is_dir():
        for dirpath, _dirnames, filenames in os.walk(paths["storage_root"]):
            candidates.extend(Path(dirpath) / name for name in filenames)
    for candidate in candidates:
        try:
            mtime = candidate.stat().st_mtime
        except FileNotFoundError:
            continue
        if newest is None or mtime > newest:
            newest, newest_path = mtime, str(candidate)
    return newest, newest_path


def _step_dirs(storage_root: Path) -> list[Path]:
    """We list every episode_*/step_* archive folder under the storage root, covering the flat and the mode_N layouts."""
    found = []
    if not Path(storage_root).is_dir():
        return found
    for dirpath, dirnames, _filenames in os.walk(storage_root):
        if os.path.basename(dirpath).startswith(EPISODE_PREFIX):
            found.extend(Path(dirpath) / name for name in dirnames if name.startswith(STEP_PREFIX))
    return sorted(found)


def _check_png(path: Path, width: int, height: int):
    """We decode one PNG fully with PIL and return None when it opens at the configured resolution, else the reason."""
    label = f"{path.parent.parent.name}/{path.parent.name}/{path.name}"
    try:
        with Image.open(path) as image:
            size = image.size
            image.load()
    except Exception as exc:
        return f"{label} does not decode: {type(exc).__name__}: {exc}"
    if size != (width, height):
        return f"{label} size detected {size[0]}x{size[1]} expected {width}x{height}"
    return None


def _csv_data_rows(path: Path):
    """We count the data rows of a CSV with the csv module, returning None when the file has no header."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        if next(reader, None) is None:
            return None
        return sum(1 for _ in reader)


def _read_json(path: Path):
    """We read a JSON file, returning None when it is absent or not yet complete on disk."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _check_pair_in_plan(plan: dict, pair: dict, settings: dict) -> None:
    """We refuse a pair the plan does not list verbatim, settings that differ from the plan's, and a pair whose id, seeds, launcher seed, run ids or arm roots no longer derive from the plan, because an altered pair would run under a label it does not derive from."""
    known = {entry["pair_id"]: entry for entry in plan["pairs"]}
    if pair["pair_id"] not in known:
        raise ValueError(f"pair {pair['pair_id']} is not in plan {plan.get('attempt_id')!r}; plan pairs {sorted(known)}")
    planned = plan["settings"]
    differing = sorted(key for key in set(settings) | set(planned) if settings.get(key) != planned.get(key))
    if differing:
        detected = {key: settings.get(key) for key in differing}
        configured = {key: planned.get(key) for key in differing}
        raise ValueError(f"settings differ from the plan on {differing}: detected {detected} plan {configured}; the pair ids derive from the plan settings so the run would be mislabeled")
    entry = known[pair["pair_id"]]
    altered = sorted(key for key in set(pair) | set(entry) if pair.get(key) != entry.get(key))
    if altered:
        detected = {key: pair.get(key) for key in altered}
        configured = {key: entry.get(key) for key in altered}
        raise ValueError(f"pair {pair['pair_id']} differs from the plan entry on {altered}: detected {detected} plan {configured}; run the pair as planned or plan again")
    digest = streams.scenario_digest(planned)
    if plan["scenario_digest"] != digest:
        raise ValueError(f"plan {plan.get('attempt_id')!r} records scenario_digest {plan['scenario_digest']} but its settings digest to {digest}")
    expected_pid = streams.pair_id(digest, plan["policy"]["policy_id"], pair["pair_index"])
    if expected_pid != pair["pair_id"]:
        raise ValueError(f"pair_index {pair['pair_index']} of policy {plan['policy']['policy_id']!r} derives pair_id {expected_pid}, detected {pair['pair_id']}")
    seeds = streams.substream_seeds(plan["project_seed"], pair["pair_id"])
    if pair["seeds"] != seeds:
        raise ValueError(f"pair {pair['pair_id']} records seeds {pair['seeds']} but project_seed {plan['project_seed']} derives {seeds}")
    if pair["launcher_seed"] != seeds["initial_conditions"]:
        raise ValueError(f"pair {pair['pair_id']} records launcher_seed {pair['launcher_seed']} but its initial_conditions seed derives {seeds['initial_conditions']}")
    for arm_entry in pair["arms"]:
        expected_run_id = f"{pair['pair_id']}_{arm_entry['arm']}"
        expected_root = pairs.arm_root_for(Path(plan["attempt_root"]), pair["pair_id"], arm_entry["arm"])
        if arm_entry["run_id"] != expected_run_id or arm_entry["arm_root"] != expected_root:
            raise ValueError(f"arm {arm_entry['arm']} of pair {pair['pair_id']} records run_id {arm_entry['run_id']!r} arm_root {arm_entry['arm_root']!r} but the plan derives {expected_run_id!r} {expected_root!r}")


def _arm_entry(pair: dict, arm) -> dict:
    """We resolve ARM, given as a label or as a plan arm entry, to the pair's arm entry."""
    label = arm["arm"] if isinstance(arm, dict) else arm
    for entry in pair["arms"]:
        if entry["arm"] == label:
            return entry
    raise ValueError(f"pair {pair['pair_id']} has no arm {label!r}; arms {[entry['arm'] for entry in pair['arms']]}")


def _check_settings(settings: dict) -> dict:
    """We refuse a settings dict that lacks any scenario key of README section 3."""
    if not isinstance(settings, dict):
        raise ValueError(f"settings must be a dict, detected {type(settings).__name__}")
    missing = [key for key in SETTINGS_KEYS if key not in settings]
    if missing:
        raise ValueError(f"settings lack {missing}; required {list(SETTINGS_KEYS)}")
    episodes, keep = int(settings["episodes"]), int(settings["keep_episodes"])
    # group2_storage.py:243-280 evicts archives down to keep_episodes when each new episode begins, so a run with more episodes than it keeps destroys its first episodes' frame pairs before verification
    if episodes > keep:
        raise ValueError(f"settings episodes={episodes} exceed keep_episodes={keep}: the base code retention keeps only the newest keep_episodes episode archives per arm run (group2_storage.py:243-280), so the launcher would delete the first {episodes - keep} episode(s) of frame pairs before verify_arm could count the {episodes} x archived steps it requires; raise R2P_KEEP_EPISODES (accepted {pairs.KEEP_EPISODES_ACCEPTED}) or plan more pairs with fewer episodes each")
    return settings


def _check_device_index(device: str, visible: int) -> None:
    """We refuse a cuda:N device whose ordinal is outside the devices the allocation exposes, so a wrong knob fails before Kit starts."""
    if not device.startswith("cuda:"):
        return
    ordinal_text = device.split(":", 1)[1]
    if not ordinal_text.isdigit():
        raise ValueError(f"R2P_DEVICE={device!r} is not cuda:<ordinal>")
    if int(ordinal_text) >= visible:
        raise ValueError(f"R2P_DEVICE={device!r} names ordinal {ordinal_text} but the allocation exposes {visible} device(s), ordinals 0..{visible - 1}")


def _atomic_write_json(path: Path, obj) -> Path:
    """We write JSON through a temporary file and os.replace, never under a forbidden tree."""
    target = pairs.refuse_forbidden_root(Path(path), "arms write")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, sort_keys=False, default=str)
            fh.write("\n")
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def _utc_now() -> str:
    """We stamp UTC in the same form the plan uses."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
