"""Run a program inside the pinned Isaac Sim container as a job step of the allocation this process already holds.

Nothing here submits work. A job step created with --overlap --jobid consumes no additional slices, so the
allocation JupyterHub granted is the only allocation involved.
"""

from __future__ import annotations

import contextlib
import getpass
import os
import queue
import re
import shlex
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from dtlib import threads

# Flags that would ask the scheduler for resources instead of using the ones already granted.
FORBIDDEN_FLAGS = ("-p", "--partition", "--gres", "--qos", "--time", "-t", "--nodes", "-N", "--exclusive")

# the pinned Isaac Sim image; a gate run points DT_CONTAINER_IMAGE at a candidate without editing source (D-213, D-296)
DEFAULT_IMAGE = Path(os.environ.get("DT_CONTAINER_IMAGE", "/data/shared/containers/isaac-sim-6.1.0.sqsh"))

# The image ships no bare `python`: the interpreter that carries the Kit runtime environment is this launcher.
PYTHON = os.environ.get("DT_CONTAINER_PYTHON", "/isaac-sim/python.sh")
# The image carries none of the host data trees, so a program sees its inputs only where they are bound.
MOUNT_ROOTS = tuple(Path(part) for part in os.environ.get("DT_CONTAINER_MOUNTS", "/data").split(",") if part)
# Kit compiles shaders into this path and cannot start the ray tracer when it is read-only, so a host directory
# is bound over it and stays warm between runs.
KIT_CACHE_MOUNT = Path(os.environ.get("DT_KIT_CACHE_MOUNT", "/isaac-sim/kit/cache"))
OV_CACHE_ROOT = Path(os.environ.get("DT_OV_CACHE_ROOT", f"/data/shared/ov-cache/kit-6.0/{getpass.getuser()}"))
# Denoiser weights live on the host only. A bind of a missing source does not fail, it renders black.
OPTIX_WEIGHTS = Path(os.environ.get("DT_OPTIX_WEIGHTS", "/usr/share/nvidia/nvoptix.bin"))
# Kit's check_eula() reads OMNI_KIT_ACCEPT_EULA or /isaac-sim/kit/EULA_ACCEPTED; consent is assigned as NAME=VALUE so slurmd does not import an empty job environment.
CONSENT_ENV_NAMES = ("ACCEPT_EULA", "PRIVACY_CONSENT", "OMNI_KIT_ACCEPT_EULA")
PASSTHROUGH_ENV_NAMES = (
    "PYTHONPATH",
    "DT_KIT_CONTRACT",
    "DT_KIT_PROFILER_BACKEND",
    "DT_KIT_WARMUP_STEPS",
    "DT_KIT_WARMUP_MAX_STEPS",
    "DT_NVTX_LIBRARY",
    "DT_RENDER_BASELINE_WARMUP_MAX_FRAMES",
)
CONTAINER_ENV_NAMES = (*CONSENT_ENV_NAMES, *PASSTHROUGH_ENV_NAMES)
HOST_ENV_TO_DROP = ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "VIRTUAL_ENV", "LD_LIBRARY_PATH", "MPLBACKEND", "MPLCONFIGDIR")
# A profiled step writes its whole environment into the .nsys-rep, and no container program reads a personal credential.
CREDENTIAL_ENV_PATTERN = re.compile(os.environ.get("DT_CONTAINER_CREDENTIAL_ENV_PATTERN", r"TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|ACCESS_KEY|PRIVATE_KEY|CREDENTIAL|SSH_AUTH_SOCK"), re.IGNORECASE)
EULA_ACCEPTED_CONTAINER = Path(os.environ.get("DT_EULA_ACCEPTED_MOUNT", "/isaac-sim/kit/EULA_ACCEPTED"))
ACCEPTED_TOKENS = frozenset({"y", "yes", "1"})

# Nsight Systems ships on the host only; a profiled step bind-mounts this root and runs its target binary in-container,
# because wrapping the host srun client would profile the client, not the task slurmd spawns.
NSYS_HOST_ROOT = Path(os.environ.get("DT_NSYS_HOST_ROOT", "/usr/local/cuda-13.0/nsight-systems-2025.3.2"))
NSYS_TARGET_BIN = os.environ.get("DT_NSYS_TARGET_BIN", "target-linux-x64/nsys")
NSYS_TRACE = os.environ.get("DT_NSYS_TRACE", "cuda,nvtx,osrt")
# empty keeps nsys's own aggregation; "individual" resolves each Vulkan workload, which the pass census reads
NSYS_VULKAN_WORKLOAD = os.environ.get("DT_NSYS_VULKAN_WORKLOAD", "")
NSYS_SAMPLE = os.environ.get("DT_NSYS_SAMPLE", "none")
# Kit daemonises omni.telemetry.transmitter, which outlives the workload; waiting on all reparented children hangs nsys finalisation indefinitely.
NSYS_WAIT = os.environ.get("DT_NSYS_WAIT", "primary")
NSYS_TRACE_FORK = os.environ.get("DT_NSYS_TRACE_FORK_BEFORE_EXEC", "true")  # Kit runs in a forked, never-exec'd child under the close supervisor, which nsys skips unless this is true

# A fatal renderer line wedges Kit without exiting (job 3514: "[Fatal] [omni.rtx] Out of resource descriptors!" then
# an indefinite hang-detector loop), so the stream watchdog kills the step at the first match instead of waiting out
# the full timeout, and retries the attempt in case the fault was a transient driver state on the shared device.
FATAL_PATTERN = os.environ.get("DT_CONTAINER_FATAL_PATTERN", r"\[Fatal\]")
FATAL_RETRIES = int(os.environ.get("DT_CONTAINER_FATAL_RETRIES", "1"))
# Silence stall window: Kit startup measured 34 to 110 s and a quiet render stretch a few minutes, so 900 s
# is generous headroom while leaving room for one in-wrapper retry under the pipeline's own stage stall window.
STALL_S = float(os.environ.get("DT_CONTAINER_STALL_S", "900"))
# Lines a wedged Kit keeps writing on its own are logged but are not progress: job 26581 hung 26 min in the replicator step while its dialog fallback and hub reconnects kept the log growing (D-apmc5-727).
NOISE_PATTERN = os.environ.get("DT_CONTAINER_NOISE_PATTERN", r"zenity: not found|OmniHub: .*Hub encountered error")

# Container programs import each other as programs.<name>. The source root reaches the child through
# PYTHONPATH so no program has to mutate sys.path to find its own siblings.
SOURCE_ROOT = Path(__file__).resolve().parent.parent


class ContainerError(RuntimeError):
    """Raised when a container step fails, times out, or would request new resources."""


def without_credentials(environ: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """Return the environment without credential-bearing names, and the names dropped."""
    dropped = sorted(name for name in environ if name not in CONTAINER_ENV_NAMES and CREDENTIAL_ENV_PATTERN.search(name))
    return {name: value for name, value in environ.items() if name not in dropped}, dropped


@dataclass(frozen=True)
class StepResult:
    """The outcome of one container step."""

    returncode: int
    elapsed_s: float
    log_path: Path
    tail: tuple[str, ...]
    command: str
    mode: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def kit_cache_dir(name: str) -> Path:
    """Return the warm Kit shader cache for one program, isolated by name so two steps never cold-compile into one."""
    path = OV_CACHE_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _accepted(name: str, default: str = "Y") -> str:
    """Return Y when the named consent variable is a yes-token, otherwise fail rather than prompt inside the container."""
    raw = os.environ.get(name, default) or default
    if raw.lower() not in ACCEPTED_TOKENS:
        raise ContainerError(f"{name}={raw!r} is not a yes-token; Kit's check_eula prompts on stdin and hangs when the parent is a notebook")
    return "Y"


def _write_atomic(path: Path, text: str) -> None:
    """Replace a file atomically through a temporary name of this process and thread, so concurrent launches writing the same content never remove each other's temporary file."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def eula_accepted_file() -> Path:
    """Return the persisted Kit EULA marker that is bound over the image path check_eula reads."""
    path = Path(os.environ.get("DT_EULA_ACCEPTED_HOST", str(OV_CACHE_ROOT / "EULA_ACCEPTED")))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text(encoding="utf-8").strip().lower() not in ACCEPTED_TOKENS:
        _write_atomic(path, "yes\n")
    return path


def omniverse_home(name: str = "") -> Path:
    """Return a persisted per-program HOME so concurrent Kit workers never share mutable state."""
    root = Path(os.environ.get("DT_OMNIVERSE_HOME", str(OV_CACHE_ROOT / "omniverse-home")))
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    path = root / safe_name if safe_name else root
    config = path / ".nvidia-omniverse" / "config"
    config.mkdir(parents=True, exist_ok=True)
    privacy = config / "privacy.toml"
    if not privacy.is_file():
        _write_atomic(privacy, "[privacy]\nusage = false\nperformance = false\npersonalization = false\n")
    return path


def container_env_flag(home_name: str = "") -> str:
    """Build --container-env with consent assigned as NAME=VALUE and the remaining names imported from the child."""
    assigned = [f"{name}={_accepted(name)}" for name in CONSENT_ENV_NAMES]
    assigned.append(f"HOME={omniverse_home(home_name)}")
    assigned.extend(PASSTHROUGH_ENV_NAMES)
    return "--container-env=" + ",".join(assigned)


def default_mounts(cache_name: str) -> tuple[tuple[Path, Path], ...]:
    """Bind the host trees, the writable Kit cache, the denoiser weights and the persisted EULA marker a contained render needs."""
    if not OPTIX_WEIGHTS.exists():
        raise ContainerError(f"denoiser weights absent at {OPTIX_WEIGHTS}; the path tracer renders black without them rather than failing")
    mounts = [(root, root) for root in MOUNT_ROOTS if root.exists()]
    mounts.append((kit_cache_dir(cache_name), KIT_CACHE_MOUNT))
    mounts.append((OPTIX_WEIGHTS, OPTIX_WEIGHTS))
    mounts.append((eula_accepted_file(), EULA_ACCEPTED_CONTAINER))
    return tuple(mounts)


def consumer_mounts(roots: tuple[Path, ...], cache_name: str) -> tuple[tuple[Path, Path], ...]:
    """The default step mounts with the host data trees narrowed to the given roots, so a step sees only what a consuming group's step can read."""
    missing = [str(root) for root in roots if not root.exists()]
    if missing:
        raise ContainerError(f"consumer mount roots absent: {missing}")
    narrowed = tuple((root, root) for root in roots)
    return narrowed + tuple(pair for pair in default_mounts(cache_name) if pair[0] not in MOUNT_ROOTS)


def _with_eula_mount(mounts: tuple[tuple[Path, Path], ...]) -> tuple[tuple[Path, Path], ...]:
    """Keep the persisted EULA marker bound even when a caller supplies its own mount list."""
    if any(dst == EULA_ACCEPTED_CONTAINER for _, dst in mounts):
        return mounts
    return (*mounts, (eula_accepted_file(), EULA_ACCEPTED_CONTAINER))


def _assert_no_resource_flags(extra: list[str]) -> None:
    for flag in extra:
        bare = flag.split("=", 1)[0]
        if bare in FORBIDDEN_FLAGS:
            raise ContainerError(f"{bare} would request resources on top of the granted allocation; container steps inherit the allocation instead")


def nsys_command(argv: list[str], report_base: Path, *, trace: str | None = None, vulkan_workload: str | None = None) -> tuple[list[str], tuple[Path, Path]]:
    """Wrap a container argv with an in-container nsys profile that writes report_base.nsys-rep; returns the argv and the bind mount it needs."""
    binary = NSYS_HOST_ROOT / NSYS_TARGET_BIN
    if not binary.exists():
        raise ContainerError(f"nsys target binary absent at {binary}; set DT_NSYS_HOST_ROOT to the host Nsight Systems installation root")
    report_base.parent.mkdir(parents=True, exist_ok=True)
    workload = NSYS_VULKAN_WORKLOAD if vulkan_workload is None else vulkan_workload
    wrapped = [str(binary), "profile", f"--output={report_base}", "--force-overwrite=true", f"--trace={trace or NSYS_TRACE}", f"--sample={NSYS_SAMPLE}", "--cpuctxsw=none", f"--wait={NSYS_WAIT}", f"--trace-fork-before-exec={NSYS_TRACE_FORK}"]
    if workload:
        wrapped.append(f"--vulkan-gpu-workload={workload}")
    return [*wrapped, *argv], (NSYS_HOST_ROOT, NSYS_HOST_ROOT)


def build_step_command(
    argv: list[str],
    *,
    job_id: str,
    image: Path = DEFAULT_IMAGE,
    mounts: tuple[tuple[Path, Path], ...] = (),
    workdir: Path | None = None,
    extra_srun: list[str] | None = None,
    cache_name: str = "default",
) -> list[str]:
    """Build the in-allocation srun job-step command for a container program."""
    extra = list(extra_srun or [])
    _assert_no_resource_flags(extra)
    if not job_id:
        raise ContainerError("no SLURM_JOB_ID in the environment: start the notebook from a JupyterHub batch profile so a step has a parent allocation")
    if not image.exists():
        raise ContainerError(f"container image absent: {image}")

    # Writable, because Kit derives its shader database and its user config inside the image and a read-only
    # root fails the ray tracer at startup rather than at use.
    command = ["srun", "--overlap", f"--jobid={job_id}", f"--container-image={image}", "--no-container-entrypoint", "--container-writable"]
    resolved_mounts = _with_eula_mount(tuple(mounts) or default_mounts(cache_name))
    if resolved_mounts:
        joined = ",".join(f"{src}:{dst}" for src, dst in resolved_mounts)
        command.append(f"--container-mounts={joined}")
    command.append(container_env_flag(cache_name))
    if workdir is not None:
        command.append(f"--container-workdir={workdir}")
    command.extend(extra)
    command.append("--")
    command.extend(argv)
    return command


def run_step(
    argv: list[str],
    *,
    log_path: Path,
    job_id: str | None = None,
    image: Path = DEFAULT_IMAGE,
    mounts: tuple[tuple[Path, Path], ...] = (),
    workdir: Path | None = None,
    timeout_s: float = 3600.0,
    tail_lines: int = 200,
    heartbeat_s: float = 30.0,
    env: dict[str, str] | None = None,
    check: bool = True,
    cache_name: str = "default",
    nsys_report: Path | None = None,
    nsys_trace: str | None = None,
    nsys_vulkan_workload: str | None = None,
    fatal_retries: int | None = None,
) -> StepResult:
    """Run a container program as a job step, streaming to a log with a bounded tail; a step ends on its own, on a fatal line, or when its output stops for the stall window, never for elapsed time alone."""
    resolved_job = os.environ.get("SLURM_JOB_ID", "") if job_id is None else job_id
    resolved_mounts = _with_eula_mount(tuple(mounts) or default_mounts(cache_name))
    if nsys_report is not None:
        argv, nsys_mount = nsys_command(argv, nsys_report, trace=nsys_trace, vulkan_workload=nsys_vulkan_workload)
        resolved_mounts = (*resolved_mounts, nsys_mount)
        print(f"[CONTAINER nsys] report_base={nsys_report} trace={nsys_trace or NSYS_TRACE} vulkan_workload={nsys_vulkan_workload if nsys_vulkan_workload is not None else NSYS_VULKAN_WORKLOAD or 'default'} sample={NSYS_SAMPLE} wait={NSYS_WAIT} trace_fork_before_exec={NSYS_TRACE_FORK} binary={NSYS_HOST_ROOT / NSYS_TARGET_BIN}", flush=True)
    command = build_step_command(argv, job_id=resolved_job, image=image, mounts=resolved_mounts, workdir=workdir, cache_name=cache_name)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    child_env = dict(os.environ)
    # The host interpreter's environment reaches the container and breaks the Kit one, so it is dropped and
    # the search path is set to the mounted source root alone.
    for name in HOST_ENV_TO_DROP:
        child_env.pop(name, None)
    child_env["PYTHONPATH"] = str(SOURCE_ROOT)
    if env:
        child_env.update(env)
    for name in CONSENT_ENV_NAMES:
        child_env[name] = _accepted(name)
    child_env, dropped = without_credentials(child_env)
    print(f"[CONTAINER env] credential names withheld={len(dropped)} names={','.join(dropped) or 'none'}", flush=True)
    container_home = omniverse_home(cache_name)

    printable = shlex.join(command)
    fatal_rx = re.compile(FATAL_PATTERN) if FATAL_PATTERN else None
    noise_rx = re.compile(NOISE_PATTERN) if NOISE_PATTERN else None
    attempts = 1 + max(0, FATAL_RETRIES if fatal_retries is None else fatal_retries)
    print(f"[CONTAINER cmd] {printable}", flush=True)
    print(f"[CONTAINER consent] OMNI_KIT_ACCEPT_EULA={child_env['OMNI_KIT_ACCEPT_EULA']} ACCEPT_EULA={child_env['ACCEPT_EULA']} PRIVACY_CONSENT={child_env['PRIVACY_CONSENT']} container_home={container_home} host_home={child_env.get('HOME', 'absent')} enroot_data={child_env.get('ENROOT_DATA_PATH', 'configured_default')} eula_file={eula_accepted_file()}", flush=True)

    for attempt in range(1, attempts + 1):
        print(f"[CONTAINER start] mode=job_step job_id={resolved_job} image={image.name} timeout_s={timeout_s:,.0f} attempt={attempt}/{attempts} log={log_path}", flush=True)

        tail: deque[str] = deque(maxlen=tail_lines)
        fatal_line: str | None = None
        started = time.perf_counter()
        last_beat = started

        # Line-buffered so a live step can be tailed from the host while it runs. A reader thread feeds the
        # poll loop so the heartbeat and the silence stall window fire on wall clock even when the container
        # writes nothing, because a blocked pipe read cannot tell a quiet render from a hung startup.
        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=child_env,
                start_new_session=True,
            )
            assert process.stdout is not None
            lines: queue.Queue[str | None] = queue.Queue()
            threads.spawn(_pump_stdout, process.stdout, lines, name="step-stdout")
            last_output = time.perf_counter()
            overtime = False
            try:
                eof = False
                while not eof:
                    try:
                        line = lines.get(timeout=1.0)
                    except queue.Empty:
                        line = ""
                    if line is None:
                        eof = True
                    elif line:
                        log.write(line)
                        tail.append(line.rstrip("\n"))
                        if noise_rx is None or not noise_rx.search(line):
                            last_output = time.perf_counter()
                        if fatal_rx is not None and fatal_line is None and fatal_rx.search(line):
                            fatal_line = line.strip()
                            print(f"[CONTAINER fatal] pattern={FATAL_PATTERN!r} line={fatal_line}", flush=True)
                            _terminate(process)
                            break
                    now = time.perf_counter()
                    if now - last_beat >= heartbeat_s:
                        last_beat = now
                        print(f"[CONTAINER step] elapsed_s={now - started:,.0f} log_lines={sum(1 for _ in tail) if len(tail) < tail_lines else f'>{tail_lines}'} silent_s={now - last_output:,.0f}", flush=True)
                    if now - last_output > STALL_S:
                        fatal_line = f"container silent for {now - last_output:,.0f}s against the {STALL_S:,.0f}s window"
                        print(f"[CONTAINER stall] {fatal_line}; probe state={_process_state(process.pid)} log_bytes={log.tell()} elapsed_s={now - started:,.0f}; terminating for retry", flush=True)
                        _terminate(process)
                        break
                    # timeout_s is the expected duration, not a kill: a step still writing its log past it is live, and only the stall window above ends it
                    if now - started > timeout_s and not overtime:
                        overtime = True
                        print(f"[CONTAINER overtime] elapsed_s={now - started:,.0f} past the expected timeout_s={timeout_s:,.0f} with output {now - last_output:,.0f}s ago; the {STALL_S:,.0f}s stall window still governs", flush=True)
                process.wait(timeout=max(1.0, STALL_S))
            except subprocess.TimeoutExpired as exc:
                _terminate(process)
                raise ContainerError(f"container step closed its output but did not exit within the {STALL_S:,.0f}s stall window: log={log_path}") from exc
            finally:
                if process.stdout is not None:
                    process.stdout.close()

        elapsed = time.perf_counter() - started
        if fatal_line is not None and attempt < attempts:
            evidence = log_path.with_name(f"{log_path.name}.fatal{attempt}")
            log_path.replace(evidence)
            print(f"[CONTAINER retry] attempt={attempt + 1}/{attempts} after fatal output; elapsed_s={elapsed:,.1f} evidence={evidence}", flush=True)
            continue
        break

    result = StepResult(
        returncode=process.returncode,
        elapsed_s=elapsed,
        log_path=log_path,
        tail=tuple(tail),
        command=printable,
        mode="job_step",
    )
    status = "MEASURED" if result.ok else "FAILED"
    print(f"[CONTAINER done] status={status} returncode={result.returncode} elapsed_s={elapsed:,.1f} log={log_path}", flush=True)

    if check and not result.ok:
        for line in list(tail)[-20:]:
            print(f"[CONTAINER log] {line}", flush=True)
        detail = f" fatal={fatal_line}" if fatal_line else ""
        raise ContainerError(f"container step failed: returncode={result.returncode}{detail} log={log_path}")
    return result


def _pump_stdout(stream, sink: queue.Queue) -> None:
    """Feed container stdout lines to the poll loop, closing with a None sentinel."""
    for line in stream:
        sink.put(line)
    sink.put(None)


def _process_state(pid: int) -> str:
    """The kernel's view of one process, for the liveness probe line."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ")[1].split()[0]
    except (OSError, IndexError):
        return "gone"


def _terminate(process: subprocess.Popen) -> None:
    """Terminate the whole process group so a hung step leaves nothing behind."""
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        process.wait(timeout=30)
    except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
