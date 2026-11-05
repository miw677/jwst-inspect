"""Run a program inside the pinned Isaac Sim container as a job step of the allocation this process already holds.

Nothing here submits work. A job step created with --overlap --jobid consumes no additional slices, so the
allocation JupyterHub granted is the only allocation involved.
"""

from __future__ import annotations

import contextlib
import getpass
import os
import re
import shlex
import signal
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

# Flags that would ask the scheduler for resources instead of using the ones already granted.
FORBIDDEN_FLAGS = ("-p", "--partition", "--gres", "--qos", "--time", "-t", "--nodes", "-N", "--exclusive")

DEFAULT_IMAGE = Path("/data/shared/containers/isaac-sim-6.0.1.sqsh")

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
PASSTHROUGH_ENV_NAMES = ("PYTHONPATH", "DT_KIT_CONTRACT", "DT_KIT_PROFILER_BACKEND", "DT_NVTX_LIBRARY")
CONTAINER_ENV_NAMES = (*CONSENT_ENV_NAMES, *PASSTHROUGH_ENV_NAMES)
HOST_ENV_TO_DROP = ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "VIRTUAL_ENV", "LD_LIBRARY_PATH", "MPLBACKEND", "MPLCONFIGDIR")
EULA_ACCEPTED_CONTAINER = Path(os.environ.get("DT_EULA_ACCEPTED_MOUNT", "/isaac-sim/kit/EULA_ACCEPTED"))
ACCEPTED_TOKENS = frozenset({"y", "yes", "1"})

# Nsight Systems ships on the host only; a profiled step bind-mounts this root and runs its target binary in-container,
# because wrapping the host srun client would profile the client, not the task slurmd spawns.
NSYS_HOST_ROOT = Path(os.environ.get("DT_NSYS_HOST_ROOT", "/usr/local/cuda-13.0/nsight-systems-2025.3.2"))
NSYS_TARGET_BIN = os.environ.get("DT_NSYS_TARGET_BIN", "target-linux-x64/nsys")
NSYS_TRACE = os.environ.get("DT_NSYS_TRACE", "cuda,nvtx,osrt")
NSYS_SAMPLE = os.environ.get("DT_NSYS_SAMPLE", "none")
# Kit daemonises omni.telemetry.transmitter, which outlives the workload; waiting on all reparented children hangs nsys finalisation indefinitely.
NSYS_WAIT = os.environ.get("DT_NSYS_WAIT", "primary")

# A fatal renderer line wedges Kit without exiting (job 3514: "[Fatal] [omni.rtx] Out of resource descriptors!" then
# an indefinite hang-detector loop), so the stream watchdog kills the step at the first match instead of waiting out
# the full timeout, and retries the attempt in case the fault was a transient driver state on the shared device.
FATAL_PATTERN = os.environ.get("DT_CONTAINER_FATAL_PATTERN", r"\[Fatal\]")
FATAL_RETRIES = int(os.environ.get("DT_CONTAINER_FATAL_RETRIES", "1"))

# Container programs import each other as programs.<name>. The source root reaches the child through
# PYTHONPATH so no program has to mutate sys.path to find its own siblings.
SOURCE_ROOT = Path(__file__).resolve().parent.parent


class ContainerError(RuntimeError):
    """Raised when a container step fails, times out, or would request new resources."""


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


def eula_accepted_file() -> Path:
    """Return the persisted Kit EULA marker that is bound over the image path check_eula reads."""
    path = Path(os.environ.get("DT_EULA_ACCEPTED_HOST", str(OV_CACHE_ROOT / "EULA_ACCEPTED")))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text(encoding="utf-8").strip().lower() not in ACCEPTED_TOKENS:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text("yes\n", encoding="utf-8")
        temporary.replace(path)
    return path


def omniverse_home() -> Path:
    """Return a persisted HOME so privacy.toml and Hub state survive a fresh writable overlay."""
    path = Path(os.environ.get("DT_OMNIVERSE_HOME", str(OV_CACHE_ROOT / "omniverse-home")))
    config = path / ".nvidia-omniverse" / "config"
    config.mkdir(parents=True, exist_ok=True)
    privacy = config / "privacy.toml"
    if not privacy.is_file():
        temporary = privacy.with_suffix(".tmp")
        temporary.write_text("[privacy]\nusage = false\nperformance = false\npersonalization = false\n", encoding="utf-8")
        temporary.replace(privacy)
    return path


def container_env_flag() -> str:
    """Build --container-env with consent assigned as NAME=VALUE and the remaining names imported from the child."""
    assigned = [f"{name}={_accepted(name)}" for name in CONSENT_ENV_NAMES]
    assigned.append(f"HOME={omniverse_home()}")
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


def nsys_command(argv: list[str], report_base: Path) -> tuple[list[str], tuple[Path, Path]]:
    """Wrap a container argv with an in-container nsys profile that writes report_base.nsys-rep; returns the argv and the bind mount it needs."""
    binary = NSYS_HOST_ROOT / NSYS_TARGET_BIN
    if not binary.exists():
        raise ContainerError(f"nsys target binary absent at {binary}; set DT_NSYS_HOST_ROOT to the host Nsight Systems installation root")
    report_base.parent.mkdir(parents=True, exist_ok=True)
    wrapped = [str(binary), "profile", f"--output={report_base}", "--force-overwrite=true", f"--trace={NSYS_TRACE}", f"--sample={NSYS_SAMPLE}", "--cpuctxsw=none", f"--wait={NSYS_WAIT}", *argv]
    return wrapped, (NSYS_HOST_ROOT, NSYS_HOST_ROOT)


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
    command.append(container_env_flag())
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
) -> StepResult:
    """Run a container program as a job step, streaming to a log with a bounded tail and a timeout that covers streaming."""
    resolved_job = os.environ.get("SLURM_JOB_ID", "") if job_id is None else job_id
    resolved_mounts = _with_eula_mount(tuple(mounts) or default_mounts(cache_name))
    if nsys_report is not None:
        argv, nsys_mount = nsys_command(argv, nsys_report)
        resolved_mounts = (*resolved_mounts, nsys_mount)
        print(f"[CONTAINER nsys] report_base={nsys_report} trace={NSYS_TRACE} sample={NSYS_SAMPLE} wait={NSYS_WAIT} binary={NSYS_HOST_ROOT / NSYS_TARGET_BIN}", flush=True)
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
    child_env["HOME"] = str(omniverse_home())

    printable = shlex.join(command)
    fatal_rx = re.compile(FATAL_PATTERN) if FATAL_PATTERN else None
    attempts = 1 + max(0, FATAL_RETRIES)
    print(f"[CONTAINER cmd] {printable}", flush=True)
    print(f"[CONTAINER consent] OMNI_KIT_ACCEPT_EULA={child_env['OMNI_KIT_ACCEPT_EULA']} ACCEPT_EULA={child_env['ACCEPT_EULA']} PRIVACY_CONSENT={child_env['PRIVACY_CONSENT']} home={child_env['HOME']} eula_file={eula_accepted_file()}", flush=True)

    for attempt in range(1, attempts + 1):
        print(f"[CONTAINER start] mode=job_step job_id={resolved_job} image={image.name} timeout_s={timeout_s:,.0f} attempt={attempt}/{attempts} log={log_path}", flush=True)

        tail: deque[str] = deque(maxlen=tail_lines)
        fatal_line: str | None = None
        started = time.perf_counter()
        last_beat = started

        # Line-buffered so a live step can be tailed from the host while it runs.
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
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    log.write(line)
                    tail.append(line.rstrip("\n"))
                    if fatal_rx is not None and fatal_line is None and fatal_rx.search(line):
                        fatal_line = line.strip()
                        print(f"[CONTAINER fatal] pattern={FATAL_PATTERN!r} line={fatal_line}", flush=True)
                        _terminate(process)
                        break
                    now = time.perf_counter()
                    if now - last_beat >= heartbeat_s:
                        last_beat = now
                        print(f"[CONTAINER step] elapsed_s={now - started:,.0f} log_lines={sum(1 for _ in tail) if len(tail) < tail_lines else f'>{tail_lines}'}", flush=True)
                    if time.perf_counter() - started > timeout_s:
                        _terminate(process)
                        raise ContainerError(f"container step exceeded timeout_s={timeout_s:,.0f}: log={log_path}")
                process.wait(timeout=max(1.0, timeout_s - (time.perf_counter() - started)))
            except subprocess.TimeoutExpired as exc:
                _terminate(process)
                raise ContainerError(f"container step did not exit within timeout_s={timeout_s:,.0f}: log={log_path}") from exc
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


def _terminate(process: subprocess.Popen) -> None:
    """Terminate the whole process group so a hung step leaves nothing behind."""
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        process.wait(timeout=30)
    except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
