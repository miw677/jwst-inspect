"""Run an observatory module on the CPU partition inside the pinned Isaac container so cache identities match the native session."""

import argparse
import os
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from observatory.common import atomic_json, knob, utc
from observatory.layout import package_root

PACKAGE = package_root()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--module", help="module run with python -m, for example observatory.data")
    parser.add_argument("--script", type=Path, help="script run with the pinned interpreter and USD libraries instead of a module")
    parser.add_argument("--image", type=Path, default=Path(os.environ.get("OBS_TEST_IMAGE", "/data/shared/containers/isaac-sim-6.1.0.sqsh")))
    parser.add_argument("--cpus", type=int, default=knob("OBS_CPU_LANE_CPUS", 8))
    parser.add_argument("--mem", default=os.environ.get("OBS_CPU_LANE_MEM", "64G"))
    parser.add_argument("--time", default=os.environ.get("OBS_CPU_LANE_JOB_TIME", "04:00:00"))
    parser.add_argument("--job-name", default="obs-cpu-lane")
    parser.add_argument("--env", action="append", default=[], help="NAME=VALUE forwarded into the container")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="arguments forwarded to the module")
    args = parser.parse_args()
    if bool(args.module) == bool(args.script):
        parser.error("choose exactly one of --module or --script")
    root = args.attempt.resolve()
    if not args.image.is_file():
        raise SystemExit(f"container image missing: {args.image}")
    out = root / "outputs/validation/cpu_lane" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    exports = " ".join(shlex.quote(item) for item in args.env)
    # argparse keeps the "--" separator in the remainder; the module must not see it as its own end-of-options marker
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    forwarded = " ".join(shlex.quote(item) for item in arguments)
    # the pinned USD libraries live inside the image; resolve them in the container shell exactly as the component suite does
    shell = (
        f"export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OBS_PACKAGE_ROOT={PACKAGE} {exports}; "
        f"unset CONDA_PREFIX CONDA_DEFAULT_ENV VIRTUAL_ENV; "
        'usd_libs="$(ls -d /isaac-sim/extscache/omni.usd.libs-* | head -1)"; '
        f"export PYTHONPATH={PACKAGE}/src:{root}/runtime_deps:$usd_libs; export LD_LIBRARY_PATH=$usd_libs/bin; "
        + (f"exec /isaac-sim/python.sh -m {args.module} {forwarded}" if args.module else f"exec /isaac-sim/python.sh -u {shlex.quote(str(args.script.resolve()))} {forwarded}")
    )
    command = [
        "srun",
        "--partition=cpu",
        "--ntasks=1",
        f"--cpus-per-task={args.cpus}",
        f"--mem={args.mem}",
        f"--time={args.time}",
        f"--job-name={args.job_name}",
        f"--container-image={args.image}",
        "--no-container-entrypoint",
        "--container-writable",
        f"--container-mounts=/data:/data,{Path.home()}:{Path.home()}",
        "bash",
        "-c",
        shell,
    ]
    atomic_json(
        out / "command.json",
        {
            "utc": utc(),
            "command": command,
            "module": args.module,
            "script": str(args.script.resolve()) if args.script else None,
            "arguments": args.arguments,
            "env": args.env,
            "package_root": str(PACKAGE),
        },
    )
    print(f"CPU lane job {'module=' + args.module if args.module else 'script=' + str(args.script)} cpus={args.cpus} mem={args.mem} time={args.time} evidence={out}", flush=True)
    started = time.monotonic()
    with (out / "stdout.log").open("w") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        code = process.wait()
    atomic_json(out / "result.json", {"utc": utc(), "returncode": code, "elapsed_s": time.monotonic() - started, "stdout": str(out / "stdout.log")})
    print(f"CPU lane job finished returncode={code} elapsed_s={time.monotonic() - started:.1f} evidence={out / 'result.json'}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
