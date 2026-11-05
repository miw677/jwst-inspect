"""Run the GPU production suite or explicit CPU oracles and retain source-bound receipts."""

import argparse
import getpass
import hashlib
import json
import os
import shlex
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from observatory.common import atomic_json, kernel_directory, knob, sha256
from observatory.readiness import source_identity

PACKAGE = Path(__file__).resolve().parents[2]
MCP_TEST_NAMES = ("test_mcp_bridge", "test_mcp_server_lifecycle", "test_control_client", "test_control_transport")


def test_identity(package):
    """Digest the scientific suite's Python sources by package-relative path."""
    rows = {
        path.relative_to(package).as_posix(): sha256(path) for path in sorted((package / "tests/observatory").rglob("*.py")) if "__pycache__" not in path.parts
    }
    return {"sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(), "files": rows}


def suite_selection(lane, pattern, names):
    """Distinguish the documented complete lane from a targeted diagnostic."""
    return {
        "mode": "names" if names else "discovery",
        "pattern": pattern,
        "names": names,
        "complete_lane": sorted(names or ()) == sorted(MCP_TEST_NAMES) if lane == "mcp" else not names and pattern == "test_*.py",
    }


def bind_result(result, command_receipt, package, returncode):
    """Refuse success when the tested source or tests changed during execution."""
    result = dict(result)
    result.update({key: command_receipt[key] for key in ("lane", "selection", "source_identity", "test_identity")})
    result["source_unchanged"] = source_identity(package) == result["source_identity"]
    result["tests_unchanged"] = test_identity(package) == result["test_identity"]
    result["passed"] = bool(result.get("passed") and returncode == 0 and result["source_unchanged"] and result["tests_unchanged"])
    result["child_returncode"] = returncode
    result["execution"] = command_receipt.get("execution", {})
    result["returncode"] = returncode if returncode else int(not result["passed"])
    return result


def scheduler_prefix(job_id, cpus, mem, walltime, lane):
    """Reuse an allocation without requesting a second job or changing its grant."""
    if cpus < 1 or job_id and (not str(job_id).isdigit() or int(job_id) < 1):
        raise ValueError("suite CPU count and optional scheduler job ID must be positive integers")
    if job_id:
        return ["srun", "--overlap", f"--jobid={job_id}", "--ntasks=1", f"--cpus-per-task={cpus}"]
    if lane in {"container", "venv"}:
        raise ValueError("array and image verification requires an existing GPU allocation through --job-id, including the explicit scalar oracle")
    return ["srun", "--partition=cpu", "--ntasks=1", f"--cpus-per-task={cpus}", f"--mem={mem}", f"--time={walltime}", f"--job-name=obs-component-suite-{lane}"]


def allocation_record(job_id, lane, cpus):
    """Verify the reused running grant belongs to this account before opening its step."""
    if not job_id:
        return None
    result = subprocess.run(["scontrol", "show", "job", str(job_id), "-o"], check=True, capture_output=True, text=True,
                            timeout=knob("OBS_TEST_SCHEDULER_STALL_S", 20.0))
    fields = dict(token.split("=", 1) for token in result.stdout.split() if "=" in token)
    if fields.get("JobState") != "RUNNING" or fields.get("UserId", "").split("(", 1)[0] != getpass.getuser() or int(fields.get("NumCPUs", 0)) < cpus:
        raise ValueError(f"suite allocation is not a sufficient running grant for this account: {result.stdout}")
    if lane in {"container", "venv"} and not any(f"gres/{kind}" in fields.get("AllocTRES", "") for kind in ("gpu", "shard")):
        raise ValueError("array and image verification requires a GPU grant, including the explicit scalar oracle")
    return {"job_id": str(job_id), "scheduler_record": result.stdout.strip()}


def lane_execution(lane, job_id, gpu_uuid):
    """Name production GPU verification separately from the scalar and protocol oracles."""
    if lane == "container" and (not job_id or not gpu_uuid or not gpu_uuid.startswith("GPU-")):
        raise ValueError("the production container lane requires --job-id and a UUID through --gpu-uuid")
    return {"role": {"container": "production_gpu", "venv": "explicit_cpu_scalar_oracle", "mcp": "cpu_protocol_exception"}[lane],
            "encounter_environment_backend": "cuda" if lane == "container" else "scalar", "job_id": str(job_id) if job_id else None,
            "gpu_uuid": gpu_uuid if lane == "container" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--attempt",
        required=True,
        type=Path,
        help="allocated attempt root carrying runtime_deps; the receipt lands under its outputs/validation/component_suite",
    )
    parser.add_argument(
        "--image", type=Path, default=Path(knob("OBS_TEST_IMAGE", "/data/shared/containers/isaac-sim-6.1.0.sqsh")), help="pinned Isaac Sim container image"
    )
    parser.add_argument("--pattern", default=knob("OBS_TEST_PATTERN", "test_*.py"), help="unittest discovery pattern under tests/observatory")
    parser.add_argument("--names", nargs="*", help="explicit unittest names instead of discovery")
    parser.add_argument("--cpus", type=int, default=knob("OBS_TEST_CPUS", 4))
    parser.add_argument("--job-id", default=knob("OBS_TEST_JOB_ID", os.getenv("SLURM_JOB_ID", "")), help="reuse this running allocation through an overlapping step")
    parser.add_argument("--gpu-uuid", default=knob("OBS_TEST_GPU_UUID", ""), help="allocated GPU UUID required for the production container lane")
    parser.add_argument("--cupy-path", default=knob("OBS_TEST_CUPY_PATH", "/isaac-sim/exts/isaacsim.ucx.core/pip_prebundle"))
    parser.add_argument("--cuda-bundle", default=knob("OBS_TEST_CUDA_BUNDLE", "/isaac-sim/exts/isaacsim.pip.nv/pip_prebundle"))
    parser.add_argument(
        "--warp-path",
        default=knob("OBS_TEST_WARP_PATH", "/isaac-sim/extscache/omni.warp.core-1.16.0+lx64"),
        help="the pinned image's Warp extension, which Kit puts on the session path and the bare interpreter does not",
    )
    parser.add_argument("--mem", default=knob("OBS_TEST_MEM", "16G"))
    parser.add_argument(
        "--time", default=knob("OBS_TEST_JOB_TIME", "02:00:00"), help="scheduler wall limit the partition requires; the suite is not killed on it by this tool"
    )
    parser.add_argument(
        "--lane",
        choices=("container", "venv", "mcp"),
        default=knob("OBS_TEST_LANE", "container"),
        help="container runs the pinned Isaac interpreter; venv runs the attempt validation environment (requirements-validation.txt) on the host; mcp runs the connector tests under the interpreter that carries the MCP SDK",
    )
    parser.add_argument(
        "--mcp-interpreter",
        type=Path,
        default=Path(knob("OBS_MCP_INTERPRETER", "/data/shared/ov-pool/venvs/isaacsim-mcp/bin/python")),
        help="interpreter with the mcp package for the mcp lane",
    )
    parser.add_argument(
        "--lsk",
        type=Path,
        default=None,
        help="leap-seconds kernel for OBS_MISSION_COVERAGE_TEST_LSK; defaults to the first *.tls in the attempt's kernel directory (the configured kernel_root or inputs/kernels)",
    )
    args = parser.parse_args()
    execution = lane_execution(args.lane, args.job_id, args.gpu_uuid)
    scheduling = scheduler_prefix(args.job_id, args.cpus, args.mem, args.time, args.lane)
    allocation = allocation_record(args.job_id, args.lane, args.cpus)
    root = args.attempt.resolve()
    if not (root / "attempt.json").is_file():
        raise SystemExit(f"refused: {root} is not an allocated attempt root")
    # two lanes started in the same second must not collide on one receipt directory
    stamp = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{args.lane}_{uuid.uuid4().hex[:6]}"
    out = root / "outputs/validation/component_suite" / stamp
    out.mkdir(parents=True, exist_ok=False)
    tests = PACKAGE / "tests/observatory"
    tools = PACKAGE / "tools/observatory"
    lsk = args.lsk or next(iter(sorted(kernel_directory(root, json.loads((root / "outputs/config.json").read_text())).rglob("*.tls"))), None)
    if lsk is None:
        raise SystemExit("refused: no leap-seconds kernel (*.tls) in the attempt's kernel directory and none given with --lsk")
    usd_libs = "$(ls -d /isaac-sim/extscache/omni.usd.libs-* | head -1)"
    if args.lane == "mcp" and not args.names:
        args.names = knob("OBS_MCP_TEST_NAMES", ",".join(MCP_TEST_NAMES)).split(",")
    loader = (
        f"suite=unittest.defaultTestLoader.loadTestsFromNames({args.names!r})"
        if args.names
        else f"suite=unittest.defaultTestLoader.discover({str(tests)!r},pattern={args.pattern!r},top_level_dir={str(tests)!r})"
    )
    # the connector lane has the MCP SDK but no scientific stack, so it records only the interpreter identity
    versions = (
        "import numpy;from pxr import Usd;versions=dict(numpy=numpy.__version__,usd=Usd.GetVersion(),"
        if args.lane != "mcp"
        else "import importlib.metadata;versions=dict(mcp=importlib.metadata.version('mcp'),"
    )
    code = (
        "import sys,os,json,unittest;from pathlib import Path;from observatory.common import atomic_json;"
        f"{versions}job=os.getenv('SLURM_JOB_ID'),python=sys.version,package_root={str(PACKAGE)!r},execution={execution!r});"
        + (
            "import cupy;count=cupy.cuda.runtime.getDeviceCount();"
            "assert count==1, f'expected one UUID-pinned GPU, found {count}';"
            f"assert os.getenv('CUDA_VISIBLE_DEVICES')=={args.gpu_uuid!r};"
            f"assert os.getenv('SLURM_JOB_ID')=={str(args.job_id)!r};"
            "props=cupy.cuda.runtime.getDeviceProperties(0);"
            "versions.update(cupy=cupy.__version__,cuda_runtime=cupy.cuda.runtime.runtimeGetVersion(),gpu_count=count,gpu_name=props['name'].decode());"
            if args.lane == "container" else ""
        )
        + "print(versions,flush=True);"
        f"sys.path.insert(0,{str(tests)!r});sys.path.insert(0,{str(tools)!r});{loader};"
        "result=unittest.TextTestRunner(verbosity=2).run(suite);"
        f"atomic_json(Path({str(out / 'test_result.json')!r}),dict(**versions,tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skips=len(result.skipped),failed_ids=[str(t) for t,_ in result.failures],error_ids=[str(t) for t,_ in result.errors],skipped_ids=[dict(test=str(t),reason=reason) for t,reason in result.skipped],passed=result.wasSuccessful()));"
        "sys.exit(not result.wasSuccessful())"
    )
    common = f"export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OBS_PACKAGE_ROOT={shlex.quote(str(PACKAGE))} OBS_ATTEMPT={shlex.quote(str(root))} OBS_MISSION_COVERAGE_TEST_LSK={shlex.quote(str(lsk))} OBS_ENCOUNTER_ENVIRONMENT_BACKEND={execution['encounter_environment_backend']}; unset CONDA_PREFIX CONDA_DEFAULT_ENV VIRTUAL_ENV; "
    if args.lane == "container":
        shell = (
            common
            + f"export CUDA_VISIBLE_DEVICES={shlex.quote(args.gpu_uuid)}; "
            + f"export PYTHONPATH={shlex.quote(':'.join([str(PACKAGE / 'src'), str(root / 'runtime_deps'), args.cupy_path, args.cuda_bundle, args.warp_path]))}:{usd_libs}; "
            + f"export CUDA_PATH={shlex.quote(args.cuda_bundle + '/nvidia/cuda_runtime')}; "
            + f"export LD_LIBRARY_PATH={usd_libs}/bin:{shlex.quote(args.cuda_bundle + '/nvidia/cuda_nvrtc/lib:' + args.cuda_bundle + '/nvidia/cuda_runtime/lib')}; exec /isaac-sim/python.sh -c {shlex.quote(code)}"
        )
        command = scheduling + [
            f"--container-image={args.image}",
            "--no-container-entrypoint",
            "--container-writable",
            f"--container-mounts=/data:/data,{Path.home()}:{Path.home()}",
            "bash",
            "-c",
            shell,
        ]
    else:
        interpreter = root / "venv/bin/python" if args.lane == "venv" else args.mcp_interpreter
        if not interpreter.is_file():
            raise SystemExit(f"refused: {args.lane} lane interpreter missing at {interpreter}")
        shell = common + f"export PYTHONPATH={shlex.quote(str(PACKAGE / 'src'))}; exec {shlex.quote(str(interpreter))} -c {shlex.quote(code)}"
        command = scheduling + [
            "bash",
            "-c",
            shell,
        ]
    command_receipt = {
        "command": command,
        "lane": args.lane,
        "execution": execution,
        "allocation": allocation,
        "package_root": str(PACKAGE),
        "image": str(args.image) if args.lane == "container" else None,
        "image_sha256": sha256(args.image) if args.lane == "container" and args.image.is_file() else None,
        "interpreter": "/isaac-sim/python.sh" if args.lane == "container" else str(interpreter),
        "lsk": str(lsk),
        "started_utc": datetime.now(UTC).isoformat(),
        "source_identity": source_identity(PACKAGE),
        "test_identity": test_identity(PACKAGE),
        "selection": suite_selection(args.lane, args.pattern, args.names),
        "test_environment": {key: value for key, value in sorted(os.environ.items()) if key.startswith("OBS_") and ("TEST" in key or "VALIDATION" in key)},
    }
    atomic_json(out / "command.json", command_receipt)
    print(
        f"Component suite starting lane={args.lane} image={args.image if args.lane == 'container' else 'host interpreter'} tests={tests} receipt={out} log={out / 'regression.log'}",
        flush=True,
    )
    with (out / "regression.log").open("w") as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, text=True)
    result = (
        json.loads((out / "test_result.json").read_text())
        if (out / "test_result.json").is_file()
        else {"passed": False, "note": "no test_result.json written; read regression.log"}
    )
    result = bind_result(result, command_receipt, PACKAGE, process.returncode)
    result.update(finished_utc=datetime.now(UTC).isoformat(), log=str(out / "regression.log"))
    atomic_json(out / "result.json", result)
    print(
        f"Component suite finished passed={result.get('passed')} tests={result.get('tests')} failures={result.get('failures')} errors={result.get('errors')} skips={result.get('skips')} source_unchanged={result['source_unchanged']} tests_unchanged={result['tests_unchanged']} complete_lane={result['selection']['complete_lane']} receipt={out / 'result.json'}",
        flush=True,
    )
    return result["returncode"]


if __name__ == "__main__":
    sys.exit(main())
