"""Install the Kit-side runtime packages into an attempt's runtime_deps from the pinned lock, as wheels for the pinned image's interpreter, with no console scripts."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from observatory.common import atomic_json, knob, sha256, utc
from observatory.layout import package_root


def main(attempt, lock=None):
    attempt = Path(attempt).resolve()
    if not (attempt / "attempt.json").is_file():
        raise SystemExit(f"refused: {attempt} is not an allocated attempt root")
    lock = Path(lock or package_root() / "environment/observatory-kit-runtime.requirements.lock").resolve()
    target = attempt / "runtime_deps"
    receipt_path = attempt / "logs/runtime_deps/receipt.json"
    if target.exists():
        receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
        if receipt.get("lock_sha256") == sha256(lock):
            print(f"Runtime packages cache hit path={target} lock_sha256={receipt['lock_sha256'][:12]} installed_utc={receipt['utc']}", flush=True)
            return receipt
        raise SystemExit(f"refused: {target} exists without a receipt for lock {sha256(lock)[:12]}; preserve this attempt and allocate another")
    # Kit imports these from PYTHONPATH beside its own bundled attrs, certifi, click, numpy and pyparsing, so the lock pins exactly the packages Kit lacks
    python_version = str(knob("OBS_KIT_PYTHON_VERSION", "3.12"))
    abi = str(knob("OBS_KIT_PYTHON_ABI", "cp312"))
    platforms = str(knob("OBS_KIT_PLATFORMS", "manylinux_2_28_x86_64,manylinux2014_x86_64")).split(",")
    evidence = attempt / "logs/runtime_deps" / uuid.uuid4().hex
    evidence.mkdir(parents=True)
    staging = attempt / f"runtime_deps.{uuid.uuid4().hex[:8]}.partial"
    command = [sys.executable, "-m", "pip", "install", "--no-deps", "--only-binary=:all:", "--no-compile", "--target", str(staging), "--python-version", python_version, "--implementation", "cp", "--abi", abi, *[f"--platform={platform}" for platform in platforms], "--requirement", str(lock), "--report", str(evidence / "installation.json")]
    print(f"Runtime packages install lock={lock} sha256={sha256(lock)} python={python_version} abi={abi} platforms={platforms} staging={staging}", flush=True)
    environment = {**os.environ, "PYTHONNOUSERSITE": "1"}
    environment.pop("PYTHONPATH", None)
    with (evidence / "installation.log").open("w") as output:
        process = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="", flush=True)
            output.write(line)
        if process.wait():
            raise RuntimeError(f"runtime package installation failed; see {evidence / 'installation.log'}")
    # the runtime imports these packages and never runs their console scripts, whose shebangs would name the installing interpreter
    scripts = sorted(path.name for path in (staging / "bin").iterdir()) if (staging / "bin").is_dir() else []
    shutil.rmtree(staging / "bin", ignore_errors=True)
    staging.rename(target)
    files = sorted(path for path in target.rglob("*") if path.is_file())
    report = json.loads((evidence / "installation.json").read_text())
    receipt = {
        "schema": "observatory-runtime-deps-v1",
        "utc": utc(),
        "lock": str(lock.relative_to(package_root())) if lock.is_relative_to(package_root()) else str(lock),
        "lock_sha256": sha256(lock),
        "python_version": python_version,
        "abi": abi,
        "platforms": platforms,
        "installed": [{"name": item["metadata"]["name"], "version": item["metadata"]["version"], "sha256": item["download_info"].get("archive_info", {}).get("hashes", {}).get("sha256")} for item in report["install"]],
        "removed_console_scripts": scripts,
        "files": len(files),
        "bytes": sum(path.stat().st_size for path in files),
        "evidence": str(evidence.relative_to(attempt)),
    }
    atomic_json(receipt_path, receipt)
    print(f"Runtime packages ready path={target} packages={len(receipt['installed'])} files={receipt['files']} removed_console_scripts={scripts} receipt={receipt_path}", flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--lock", type=Path)
    args = parser.parse_args()
    main(args.attempt, args.lock)
