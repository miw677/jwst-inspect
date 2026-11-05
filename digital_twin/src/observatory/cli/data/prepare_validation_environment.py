"""Create an isolated, fully pinned CPU validation environment with installation evidence."""

import argparse
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, sha256

parser = argparse.ArgumentParser()
parser.add_argument("--attempt", required=True, type=Path)
parser.add_argument("--python", default=sys.executable)
args = parser.parse_args()
version = json.loads(subprocess.check_output([args.python, "-c", "import sys,json; print(json.dumps(list(sys.version_info[:2])))"], text=True))
if version != [3, 11]:
    raise RuntimeError(f"validation requires the pinned Python minor version: detected={version} required={[3, 11]}")
directory = args.attempt / "venv"
lock = study / "environment/observatory-validation.requirements.lock"
evidence = args.attempt / "logs/validation_environment" / uuid.uuid4().hex
evidence.mkdir(parents=True)
environment = os.environ.copy()
environment.pop("PYTHONPATH", None)
environment["PYTHONNOUSERSITE"] = "1"
if not directory.exists():
    print(f"Validation environment create path={directory} python={args.python} system_packages=False", flush=True)
    subprocess.run([args.python, "-m", "venv", str(directory)], env=environment, check=True)
configuration = (directory / "pyvenv.cfg").read_text()
if "include-system-site-packages = false" not in configuration:
    raise RuntimeError("validation environment inherits system packages; preserve it and create a clean attempt environment")
interpreter = directory / "bin/python"
command = [str(interpreter), "-m", "pip", "install", "--requirement", str(lock), "--report", str(evidence / "installation.json")]
print(f"Validation dependency install lock={lock} sha256={sha256(lock)} evidence={evidence}", flush=True)
with (evidence / "installation.log").open("w") as output:
    process = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="", flush=True)
        output.write(line)
        output.flush()
    if process.wait():
        raise RuntimeError(f"validation dependency installation failed: {evidence}")
subprocess.run([str(interpreter), "-m", "pip", "check"], env=environment, check=True)
installed = json.loads(subprocess.check_output([str(interpreter), "-m", "pip", "list", "--local", "--format=json"], env=environment, text=True))
atomic_json(
    evidence / "manifest.json",
    {
        "environment": str(directory),
        "python_version": version,
        "lock_sha256": sha256(lock),
        "command": command,
        "packages": installed,
        "system_site_packages": False,
    },
)
print(f"Validation environment ready path={directory} packages={len(installed)} manifest={evidence / 'manifest.json'}", flush=True)
