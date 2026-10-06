"""Unified laptop/workstation entry point; SSH carries argument data, never flight algorithms."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT = "/data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code"
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))


def main(argv=None):
    """Forward Windows requests to the workstation, or execute the shared server-side command handler."""
    argv = list(sys.argv[1:] if argv is None else argv)
    transport = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    transport.add_argument("--host", default=os.environ.get("JWST_CLI_HOST", "jwst-ws"))
    transport.add_argument("--project", default=os.environ.get(
        "JWST_CLI_PROJECT", DEFAULT_PROJECT))
    transport.add_argument("--remote-python", default=os.environ.get(
        "JWST_CLI_PYTHON", "/data/shared/env/IsaacLab/env_isaaclab/bin/python"))
    transport.add_argument("--local", action="store_true")
    transport.add_argument("--request-stdin", action="store_true", help=argparse.SUPPRESS)
    options, remaining = transport.parse_known_args(argv)
    try:
        if options.request_stdin:
            if not options.local:
                raise ValueError("--request-stdin requires --local")
            payload = json.load(sys.stdin)
            if (not isinstance(payload, dict) or set(payload) - {"argv", "config"}
                    or not isinstance(payload.get("argv"), list)
                    or any(not isinstance(arg, str) for arg in payload["argv"])):
                raise ValueError("Invalid CLI transport payload")
            remaining = payload["argv"]
        else:
            payload = {"argv": remaining}
        remote = not options.local and (os.name == "nt" or "--host" in argv
                                       or any(arg.startswith("--host=") for arg in argv))
        if remote:
            return forward_request(options, payload)
        from interface.cli_runtime import execute_cli

        return execute_cli(remaining, config=payload.get("config"))
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        detail = (getattr(exc, "stderr", None) or str(exc)).strip()
        print(f"Error: {detail}", file=sys.stderr)
        if getattr(exc, "run_id", None):
            print(f"Recorded task ID: {exc.run_id}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("CLI interrupted. Inspect the printed task ID before submitting again.", file=sys.stderr)
        return 130


def forward_request(options, payload, *, execute=subprocess.run):
    """Send JSON on SSH stdin; quote only the remote directory and installed interpreter in shell syntax."""
    if not options.host or options.host.startswith("-") or any(c.isspace() for c in options.host):
        raise ValueError("Use a configured SSH host alias")
    project = options.project
    if project.startswith("~/"):
        directory = '"$HOME"/' + shlex.quote(project[2:])
    elif project.startswith("/"):
        directory = shlex.quote(project)
    else:
        raise ValueError("--project must be an absolute workstation path or start with ~/")
    if not options.remote_python.startswith("/"):
        raise ValueError("--remote-python must be an absolute path to an existing workstation interpreter")
    # A laptop-authored JSON can contain workstation artifact paths; no dataset or model is uploaded.
    config_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config_parser.add_argument("--config", "--run-config")
    selected, _ = config_parser.parse_known_args(payload["argv"])
    if selected.config and Path(selected.config).is_file():
        payload["config"] = json.loads(Path(selected.config).read_text(encoding="utf-8-sig"))
    command = (f"cd -- {directory} && exec {shlex.quote(options.remote_python)} -u -B "
               "-m launchers.run_cli --local --request-stdin")
    result = execute(["ssh.exe" if os.name == "nt" else "ssh", "-o", "BatchMode=yes", "-o",
                      "ConnectTimeout=15", options.host, command],
                     input=json.dumps(payload), text=True, encoding="utf-8")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
