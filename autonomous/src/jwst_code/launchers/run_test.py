"""Run an ad-hoc check in the personal test layout: --purpose cli_dashboard -- COMMAND [ARGS...].

The child inherits JWST_OUTPUT_ROOT pointing to runs/, JWST_TEST_RUN_ROOT and temporary paths.
Explicit output arguments remain authoritative. Native/GPU commands still require the usual Slurm entry.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from autonomous.evaluation.artifact_io import atomic_json
from interface.test_output import TestOutput


def main(argv=None):
    """Capture a command's combined console and exit status in a new, non-overwriting test directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purpose", required=True, help="Short purpose, e.g. cli_dashboard or region_nbv.")
    parser.add_argument("--output-root", help="Parent of test sessions; default <personal output root>/test.")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Supply a command after --")
    try:
        output = TestOutput.named(args.purpose, parent=args.output_root).prepare(fresh=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    env = dict(os.environ, JWST_TEST_RUN_ROOT=str(output.root), JWST_OUTPUT_ROOT=str(output.runs),
               TMPDIR=str(output.tmp), TEMP=str(output.tmp), TMP=str(output.tmp))
    print(f"Test output: {output.root}", flush=True)
    record = {"command": command, "purpose": args.purpose, "started_at": time.time(), "state": "running"}
    receipt = output.reports / "command.json"
    atomic_json(receipt, record)
    try:
        with (output.logs / "console.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace", bufsize=1)
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
            finally:
                process.stdout.close()
        record.update(state="passed" if code == 0 else "failed", exit_code=code)
    except OSError as exc:
        code = 2
        record.update(state="failed", exit_code=code, error=str(exc))
    except KeyboardInterrupt:
        code = 130
        record.update(state="interrupted", exit_code=code)
    finally:
        record["finished_at"] = time.time()
        atomic_json(receipt, record)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
