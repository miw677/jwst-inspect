"""Level 2: drive Haibin's unified CLI the way a member would, against the checkout under test.

The CLI never uploads code; ``--local`` runs the package in the current directory, so the checks below run
inside a short CPU-lane step whose working directory is the tree being qualified. The optional real flight
(``--cli-flight``) lets the CLI submit its own GPU job and then reads the task back through the result
operations; it is off by default because the managed path measures before it flies.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any, Callable

from qualify.slurm import DEFAULT_ACTIVATE, cpu_step_argv, run_command
from interface.run_config import VERSION as RUN_CONFIG_VERSION

CLI = "python -m launchers.run_cli --local"


def cli_checks(tree: Path, output_root: Path, *, flight: bool = False, max_steps: int = 2400) -> list[dict[str, Any]]:
    """The commands, in order; each is a dict with name, the shell script, and what a pass looks like."""
    package = shlex.quote(str(tree / "autonomous/src/jwst_code"))
    out = shlex.quote(str(output_root))
    checks: list[dict[str, Any]] = [
        {"name": "capabilities", "script": f"cd {package} && {CLI} --capabilities",
         "expect": "exit 0 and JSON output"},
        {"name": "dry-run-scripted-headless", "script": f"cd {package} && {CLI} --controller scripted --mode headless --scene jwst --max-steps {max_steps} --output {out} --dry-run",
         "expect": "exit 0: the resolved configuration prints without submitting"},
        {"name": "list", "script": f"cd {package} && {CLI} --list --output {out}",
         "expect": "exit 0"},
    ]
    if flight:
        checks.append({"name": "flight-scripted-headless",
                       "script": f"cd {package} && {CLI} --controller scripted --mode headless --scene jwst --max-steps {max_steps} --output {out} --wait",
                       "expect": "exit 0 and a task directory with metrics/status.json state completed", "minutes": 90})
    return checks


def check_answer(name: str, output: Any) -> str | None:
    """Return why an answer is wrong, or None when it says what the CLI must say for that check."""
    if name == "capabilities":
        return None if isinstance(output, dict) and "can_launch" in output else "no JSON with can_launch"
    if name == "dry-run-scripted-headless":
        config = output.get("config", {}) if isinstance(output, dict) else {}
        if (not isinstance(config, dict) or config.get("schema") != RUN_CONFIG_VERSION
                or config.get("controller") != "scripted"):
            return f"resolved configuration missing or not the scripted flight on schema {RUN_CONFIG_VERSION}"
        return None
    if name == "list":
        return None if isinstance(output, list) else "no JSON list of tasks"
    if name == "flight-scripted-headless":
        return None if isinstance(output, dict) else "no task record"
    return None


def _json_or_text(stdout: str) -> Any:
    text = stdout.strip()
    for candidate in (text, text[text.find("{"):] if "{" in text else ""):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except ValueError:
            continue
    return text[-2000:]


def run_cli_checks(tree: Path, output_root: Path, *, execute: Callable | None = None, flight: bool = False,
                   activate: str = DEFAULT_ACTIVATE, log_root: Path | None = None) -> dict[str, Any]:
    """Run every check in its own CPU step; stop at the first failure so a broken CLI does not spawn a flight."""
    results: dict[str, Any] = {"checks": [], "state": "green"}
    output_root.mkdir(parents=True, exist_ok=True)
    log_root = log_root if log_root is not None else output_root
    log_root.mkdir(parents=True, exist_ok=True)
    for check in cli_checks(tree, output_root, flight=flight):
        log_path = log_root / f"{check['name']}.log"
        argv = cpu_step_argv(check["script"], log_path, activate=activate, minutes=check.get("minutes", 10),
                             job_name=f"qualify-cli-{check['name']}")
        completed = run_command(argv, execute=execute)
        output = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else completed.stdout
        record = {"name": check["name"], "expect": check["expect"], "returncode": completed.returncode,
                  "log": str(log_path), "output": _json_or_text(output), "stderr_tail": (completed.stderr or "")[-600:]}
        record["problem"] = check_answer(check["name"], record["output"]) if completed.returncode == 0 else None
        results["checks"].append(record)
        if completed.returncode != 0 or record["problem"]:
            results["state"] = "red"
            results["reason"] = (f"{check['name']} exited {completed.returncode}" if completed.returncode
                                 else f"{check['name']}: {record['problem']}")
            break
    return results
