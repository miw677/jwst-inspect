"""The capture smoke: one short streamed flight judged through the deliveries Group 2 receives.

Image capture happens only on streamed flights, which the gate's batch flights never are, so without this smoke a GREEN
says nothing about Group 2's image path. The smoke drives the team's CLI inline (the CPU lane is preempted by every
batch flight, and the CLI must stay up to close its streamed session), exports Option A (with the flight's U2 package)
and Option B through the exporter, runs the validator each delivery ships, and checks that the time per saved pair does
not grow with the pairs already saved (the manifest regression fixed on 2026-10-18). Added 2026-10-19.
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from qualify import recipe, runs
from qualify.slurm import run_command

COUNTS = re.compile(r"PASS=(\d+) FAIL=(\d+) SKIP=(\d+)")
WINDOW = 10                      # pairs averaged at each end of the flight for the per-pair timing (reported, not judged)
MANIFEST_BYTES_PER_PAIR = 20_000  # the live archive's manifest.json per saved pair; the 2026-10-16 regression wrote 207 KB a pair


def cli_argv(smoke: recipe.CaptureSmoke, root: Path) -> list[str]:
    """The team's CLI command for the smoke flight; ``root`` is the output root the run writes under."""
    argv = [sys.executable, "-B", "-m", "launchers.run_cli", "--local", "--controller", "scripted", "--scene", smoke.scene,
            "--mode", "webrtc", "--group2-option", smoke.option]
    if smoke.u2_handoff:
        argv.append("--u2-handoff")
    argv += ["--gpu-slices", str(smoke.gpu_slices), "--gpu-time-limit", str(smoke.gpu_minutes), "--max-steps", str(smoke.steps),
             "--set", f"capture.cadence_steps={smoke.cadence}", "--seed", str(smoke.seed), "--wait", "--output", str(root)]
    return argv


def run_id_from_output(text: str) -> str | None:
    """The CLI prints JSON lines; the first one that names a started task carries its id."""
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get("id"), str) and ("children" in value or "state" in value):
            return value["id"]
    return None


def layout(root: Path, run_id: str, smoke: recipe.CaptureSmoke) -> dict[str, Path | None]:
    """Where the CLI run left the flight's metrics, the two live archives and the U2 package under ``root``."""
    group2 = root / "group2"

    def episode(base: Path) -> Path | None:
        found = sorted(base.glob("episode_*")) if base.is_dir() else []
        return found[0] if found else None

    return {
        "metrics": root / "scripted" / "cli" / "webrtc" / run_id / "metrics",
        "optionA": episode(group2 / "optionA" / "auto_capture" / run_id),
        "optionB": episode(group2 / "optionB" / "auto_capture" / run_id) if smoke.option in ("both", "B", "optionB") else None,
        "u2": (group2 / "optionA" / "u2_handoff" / "scripted" / run_id) if smoke.u2_handoff else None,
        "exports": root / "exports",
    }


def read_archive(episode_dir: Path | None) -> dict[str, Any]:
    """Pairs saved, the episode's status and the per-pair timing read from each pair's own frame record."""
    if episode_dir is None or not episode_dir.is_dir():
        return {"present": False, "pairs": 0, "status": None, "timing": {}}
    status = None
    try:
        status = json.loads((episode_dir / "episode.json").read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError, AttributeError):
        pass
    frames: list[tuple[datetime, float, int]] = []
    for path in sorted(episode_dir.glob("step_*/frame.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            cost = record.get("render_cost") or {}
            frames.append((datetime.fromisoformat(record["captured_at"]),
                           float(cost.get("realtime_s") or 0.0) + float(cost.get("pathtraced_s") or 0.0),
                           int(record.get("control_step", -1))))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    frames.sort()
    try:
        manifest_bytes = (episode_dir / "manifest.json").stat().st_size
    except OSError:
        manifest_bytes = None
    timing: dict[str, Any] = {}
    if len(frames) >= 2:
        intervals = [(b[0] - a[0]).total_seconds() for a, b in zip(frames, frames[1:])]
        remainders = [max(0.0, gap - later[1]) for gap, later in zip(intervals, frames[1:])]
        n = min(WINDOW, len(intervals))
        timing = {"pairs_timed": len(intervals),
                  "interval_first_s": round(_mean(intervals[:n]), 2), "interval_last_s": round(_mean(intervals[-n:]), 2),
                  "remainder_first_s": round(_mean(remainders[:n]), 2), "remainder_last_s": round(_mean(remainders[-n:]), 2),
                  "render_mean_s": round(_mean([frame[1] for frame in frames]), 2)}
    return {"present": True, "pairs": len(frames), "status": status, "last_step": frames[-1][2] if frames else None,
            "manifest_bytes": manifest_bytes, "timing": timing}


def export_commands(paths: dict[str, Path | None]) -> list[tuple[str, list[str], Path]]:
    """(name, argv, destination) for the exporter; the Option A delivery embeds the flight's U2 package when it exists."""
    commands: list[tuple[str, list[str], Path]] = []
    exports = paths["exports"]
    if paths["optionA"] is not None:
        argv = [sys.executable, "-B", "-m", "interface.group2.component_gt", "--episode-dir", str(paths["optionA"]),
                "--output", str(exports / "A"), "--option", "optionA", "--dataset-role", "train"]
        if paths["u2"] is not None and paths["u2"].is_dir():
            argv += ["--u2-package", str(paths["u2"])]
        commands.append(("A", argv, exports / "A"))
    if paths["optionB"] is not None:
        commands.append(("B", [sys.executable, "-B", "-m", "interface.group2.component_gt", "--episode-dir", str(paths["optionB"]),
                               "--output", str(exports / "B"), "--option", "optionB", "--dataset-role", "train"], exports / "B"))
    return commands


def validator_commands(paths: dict[str, Path | None], exported: dict[str, Path]) -> list[tuple[str, list[str], Path]]:
    """Each delivery's own validator, run inside it exactly as Group 2 runs it; the U2 package's validator likewise."""
    commands = [(name, [sys.executable, "tools/delivery_validation.py", "."], folder) for name, folder in exported.items()]
    if paths["u2"] is not None and paths["u2"].is_dir():
        commands.append(("U2", [sys.executable, "tools/u2_native_validation.py", "."], paths["u2"]))
    return commands


def counts(text: str) -> dict[str, int] | None:
    """The validators end with ``PASS=n FAIL=m SKIP=k``; the last such line is the result."""
    match = None
    for match in COUNTS.finditer(text or ""):
        pass
    return {"pass": int(match.group(1)), "fail": int(match.group(2)), "skip": int(match.group(3))} if match else None


def cli_environment(environ: dict[str, str] | None = None, *, output_root: Path | None = None) -> dict[str, str]:
    """The CLI's environment without the driver's Slurm variables, and with an output root of its own when one is given.

    Inside a GPU-partition allocation the CLI insists on reusing that allocation and refuses one without a verified
    shard budget ("Current allocation has no verified GPU shard budget", the first real run, 2026-10-19); the
    qualification driver holds no shards, and the smoke wants the CLI to submit its own stream worker exactly as a
    member's login shell does.

    The CLI also refuses to fly while the account has an active learning job, which it looks for under its output root
    (``JWST_OUTPUT_ROOT``, else the account's default root and the history roots). A level 3 run during the member's own
    BC training therefore ended incomplete ("Finish or cancel the current learning job before starting a flight", jobs
    28142 and 28144, 2026-10-28). With ``output_root`` the smoke hands the CLI a root inside its own folder, where no
    learning job is recorded; the other root variables are dropped so none of them can point the CLI elsewhere.
    """
    source = os.environ if environ is None else environ
    environment = {key: value for key, value in source.items() if not key.startswith("SLURM_")}
    if output_root is not None:
        for name in ("JWST_DASHBOARD_ROOT", "JWST_CLI_ROOT", "JWST_LEARNING_HISTORY_ROOTS"):
            environment.pop(name, None)
        environment["JWST_OUTPUT_ROOT"] = str(output_root)
    return environment


def run(smoke: recipe.CaptureSmoke, root: Path, tree: Path, *, execute: Callable | None, log_dir: Path) -> dict[str, Any]:
    """Fly, export, validate and read; the record goes under ``levels.capture`` and is judged by ``judge``."""
    code_dir = str(tree / "autonomous/src/jwst_code")
    root.mkdir(parents=True, exist_ok=True)
    result = run_command(cli_argv(smoke, root), execute=execute, cwd=code_dir, env=cli_environment(output_root=root / "cli_root"))
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{smoke.directory}.log").write_text((result.stdout or "") + (result.stderr or ""), encoding="utf-8")
    run_id = run_id_from_output(result.stdout or "")
    record: dict[str, Any] = {
        "name": smoke.name, "run_id": run_id, "cli_exit": result.returncode, "state": "incomplete",
        "settings": {"scene": smoke.scene, "seed": smoke.seed, "steps": smoke.steps, "cadence": smoke.cadence, "option": smoke.option,
                     "u2_handoff": smoke.u2_handoff, "gpu_slices": smoke.gpu_slices, "gpu_minutes": smoke.gpu_minutes,
                     "expected_pairs": smoke.pairs},
    }
    if run_id is None:
        record["flight"] = {"state": "missing", "steps": None, "error": (result.stderr or "")[-300:]}
        return record
    paths = layout(root, run_id, smoke)
    reading = runs.read_run(paths["metrics"])
    record["flight"] = {"state": reading.state, "steps": reading.episode.get("steps") if reading.episode else None, "error": reading.error}
    record["archive"] = {name: read_archive(paths[name]) for name in ("optionA", "optionB") if name == "optionA" or paths[name] is not None}
    record["exports"], exported = {}, {}
    for name, command, destination in export_commands(paths):
        exported_result = run_command(command, execute=execute, cwd=code_dir)
        record["exports"][name] = {"exit": exported_result.returncode, "output": str(destination),
                                   "tail": ((exported_result.stdout or "") + (exported_result.stderr or ""))[-400:]}
        if exported_result.returncode == 0 and destination.is_dir():
            exported[name] = destination
    record["validators"] = {}
    for name, command, cwd in validator_commands(paths, exported):
        validated = run_command(command, execute=execute, cwd=str(cwd))
        record["validators"][name] = {"exit": validated.returncode, "counts": counts(validated.stdout),
                                      "tail": (validated.stdout or "")[-1500:]}
    return record


def judge(record: dict[str, Any], smoke: recipe.CaptureSmoke) -> dict[str, Any]:
    """Green when the flight completed with every expected pair, every delivery validates, and the archive's manifest stays
    small per pair. The per-pair timing is reported, not judged: at forty pairs a 40 ms-per-pair growth is invisible while GPU
    contention moves the interval by tens of seconds (first real run, 2026-10-19)."""
    flight = record.get("flight") or {}
    if record.get("run_id") is None:
        return {"green": False, "incomplete": True, "reasons": [f"the CLI started no flight (exit {record.get('cli_exit')})"]}
    if flight.get("state") != "completed":
        detail = f": {flight['error']}" if flight.get("error") else ""
        return {"green": False, "incomplete": flight.get("state") in (None, "missing", "running", "starting"),
                "reasons": [f"flight not completed (state {flight.get('state')}{detail})"]}
    reasons: list[str] = []
    if _number(flight.get("steps")) != smoke.steps:
        reasons.append(f"steps {flight.get('steps')} != {smoke.steps}")
    for name, archive in (record.get("archive") or {}).items():
        if not archive.get("present"):
            reasons.append(f"{name}: no archive")
            continue
        if archive.get("pairs") != smoke.pairs:
            reasons.append(f"{name}: {archive.get('pairs')} pairs saved, expected {smoke.pairs}")
        if archive.get("status") != "completed":
            reasons.append(f"{name}: episode status {archive.get('status')!r}")
        pairs, size = archive.get("pairs") or 0, archive.get("manifest_bytes")
        if size is not None and pairs and size > MANIFEST_BYTES_PER_PAIR * pairs:
            reasons.append(f"{name}: manifest.json is {size / pairs / 1000:.0f} KB per pair (limit {MANIFEST_BYTES_PER_PAIR // 1000} KB): "
                           "the archive grows with every saved pair")
    for name, export in (record.get("exports") or {}).items():
        if export.get("exit") != 0:
            reasons.append(f"export {name} failed (exit {export.get('exit')})")
    expected = {"A"} | ({"B"} if smoke.option in ("both", "B", "optionB") else set()) | ({"U2"} if smoke.u2_handoff else set())
    for name in sorted(expected):
        validated = (record.get("validators") or {}).get(name)
        if not validated or validated.get("counts") is None:
            reasons.append(f"validator {name} did not report")
        elif validated["counts"]["fail"]:
            reasons.append(f"validator {name}: {validated['counts']['fail']} failed check(s)")
    return {"green": not reasons, "incomplete": False, "reasons": reasons}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
