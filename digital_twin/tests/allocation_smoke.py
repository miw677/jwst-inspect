#!/usr/bin/env python
"""Prove that a pyxis container step runs inside the allocation this process already holds, taking no new slices.

Run from a JupyterHub batch profile terminal, or from inside any existing allocation:

    python tests/allocation_smoke.py

It reports the parent allocation, launches one container step with --overlap --jobid, and compares the device
the step sees against the device the parent was granted. Exit status is 0 only when the UUIDs agree.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dtlib import allocation, container, report  # noqa: F401 - container carries the step builder used below


def parse_uuids(text: str) -> list[str]:
    """Pull GPU UUIDs out of nvidia-smi -L output."""
    found = []
    for line in text.splitlines():
        marker = "UUID: "
        if marker in line:
            found.append(line.split(marker, 1)[1].rstrip(")").strip())
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=container.DEFAULT_IMAGE, help="container image to launch the step from")
    parser.add_argument("--timeout-s", type=float, default=900.0, help="wall-clock ceiling for the step, covering image import")
    parser.add_argument("--log", type=Path, default=Path("/data/scratch") / "allocation_smoke.log", help="where the step's full output is written")
    parser.add_argument("--report", type=Path, default=None, help="optional path for the JSON verdict")
    args = parser.parse_args(argv)

    stage = report.start("SMOKE", image=args.image.name, timeout_s=args.timeout_s, log=args.log)

    granted = allocation.detect()
    stage.step(
        phase="parent",
        job_id=granted.job_id or "absent",
        shards=granted.shards,
        slice_mib=granted.slice_mib,
        budget_mib=granted.budget_mib,
        cpus=granted.cpus,
        devices=len(granted.device_uuids),
    )
    stage.note("site helper says", budget=allocation.budget_from_helper())

    if not granted.in_allocation:
        report.blocked("SMOKE", "no_parent_allocation", hint="start from a JupyterHub batch profile so a step has a parent")
        return 2

    args.log.parent.mkdir(parents=True, exist_ok=True)
    try:
        step = container.run_step(
            ["nvidia-smi", "-L"],
            log_path=args.log,
            image=args.image,
            timeout_s=args.timeout_s,
            check=False,
        )
    except container.ContainerError as exc:
        report.blocked("SMOKE", "step_refused", detail=str(exc))
        return 3

    output = args.log.read_text(encoding="utf-8", errors="replace")
    step_uuids = parse_uuids(output)
    parent_uuids = [u for u in granted.device_uuids if u.startswith("GPU-")]
    agree = bool(step_uuids) and bool(parent_uuids) and set(step_uuids) <= set(parent_uuids)

    verdict = {
        "mode": step.mode,
        "returncode": step.returncode,
        "parent_job_id": granted.job_id,
        "parent_shards": granted.shards,
        "parent_budget_mib": granted.budget_mib,
        "parent_uuids": parent_uuids,
        "step_uuids": step_uuids,
        "uuids_agree": agree,
        "log": str(args.log),
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")

    if step.returncode != 0:
        stage.done("FAILED", returncode=step.returncode, log=args.log)
        return 4
    if not agree:
        stage.done("FAILED", reason="device_mismatch", parent=",".join(parent_uuids) or "none", step=",".join(step_uuids) or "none")
        return 5

    stage.done("MEASURED", mode=step.mode, devices_seen=len(step_uuids), uuids_agree=agree, took_new_slices="no")
    return 0


if __name__ == "__main__":
    sys.exit(main())
