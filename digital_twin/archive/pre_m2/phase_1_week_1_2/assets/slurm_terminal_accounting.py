#!/usr/bin/env python3
"""Terminal Slurm accounting for one Phase 1 run, written by a dependent job after the parent has exited.

A job cannot account for itself. Everything the parent records about its own allocation is measured while it is
still RUNNING: the exit code does not exist yet, MaxRSS is whatever the sampler has seen so far, and a parent
killed by the time limit or the out-of-memory handler writes nothing at all, which is precisely the case a
reviewer most needs the record for. Slurm's own accounting database has the terminal numbers, but only after the
job leaves the queue, so this script runs as a separate job submitted with --dependency=afterany at submission
time: it waits for the parent's state to become terminal and then reduces `sacct --json` into one record covering
the parent, its batch and extern steps, and every srun step the run launched.

The record lands beside the bundle rather than inside the run tree. The run tree's final manifest and SHA256SUMS
are built before the parent exits, so a file written into the tree afterwards would be an unlisted path in a
verified bundle. Instead this record cites the bundle digest and the release index digest, binding to the release
in the only direction that is sound after the fact, and promote.sh reads it: a run whose parent job did not exit
cleanly cannot be promoted on the strength of a packaging report the parent wrote before it died.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import traceback
import time
from pathlib import Path

TERMINAL_STATES = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED",
                   "BOOT_FAIL", "DEADLINE", "REVOKED", "SPECIAL_EXIT"}
CLEAN_STATES = {"COMPLETED"}
TABLE_FORMAT = ("JobID,JobName,State,ExitCode,DerivedExitCode,Elapsed,TotalCPU,CPUTime,MaxRSS,MaxVMSize,"
                "ReqTRES,AllocTRES,Start,End,NodeList,ConsumedEnergy,MaxDiskRead,MaxDiskWrite")


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sacct_json(job_id):
    """Return sacct's own JSON for one job id, or None when sacct is unavailable or fails."""
    res = subprocess.run(["sacct", "-j", str(job_id), "--json"], capture_output=True, text=True)
    if res.returncode != 0 or not res.stdout.strip():
        return None
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError:
        return None


def tres_map(entries):
    """Flatten one sacct TRES list into {name: count}, keeping the gres/gpu rows the GPU accounting lives in."""
    out = {}
    for entry in entries or []:
        key = entry.get("type", "")
        if entry.get("name"):
            key = f"{key}/{entry['name']}"
        out[key] = entry.get("count")
    return out


def state_list(node):
    """Return the state strings of a job or step.

    sacct's JSON gives the same field three shapes, and they are not interchangeable within one payload: under
    data_parser v0.0.40 a job carries {"current": ["FAILED"], "reason": "None"} while its steps carry a bare
    ["FAILED"], and older parsers carry a plain string. Reading a step's list as if it were the job's dict is
    what made this script die on its own AttributeError, and because it dies before writing anything, the
    symptom was a missing accounting artifact rather than an error anyone read.
    """
    if node is None:
        return []
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return state_list(node.get("current"))
    if isinstance(node, (list, tuple, set)):
        return [state if isinstance(state, str) else str(state) for state in node]
    return [str(node)]


def state_reason(node):
    """The reason string when the payload carries one; a bare state list carries no reason."""
    return (node or {}).get("reason", "") if isinstance(node, dict) else ""


def return_code(node):
    """Return the integer exit status of a job or step, or None when Slurm never set one (a signalled job)."""
    number = ((node or {}).get("return_code") or {}).get("number")
    return number if ((node or {}).get("return_code") or {}).get("set") else (None if number is None else number)


def signal_name(node):
    return (((node or {}).get("signal") or {}).get("name")) or ""


def step_rows(job):
    """One row per accounted step: the batch shell, the extern container, and every srun step the run launched."""
    rows = []
    for step in job.get("steps", []) or []:
        ident = step.get("step", {}) or {}
        stats = step.get("statistics", {}) or {}
        rows.append({
            "step_id": ident.get("id") if not isinstance(ident.get("id"), dict) else ident.get("id", {}).get("job_step"),
            "step_name": ident.get("name", ""),
            "state": state_list(step.get("state")),
            "exit_code": return_code(step.get("exit_code")),
            "signal": signal_name(step.get("exit_code")),
            "elapsed_s": (step.get("time", {}) or {}).get("elapsed"),
            "total_cpu_s": ((step.get("time", {}) or {}).get("total") or {}).get("seconds"),
            "nodes": (step.get("nodes", {}) or {}).get("range", ""),
            "tasks": (step.get("tasks", {}) or {}).get("count"),
            "max_rss_bytes": tres_map(((step.get("tres", {}) or {}).get("requested", {}) or {}).get("max")).get("mem"),
            "max_vmem_bytes": tres_map(((step.get("tres", {}) or {}).get("requested", {}) or {}).get("max")).get("vmem"),
            "disk_read_bytes": tres_map(((step.get("tres", {}) or {}).get("requested", {}) or {}).get("max")).get("fs/disk"),
            "consumed_energy_j": tres_map(((step.get("tres", {}) or {}).get("consumed", {}) or {}).get("max")).get("energy"),
            "cpu_utilization": stats.get("CPU", {}) if isinstance(stats.get("CPU"), dict) else {},
            "allocated_tres": tres_map((step.get("tres", {}) or {}).get("allocated")),
        })
    return rows


def wait_for_terminal(job_id, timeout_s, poll_s, log):
    """Poll sacct until the parent's state leaves the running set, and return (payload, waited_s, states)."""
    waited = 0.0
    while True:
        payload = sacct_json(job_id)
        jobs = (payload or {}).get("jobs") or []
        states = state_list(jobs[0].get("state")) if jobs else []
        if states and all(s in TERMINAL_STATES for s in states):
            return payload, round(waited, 1), states
        if waited >= timeout_s:
            log(f"job {job_id} still reads {states or 'no accounting row'} after {waited:.0f}s; recording the non-terminal state rather than waiting further")
            return payload, round(waited, 1), states
        time.sleep(poll_s)
        waited += poll_s


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job-id", required=True, help="the parent job whose terminal accounting is wanted")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--p1-root", default=os.environ.get("DT_P1_P1_ROOT", "/data/groups/digital_twin/phase_1_week_1_2"))
    ap.add_argument("--timeout-s", type=float, default=float(os.environ.get("DT_P1_ACCOUNTING_TIMEOUT_S", 900)),
                    help="how long to wait for the accounting database to report a terminal state; the default covers the usual slurmdbd lag with room to spare")
    ap.add_argument("--poll-s", type=float, default=10.0)
    args = ap.parse_args()

    p1_root = Path(args.p1_root)
    run_root = p1_root / "runs" / args.run_id
    bundles = p1_root / "bundles"
    bundles.mkdir(parents=True, exist_ok=True)
    out_path = bundles / f"phase1_{args.run_id}.slurm_accounting.json"
    table_path = bundles / f"phase1_{args.run_id}.slurm_accounting.txt"
    lines = []

    def log(message):
        line = f"[{utc_now()}] {message}"
        lines.append(line)
        print(line, flush=True)

    log(f"terminal accounting for parent job {args.job_id}, run {args.run_id}")
    payload, waited_s, states = wait_for_terminal(args.job_id, args.timeout_s, args.poll_s, log)
    jobs = (payload or {}).get("jobs") or []
    job = jobs[0] if jobs else {}
    table = subprocess.run(["sacct", "-j", str(args.job_id), "-P", "--format", TABLE_FORMAT], capture_output=True, text=True)

    def write(payload_record):
        """Land the record atomically. Called twice: once as soon as it exists, once with the closing log."""
        tmp_path = Path(str(out_path) + ".tmp")
        tmp_path.write_text(json.dumps(payload_record, indent=2, default=str))
        os.replace(tmp_path, out_path)

    try:
        record = reduce_record(job, states, steps_of=step_rows, table=table,
                               meta=(payload or {}).get("meta", {}), args=args, run_root=run_root,
                               bundles=bundles, waited_s=waited_s, lines=lines)
    except Exception as error:
        # The reduction reads a schema Slurm is free to change between versions, and an exception here used to
        # leave no artifact at all: the accounting job failed alone in its own log while the run it was
        # accounting for looked fine. A record that says it could not read the payload is worth far more than
        # no record, because promote.sh refuses on it and the raw table below is still enough to review by hand.
        log(f"reducing the sacct payload failed: {error!r}; recording the failure rather than leaving no record")
        record = {
            "schema": "slurm_terminal_accounting_v1", "run_id": args.run_id, "parent_job_id": str(args.job_id),
            "accounting_job_id": os.environ.get("SLURM_JOB_ID", ""), "recorded_utc": utc_now(),
            "waited_for_terminal_s": waited_s, "state": states, "terminal": False, "clean_exit": False,
            "parse_error": {"error": repr(error), "traceback": traceback.format_exc()},
            "sacct_table": table.stdout, "sacct_meta": (payload or {}).get("meta", {}),
            "run_tree_present": run_root.exists(), "steps": [], "non_clean_steps": [], "log": lines,
        }
        write(record)
        log(f"written {out_path} with a parse failure recorded")
        record["log"] = lines
        write(record)
        return 1

    steps = record["steps"]
    non_clean_steps = record["non_clean_steps"]
    parent_exit, derived_exit = record["exit_code"], record["derived_exit_code"]
    terminal, clean = record["terminal"], record["clean_exit"]
    write(record)
    log(f"parent job {args.job_id} state {','.join(states) or 'unknown'}, exit {parent_exit}, derived exit {derived_exit}, elapsed {record['elapsed_s']}s, "
        f"queue wait {record['queue_wait_s']}s, total cpu {record['total_cpu_s']}s, peak step RSS {record['max_step_rss_bytes'] / 1e9:.2f} GB over {len(steps)} accounted step(s), "
        f"{len(non_clean_steps)} step(s) not clean, clean_exit {clean}")
    log(f"written {out_path}")
    table_path.write_text(f"# terminal sacct for parent job {args.job_id}, run {args.run_id}, recorded {utc_now()}\n{table.stdout}")
    record["log"] = lines
    write(record)
    # The accounting job succeeds when it recorded the parent honestly; a failed parent is a finding, not a
    # failure of this job, and promote.sh is where a non-clean exit stops a release.
    return 0 if terminal else 1


def reduce_record(job, states, steps_of, table, meta, args, run_root, bundles, waited_s, lines):
    """One accounting record out of one sacct payload: the parent, its steps, and what it binds to."""
    steps = steps_of(job)
    time_node = job.get("time", {}) or {}
    parent_exit = return_code(job.get("exit_code"))
    derived_exit = return_code(job.get("derived_exit_code"))
    terminal = bool(states) and all(s in TERMINAL_STATES for s in states)
    clean = terminal and set(states) <= CLEAN_STATES and parent_exit in (0, None) and derived_exit in (0, None)
    non_clean_steps = [row for row in steps if not (set(row["state"]) <= CLEAN_STATES and row["exit_code"] in (0, None))]

    bundle = bundles / f"phase1_{args.run_id}.tar.gz"
    release_index = bundles / f"phase1_{args.run_id}.release_index.json"
    gate = bundles / f"phase1_{args.run_id}.release_gate.json"
    record = {
        "schema": "slurm_terminal_accounting_v1",
        "run_id": args.run_id,
        "parent_job_id": str(args.job_id),
        "accounting_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "recorded_utc": utc_now(),
        "waited_for_terminal_s": waited_s,
        "state": states,
        "terminal": terminal,
        "clean_exit": clean,
        "exit_code": parent_exit,
        "derived_exit_code": derived_exit,
        "signal": signal_name(job.get("exit_code")),
        "state_reason": state_reason(job.get("state")),
        "elapsed_s": time_node.get("elapsed"),
        "time_limit_min": ((time_node.get("limit") or {}).get("number")),
        "total_cpu_s": (time_node.get("total") or {}).get("seconds"),
        "user_cpu_s": (time_node.get("user") or {}).get("seconds"),
        "system_cpu_s": (time_node.get("system") or {}).get("seconds"),
        "submit_epoch": time_node.get("submission"),
        "start_epoch": time_node.get("start"),
        "end_epoch": time_node.get("end"),
        "queue_wait_s": (time_node.get("start") - time_node.get("submission")) if time_node.get("start") and time_node.get("submission") else None,
        "nodes": job.get("nodes", ""),
        "partition": job.get("partition", ""),
        "qos": job.get("qos", ""),
        "user": job.get("user", ""),
        "job_name": job.get("name", ""),
        "requested_tres": tres_map((job.get("tres", {}) or {}).get("requested")),
        "allocated_tres": tres_map((job.get("tres", {}) or {}).get("allocated")),
        "used_gres": job.get("used_gres", ""),
        "steps": steps,
        # Keyed by id as well as name because a run launches dozens of srun steps that sacct all names "bash";
        # keying by name alone kept one of them and silently dropped the rest out of the record.
        "step_states": {f"{row['step_id']} {row['step_name']}".strip(): row["state"] for row in steps},
        "non_clean_steps": [{"step": row["step_name"] or str(row["step_id"]), "state": row["state"], "exit_code": row["exit_code"], "signal": row["signal"]} for row in non_clean_steps],
        "max_step_rss_bytes": max([row["max_rss_bytes"] for row in steps if row["max_rss_bytes"]] or [0]),
        "sacct_table": table.stdout,
        "sacct_meta": meta,
        "run_tree_present": run_root.exists(),
        "bundle": {"path": str(bundle), "present": bundle.exists(), "sha256": sha256_file(bundle) if bundle.exists() else ""},
        "release_index": {"path": str(release_index), "present": release_index.exists(), "sha256": sha256_file(release_index) if release_index.exists() else ""},
        "release_gate": {"path": str(gate), "present": gate.exists(), "sha256": sha256_file(gate) if gate.exists() else ""},
        "binding_direction": "this record cites the bundle and release index digests; nothing inside the verified bundle cites this record, because the manifest and SHA256SUMS are built before the parent exits and a file added to the tree afterwards would be an unlisted path in a verified bundle",
        "log": lines,
    }
    return record


if __name__ == "__main__":
    sys.exit(main())
