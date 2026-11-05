#!/usr/bin/env python3
"""Read the scheduler's accounting for the shared team card and write the tables the recurring GPU windows are booked from (plan section 8.2).

Three tables and a sidecar: one row per GPU job on the team-card partitions, one row per account and job name with its slice-hours and shapes, and the mean slices in use for every weekday and hour across the period. Nothing is estimated: every value is summed from `sacct` rows.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

FIELDS = "JobID,User,Account,JobName,Partition,State,Start,End,ElapsedRaw,AllocTRES"
SHARD = re.compile(r"gres/shard:([^=,]+)=(\d+)")


def knobs() -> dict[str, object]:
    """Accounts, partitions and card size; each is an environment knob with a documented default."""
    return {
        "accounts": os.environ.get("DT_WINDOW_ACCOUNTS", "digital_twin,benchmark,autonomous").split(","),
        "partitions": os.environ.get("DT_WINDOW_PARTITIONS", "batch,interactive,long").split(","),
        "card_slices": int(os.environ.get("DT_WINDOW_CARD_SLICES", "32")),
        "shard_type": os.environ.get("DT_WINDOW_SHARD_TYPE", "user"),
    }


def parse_time(text: str) -> dt.datetime | None:
    """A sacct timestamp, or None for Unknown or None."""
    return None if text in {"Unknown", "None", ""} else dt.datetime.fromisoformat(text)


def read_jobs(start: str, end: str, settings: dict[str, object]) -> list[dict[str, object]]:
    """GPU jobs on the team-card partitions of the configured accounts that ran inside the period."""
    command = ["sacct", "-a", "-X", "-n", "-P", "-S", start, "-E", end, "-A", ",".join(settings["accounts"]), "-o", FIELDS]
    out = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    jobs = []
    for line in out.splitlines():
        job, _user, account, name, partition, state, began, ended, elapsed, tres = line.split("|")
        shards = SHARD.search(tres)
        if not shards or shards.group(1) != settings["shard_type"] or partition not in settings["partitions"] or parse_time(began) is None:
            continue
        jobs.append({"job": job, "account": account, "name": name, "partition": partition, "state": state.split()[0], "start": began, "end": ended, "elapsed_s": int(elapsed or 0), "shards": int(shards.group(2))})
    return jobs


def workloads(jobs: list[dict[str, object]]) -> list[dict[str, object]]:
    """One row per account and job name, ordered by slice-hours."""
    groups: dict[tuple[str, str], list[dict[str, object]]] = collections.defaultdict(list)
    for job in jobs:
        groups[(job["account"], job["name"])].append(job)
    rows = []
    for (account, name), members in groups.items():
        elapsed = sorted(j["elapsed_s"] for j in members)
        shards = collections.Counter(j["shards"] for j in members)
        rows.append({
            "account": account, "name": name, "jobs": len(members), "completed": sum(j["state"] == "COMPLETED" for j in members),
            "slice_hours": round(sum(j["shards"] * j["elapsed_s"] for j in members) / 3600, 3),
            "shards_mode": shards.most_common(1)[0][0], "shards_max": max(shards), "partitions": ";".join(sorted({j["partition"] for j in members})),
            "elapsed_median_min": round(statistics.median(elapsed) / 60, 2), "elapsed_max_min": round(elapsed[-1] / 60, 2),
        })
    return sorted(rows, key=lambda r: -r["slice_hours"])


def occupancy(jobs: list[dict[str, object]], start: dt.datetime, end: dt.datetime) -> list[dict[str, object]]:
    """Mean slices in use per weekday and hour, over every hour of the period, split by account."""
    hours = int((end - start).total_seconds() // 3600)
    per_hour = collections.defaultdict(lambda: collections.defaultdict(float))
    for job in jobs:
        began = max(parse_time(job["start"]), start)
        finished = min(parse_time(job["end"]) or end, end)
        cursor = began
        while cursor < finished:
            bucket = cursor.replace(minute=0, second=0, microsecond=0)
            step_end = min(bucket + dt.timedelta(hours=1), finished)
            per_hour[bucket][job["account"]] += job["shards"] * (step_end - cursor).total_seconds() / 3600
            cursor = step_end
    counts = collections.Counter()
    sums = collections.defaultdict(lambda: collections.defaultdict(float))
    for index in range(hours):
        bucket = start + dt.timedelta(hours=index)
        key = (bucket.strftime("%a"), bucket.hour)
        counts[key] += 1
        for account, value in per_hour.get(bucket, {}).items():
            sums[key][account] += value
    accounts = sorted({j["account"] for j in jobs})
    order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    rows = []
    for day, hour in sorted(counts, key=lambda k: (order.index(k[0]), k[1])):
        row = {"weekday": day, "hour": hour, "samples": counts[(day, hour)]}
        for account in accounts:
            row[f"slices_{account}"] = round(sums[(day, hour)][account] / counts[(day, hour)], 3)
        row["slices_total"] = round(sum(row[f"slices_{a}"] for a in accounts), 3)
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Rows to CSV through a temporary file."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", required=True, help="period start, local time, YYYY-MM-DDTHH:MM")
    parser.add_argument("--end", required=True, help="period end, local time, YYYY-MM-DDTHH:MM")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    settings = knobs()
    start, end = dt.datetime.fromisoformat(args.start), dt.datetime.fromisoformat(args.end)
    print(f"reading sacct {args.start} to {args.end} accounts={settings['accounts']} partitions={settings['partitions']} shard_type={settings['shard_type']}", flush=True)
    jobs = read_jobs(args.start, args.end, settings)
    if not jobs:
        raise SystemExit("sacct returned no GPU jobs for the period; refusing to write empty tables")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"team_card_{start:%Y%m%d}_{end:%Y%m%d}"
    table = occupancy(jobs, start, end)
    write_csv(args.out_dir / f"{stem}_jobs.csv", jobs)
    write_csv(args.out_dir / f"{stem}_workloads.csv", workloads(jobs))
    write_csv(args.out_dir / f"{stem}_occupancy.csv", table)
    total = {a: round(sum(j["shards"] * min(j["elapsed_s"], (end - start).total_seconds()) for j in jobs if j["account"] == a) / 3600, 1) for a in settings["accounts"]}
    sidecar = {
        "schema": "dt-gpu-window-ledger-v1", "command": " ".join(["tools/gpu_window_ledger.py", *(sys.argv[1:] if argv is None else argv)]), "shard_type": settings["shard_type"],
        "period": [args.start, args.end], "hours": int((end - start).total_seconds() // 3600), "card_slices": settings["card_slices"],
        "accounts": settings["accounts"], "partitions": settings["partitions"], "jobs": len(jobs), "slice_hours_by_account": total,
        "mean_slices_in_use": round(statistics.mean(r["slices_total"] for r in table), 3),
        "retrieved_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    (args.out_dir / f"{stem}.sidecar.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {stem} jobs={len(jobs)} slice_hours={total} mean_slices_in_use={sidecar['mean_slices_in_use']} of {settings['card_slices']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
