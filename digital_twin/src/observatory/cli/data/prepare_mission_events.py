"""Extract published maneuver tables and dated mission updates into audited events."""

import argparse
import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, sha256
from observatory.inputs import fetch

p = argparse.ArgumentParser()
p.add_argument("--attempt", required=True, type=Path)
a = p.parse_args()
root = a.attempt / "inputs/mission_design"
pdf = root / "jwst_operations_2022.pdf"
page = root / "roman_mcc1.html"
paper = fetch(
    "https://ntrs.nasa.gov/api/citations/20220010259/downloads/Final%20AAS_22-611%20Flight%20Dynamics%20Planning%20and%20Operations%20Support%20for%20the%20JWST%20Mission.pdf",
    pdf,
    {"license": "NASA NTRS Public Use Permitted", "citation": "NASA NTRS 20220010259, AAS 22-611"},
)
blog = fetch(
    "https://science.nasa.gov/blogs/roman/2026/08/31/nasas-roman-completes-first-mid-course-correction-burn/",
    page,
    {"purpose": "MCC-1 reported start and approximate duration; no published impulse"},
)
text_path = pdf.with_suffix(".txt")
subprocess.run(["pdftotext", "-layout", str(pdf), str(text_path)], check=True)
text = text_path.read_text()
events = []


def add(name, date, duration, impulse, table, **extra):
    start = datetime.fromisoformat(date).replace(tzinfo=UTC)
    events.append(
        {
            "body": "JWST",
            "name": name,
            "start_utc": start.isoformat().replace("+00:00", "Z"),
            "end_utc": (start + timedelta(seconds=float(duration))).isoformat().replace("+00:00", "Z"),
            "delta_v_m_s": float(impulse) / 100,
            "published_duration_s": float(duration),
            "source_url": paper["url"],
            "source_sha256": paper["sha256"],
            "source_table": table,
            "start_time_resolution_s": 60,
            "impulse_kind": "published achieved total velocity increment",
            "kind": "finite-duration engineering reconstruction; published timing rounded to minutes, direction requires inference",
            "fit_padding_s": 3600.0,
            **extra,
        }
    )


momentum = text.split("Table 3. History of momentum unloads", 1)[1].split("\f", 1)[0]
for match in re.finditer(r"(MU-\d+)\s+(\d{4}-\d\d-\d\d\s+\d\d:\d\d)\s+([\d.]+)\s+([\d.]+)", momentum):
    add(*match.groups(), table=3)
station = text.split("Table 6. Summary of station-keeping maneuvers", 1)[1].split("POST-LAUNCH", 1)[0]
for match in re.finditer(r"(SK-\d+)\s+(\d{4}-\d\d-\d\d\s+\d\d:\d\d)(.*?)(?=SK-\d+|\Z)", station, re.S):
    name, date, tail = match.groups()
    numbers = re.findall(r"(?<![A-Za-z])\d+\.\d+", tail)
    if len(numbers) != 4:
        raise ValueError(f"ambiguous stationkeeping table row: {match.group()}")
    add(
        name,
        date,
        numbers[0],
        numbers[2],
        table=6,
        planned_delta_v_m_s=float(numbers[1]) / 100,
        reported_performance_percent=float(numbers[3]),
        source_caveat="Achieved net impulse includes additional safe-mode firings where discussed by the source; their individual force profiles are unresolved.",
    )
html = page.read_text()
paragraph = re.search(r"<p[^>]*>At (\d\d?:\d\d) ([ap])\.m\. EDT, Roman began an approximately (\d+)-minute mid-course correction burn[^<]*</p>", html)
if paragraph is None:
    raise ValueError("Roman mission update no longer matches its retained timing statement")
clock, meridiem, duration = paragraph.groups()
date = re.search(r"/blogs/roman/(\d{4})/(\d\d)/(\d\d)/", blog["url"]).groups()
local = datetime.strptime("-".join(date) + " " + clock + meridiem.upper() + "M", "%Y-%m-%d %I:%M%p").replace(tzinfo=ZoneInfo("America/New_York"))
start = local.astimezone(UTC)
events.append(
    {
        "body": "Roman",
        "name": "MCC-1",
        "start_utc": start.isoformat().replace("+00:00", "Z"),
        "end_utc": (start + timedelta(minutes=float(duration))).isoformat().replace("+00:00", "Z"),
        "published_duration_s": float(duration) * 60,
        "duration_kind": "approximate press-update duration, not telemetry",
        "source_url": blog["url"],
        "source_sha256": blog["sha256"],
        "impulse_kind": "not published; estimate from reference velocity increment",
        "kind": "engineering estimate combining reported burn timing with a separately identified Horizons predicted-trajectory impulse",
        "fit_padding_s": 3600.0,
        "source_caveat": "Horizons header identifies predicted trajectory segments; a fit is not a reconstruction from post-burn tracking or telemetry.",
    }
)
if not events or len({(x["body"], x["name"]) for x in events}) != len(events):
    raise ValueError("empty or duplicate published mission events")
output = a.attempt / "outputs/mission/published_events.json"
atomic_json(
    output,
    {
        "schema": "observatory-published-events-v1",
        "events": events,
        "sources": [paper, blog],
        "extractor_sha256": sha256(__file__),
        "text_sha256": sha256(text_path),
        "cleaning": "Parse all rows in the two named tables, convert cm/s to m/s, and convert the dated EDT announcement to UTC. No rows selected by inferred maneuver size.",
    },
)
print(f"Published mission events ready count={len(events)} output={output}", flush=True)
