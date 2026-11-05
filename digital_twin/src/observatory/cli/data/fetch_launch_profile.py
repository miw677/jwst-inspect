"""Retain the published nominal ascent profile and pad location behind the VERITAS recorded launch, and check the engineering pin against their text."""

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, knob, sha256, utc
from observatory.inputs import fetch

# one row of the guide's sequence-of-events table: time (s), altitude (km), inertial velocity (km/s), event text
ROW = re.compile(r"^\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([A-Za-z].*?)\s*$")
GEO = re.compile(r'class="geo">\s*(-?[\d.]+);\s*(-?[\d.]+)\s*<')


def extract_events(text, figure_caption, first_event):
    """Read the time, altitude and velocity rows that precede the named figure caption in the layout-preserved text."""
    lines = text.splitlines()
    caption = next((index for index, line in enumerate(lines) if figure_caption in line), None)
    if caption is None:
        raise ValueError(f"figure caption {figure_caption!r} not found; the retained text layout changed")
    rows = []
    for line in lines[max(0, caption - 60) : caption]:
        match = ROW.match(line)
        if match is None:
            continue
        rows.append(
            {
                "time_s": float(match.group(1)),
                "altitude_km": float(match.group(2)),
                "velocity_km_s": float(match.group(3)),
                "event": re.sub(r"\s+", " ", match.group(4)),
            }
        )
    if not rows or rows[0]["event"] != first_event:
        raise ValueError(f"sequence-of-events table before {figure_caption!r} did not start with {first_event!r}: {rows[:1]}")
    times = [row["time_s"] for row in rows]
    if times != sorted(times) or len(set(times)) != len(times):
        raise ValueError("sequence-of-events times are not strictly increasing")
    return rows


def extract_pad(html):
    """Read the pad coordinates from the retained page's geo microformat."""
    match = GEO.search(html)
    if match is None:
        raise ValueError("pad page lacks a geo microformat; the retained page layout changed")
    return {"latitude_deg": float(match.group(1)), "longitude_deg": float(match.group(2))}


def main(root):
    started = time.perf_counter()
    launch = json.loads((study / "config/observatory/mission_sources.json").read_text())["VERITAS"]["launch"]
    profile_source = launch["profile"]["source"]
    pad_source = launch["site"]["source"]
    directory = root / "inputs/veritas/launch"
    pdf = directory / "delta_iv_payload_planners_guide_2007.pdf"
    record = fetch(profile_source["url"], pdf, {"role": "launch vehicle payload planners guide with the nominal ascent sequence of events"})
    if record["sha256"] != profile_source["sha256"]:
        raise ValueError(f"guide bytes differ from the pin: retrieved {record['sha256']} pinned {profile_source['sha256']}")
    if shutil.which("pdftotext") is None:
        raise RuntimeError("pdftotext is required to read the guide table")
    text_path = directory / "delta_iv_payload_planners_guide_2007.txt"
    subprocess.run(["pdftotext", "-layout", str(pdf), str(text_path)], check=True, stderr=subprocess.DEVNULL)
    events = extract_events(text_path.read_text(), profile_source["figure"], profile_source["first_event"])
    pinned = launch["profile"]["events"]
    if events != pinned:
        raise ValueError(f"pinned ascent events differ from the guide text: guide={events} pinned={pinned}")
    page = directory / "slc37_pad.html"
    # the encyclopedia refuses the library's default agent string; a descriptive agent is the documented requirement of its access policy
    agent = {"User-Agent": knob("OBS_FETCH_USER_AGENT", "jwst-inspect-observatory/1.0 (digital twin data recipe; contact apmc5)")}
    pad_record = fetch(pad_source["url"], page, {"role": "launch pad coordinates"}, headers=agent)
    pad = extract_pad(page.read_text(errors="replace"))
    pinned_pad = {key: launch["site"][key] for key in ("latitude_deg", "longitude_deg")}
    if pad != pinned_pad:
        raise ValueError(f"pinned pad coordinates differ from the retained page: page={pad} pinned={pinned_pad}")
    manifest = {
        "status": "complete",
        "profile": {"source": {**profile_source, "record": record}, "events": events, "text_sha256": sha256(text_path)},
        "site": {"source": {**pad_source, "record": pad_record}, **pad},
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "implementation_sha256": sha256(__file__),
        "created_at": utc(),
        "elapsed_s": time.perf_counter() - started,
        "scope": "published nominal event table and pad position only; the ascent between events is reconstructed by ascent_record.py and labelled as such",
    }
    atomic_json(directory / "manifest.json", manifest)
    print(
        f"VERITAS launch profile retained events={len(events)} final_time_s={events[-1]['time_s']} final_altitude_km={events[-1]['altitude_km']} final_velocity_km_s={events[-1]['velocity_km_s']} pad={pad} elapsed_s={manifest['elapsed_s']:.2f} manifest={directory / 'manifest.json'}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    main(parser.parse_args().attempt)
