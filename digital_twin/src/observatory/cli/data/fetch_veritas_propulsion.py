"""Retain the manufacturer monopropellant datasheet behind the VERITAS transfer engine and check the engineering pin against its text."""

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
from observatory.common import atomic_json, sha256, utc
from observatory.inputs import fetch

# one datasheet row per pinned engineering field: the row label, the SI value pattern, and the scale into SI; the value read is the one under the pinned column's header
ROWS = {
    "steady_state_thrust_n": ("Steady State Thrust", r"\(([\d.]+)\s*N\)", 1.0),
    "specific_impulse_s": ("Specific Impulse", r"([\d.]+) secs?", 1.0),
    "mass_kg": ("Mass", r"\(([\d.]+) kg\)", 1.0),
    "minimum_impulse_bit_ns": ("Minimum Impulse Bit", r"\(([\d.]+) mN-sec\)", 1e-3),
    "total_impulse_ns": ("Total Impulse", r"\(([\d,]+) N-sec\)", 1.0),
    "pulses": ("Pulses", r"(?<![\w.])(\d[\d,]*)(?![\w.])", 1.0),
    "valve_power_w": ("Valve Power", r"(\d+) watts", 1.0),
}
FEED = ("Feed Pressure", r"\(([\d.]+) – ([\d.]+) bar\)")
# the sheet's inch figures are its primary unit; two of its centimetre conversions disagree with them (9.4 in printed as 41.8 cm, 1.2 in as 5.3 cm)
GEOMETRY = ("Engine Length/Exit Diam", r"(?<![\d.])(\d*\.?\d+) in\b", 0.0254)
HEADER = "MONARC-1"


def row_lines(lines, label):
    """Return the line above the label and the label line; the layout renderer splits a table row across two lines with the first units line above."""
    for index, line in enumerate(lines):
        if re.search(r"\b" + re.escape(label) + r"\b", line):
            return (lines[index - 1] if index else ""), line
    raise ValueError(f"datasheet row {label!r} not found; the retained text layout changed")


def column_centres(lines):
    """Character centre of every engine column, read from the header line the layout renderer keeps aligned with the values below it."""
    header = next((line for line in lines if HEADER in line and line.count("MONARC") > 1), None)
    if header is None:
        raise ValueError("datasheet column header not found; the retained text layout changed")
    return {m.group(0): (m.start() + m.end()) / 2 for m in re.finditer(r"MONARC-[\w-]+", header)}


def in_column(candidates, centres, column):
    """The match whose centre lies nearest the pinned column's header centre, refused when another column's header is nearer."""
    if not candidates:
        return None
    match = min(candidates, key=lambda m: abs((m.start() + m.end()) / 2 - centres[column]))
    nearest = min(centres, key=lambda name: abs((match.start() + match.end()) / 2 - centres[name]))
    if nearest != column:
        raise ValueError(f"no value under the {column} column; the nearest value sits under {nearest}")
    return match


def extract(text, column=HEADER):
    """Read one engine column of the layout-preserved datasheet table into SI values."""
    lines = text.splitlines()
    centres = column_centres(lines)
    if column not in centres:
        raise ValueError(f"datasheet has no column {column}; columns: {sorted(centres)}")
    values = {}
    for key, (label, pattern, scale) in ROWS.items():
        candidates = [m for line in row_lines(lines, label) for m in re.finditer(pattern, line)]
        match = in_column(candidates, centres, column)
        if match is None:
            raise ValueError(f"datasheet value for {key} not found in its row")
        values[key] = round(float(match.group(1).replace(",", "")) * scale, 9)
    feed = in_column([m for line in row_lines(lines, FEED[0]) for m in re.finditer(FEED[1], line)], centres, column)
    above, label_line = row_lines(lines, GEOMETRY[0])
    length = in_column(list(re.finditer(GEOMETRY[1], above)), centres, column)
    exit_diameter = in_column(list(re.finditer(GEOMETRY[1], label_line)), centres, column)
    if feed is None or length is None or exit_diameter is None:
        raise ValueError("datasheet feed pressure or engine geometry values not found in their rows")
    values["feed_pressure_bar"] = [float(feed.group(1)), float(feed.group(2))]
    values["engine_length_m"] = round(float(length.group(1)) * GEOMETRY[2], 6)
    values["exit_diameter_m"] = round(float(exit_diameter.group(1)) * GEOMETRY[2], 6)
    return values


def main(root):
    started = time.perf_counter()
    spec = json.loads((study / "config/observatory/veritas_engineering.json").read_text())
    transfer = spec["transfer_propulsion"]
    source = transfer["source"]
    directory = root / "inputs/veritas/propulsion"
    pdf = directory / "moog_monopropellant_thrusters.pdf"
    record = fetch(source["url"], pdf, {"role": "manufacturer monopropellant thruster datasheet", "column": source["column"]})
    if record["sha256"] != source["sha256"]:
        raise ValueError(f"datasheet bytes differ from the engineering pin: retrieved {record['sha256']} pinned {source['sha256']}")
    if shutil.which("pdftotext") is None:
        raise RuntimeError("pdftotext is required to read the datasheet table")
    text_path = directory / "moog_monopropellant_thrusters.txt"
    subprocess.run(["pdftotext", "-layout", str(pdf), str(text_path)], check=True)
    text = text_path.read_text()
    if source["column"] not in text:
        raise ValueError(f"datasheet text lacks the pinned column {source['column']}")
    extracted = extract(text, source["column"])
    pinned = transfer["thruster"]
    differences = {key: (pinned.get(key), value) for key, value in extracted.items() if pinned.get(key) != value}
    if differences:
        raise ValueError(f"engineering pin differs from the datasheet text: {differences}")
    manifest = {
        "status": "complete",
        "source": {**source, "record": record},
        "column": source["column"],
        "extracted": extracted,
        "pinned": pinned,
        "text_sha256": sha256(text_path),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "implementation_sha256": sha256(__file__),
        "created_at": utc(),
        "elapsed_s": time.perf_counter() - started,
        "scope": "manufacturer rated point only; blowdown, thermal and lifetime derating are not modeled",
    }
    atomic_json(directory / "manifest.json", manifest)
    print(
        f"VERITAS transfer propulsion datasheet retained column={source['column']} thrust_n={extracted['steady_state_thrust_n']} isp_s={extracted['specific_impulse_s']} mass_kg={extracted['mass_kg']} elapsed_s={manifest['elapsed_s']:.2f} manifest={directory / 'manifest.json'}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    main(parser.parse_args().attempt)
