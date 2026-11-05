"""Retain full HMI continuum observations and the accompanying DRMS coordinate metadata."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlencode, urljoin

from tqdm import tqdm

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, fetch_directory, knob, sha256
from observatory.inputs import fetch


def main(args):
    configuration = json.loads((study / "config/observatory/solar_sources.json").read_text())["hmi_archive"]
    selection = f"{configuration['series']}[{args.start}/{args.duration}@{args.cadence}][{configuration['camera']}]"
    query = {"op": "rs_list", "ds": selection, "key": "**ALL**", "seg": configuration["segment"]}
    directory = fetch_directory(args.attempt, "solar") / "observations" / args.start.replace(":", "").replace(".", "")
    metadata = directory / "records.json"
    url = configuration["metadata_endpoint"] + "?" + urlencode(query)
    fetch(url, metadata, {"role": "complete original DRMS record response", "selection": selection})
    response = json.loads(metadata.read_text())
    if response.get("status") != 0:
        raise RuntimeError(f"DRMS query failed: {response}")
    count = response["count"]
    keywords = {row["name"]: row["values"] for row in response["keywords"]}
    segment = next(row for row in response["segments"] if row["name"] == configuration["segment"])
    if any(len(values) != count for values in keywords.values()) or len(segment["values"]) != count:
        raise ValueError("DRMS keyword and segment counts disagree")
    if count == 0:
        raise ValueError("DRMS returned no observations for the requested interval")
    records = []
    seen = set()
    accepted_quality = knob("OBS_HMI_ACCEPTED_QUALITY", 0)
    for index in tqdm(range(count), desc="HMI source observations"):
        record = {key: values[index] for key, values in keywords.items()}
        identity = (record["T_REC"], record["CAMERA"])
        if identity in seen:
            raise ValueError(f"duplicate DRMS observation: {identity}")
        seen.add(identity)
        if int(record["QUALITY"], 0) != accepted_quality:
            records.append({"metadata": record, "accepted": False, "reason": "quality flags differ from configured accepted value"})
        else:
            segment_path = segment["values"][index]
            if not segment_path.startswith("/"):
                raise RuntimeError(f"accepted HMI segment is offline or unavailable: {segment_path}")
            source_url = urljoin(configuration["download_origin"], segment_path)
            path = directory / (record["T_REC"].replace(":", "").replace(".", "") + "_" + record["CAMERA"] + ".fits")
            source = fetch(
                source_url,
                path,
                {
                    "role": "full source HMI continuum, no spatial reduction",
                    "record_metadata": record,
                    "series": configuration["series"],
                    "units": record["BUNIT"],
                    "license": configuration["credit"],
                    "radiometry": "detector continuum counts, not calibrated broadband visible radiance",
                },
            )
            records.append({"metadata": record, "accepted": True, "source": source})
        atomic_json(
            directory / "manifest.json",
            {
                "status": "downloading",
                "selection": selection,
                "records_sha256": sha256(metadata),
                "quality_rule": {"accepted_quality": accepted_quality},
                "records": records,
            },
        )
    result = {
        "status": "complete",
        "selection": selection,
        "raw_records": count,
        "accepted_records": sum(row["accepted"] for row in records),
        "records_sha256": sha256(metadata),
        "quality_rule": {"accepted_quality": accepted_quality},
        "records": records,
        "interpretation": "time-separated observations; a derived mosaic is not a simultaneous solar surface or a prediction of surface activity",
    }
    atomic_json(directory / "manifest.json", result)
    print(f"Solar observations retained raw={count} accepted={result['accepted_records']} manifest={directory / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--duration", required=True)
    parser.add_argument("--cadence", default=knob("OBS_HMI_REFERENCE_CADENCE", "1d"))
    main(parser.parse_args())
