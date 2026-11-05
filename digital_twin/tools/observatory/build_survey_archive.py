"""Splice the recorded first survey pass of each telescope into the attempt's mission archive for the film's full-rotation playback."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def encounter_directory(sequence):
    """The encounter receipts directory beside a recorded survey sequence: its session's longest encounter run whose intervals carry the sequence branch (a seed fixes the branch, so a sizing probe from the same seed shares it)."""
    manifest = json.loads(Path(sequence).read_text())
    attempt = Path(sequence).resolve().parents[3]
    branch = manifest["encounter_identity"]["branch"]
    runs = []
    for directory in sorted((attempt / "outputs/encounters" / manifest["session"]).iterdir()):
        receipts = [path for path in sorted(directory.glob("*.json")) if not path.name.endswith(".checkpoint.json")]
        if receipts and f'"branch": "{branch}"' in receipts[0].read_text()[:65536]:
            runs.append((len(receipts), directory))
    if not runs:
        raise FileNotFoundError(f"no encounter run of branch {branch} under {attempt / 'outputs/encounters' / manifest['session']}")
    return manifest, max(runs)[1], branch


def photograph_row(item):
    """Brightness of one retained survey photograph under its survey exposure: the fraction of lit pixels and the 99.9th percentile."""
    import numpy as np
    from PIL import Image

    et, manifest = item
    rgb = next(entry["path"] for entry in json.loads(Path(manifest).read_text())["files"] if entry["path"].endswith("rgb.png"))
    luma = np.asarray(Image.open(rgb).convert("L"), dtype=float)
    return {"et": float(et), "rgb": rgb, "lit_fraction": float((luma > 4).mean()), "p999": float(np.percentile(luma, 99.9))}


def photographs(manifest, start_et, end_et):
    from concurrent.futures import ProcessPoolExecutor

    from observatory.common import knob

    frames = [(frame["et"], frame["manifest"]) for frame in manifest["frames"] if start_et <= frame["et"] <= end_et]
    with ProcessPoolExecutor(max_workers=int(knob("OBS_SURVEY_PLAYBACK_WORKERS", 16))) as pool:
        return list(pool.map(photograph_row, frames, chunksize=8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True, help="attempt whose mission archive the film flies")
    parser.add_argument("--survey", action="append", required=True, metavar="TARGET=SEQUENCE", help="telescope and its retained survey sequence manifest, e.g. JWST=<A>/outputs/sequences/<id>/manifest.json")
    parser.add_argument("--name", default="survey_playback", help="archive name under outputs/mission/veritas_mission_v1")
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(package / "src"))
    from observatory.common import atomic_json, sha256
    from observatory.ephemeris import Reference
    from observatory.survey_playback import deep_shadow, first_pass, shadow_window, splice_surveys, survey_events

    attempt = args.attempt.resolve()
    reference = Reference(attempt, json.loads((attempt / "outputs/config.json").read_text()))
    latest = json.loads((attempt / "outputs/mission/veritas_mission_v1/archive/latest.json").read_text())
    if sha256(latest["manifest"]) != latest["sha256"]:
        raise ValueError("mission archive manifest differs from its latest pointer")
    root = attempt / "outputs/mission/veritas_mission_v1" / args.name
    surveys = []
    for item in args.survey:
        target, sequence = item.split("=", 1)
        manifest, directory, branch = encounter_directory(sequence)
        rows = first_pass(directory, branch)
        index = [{"et": row["et"], "receipt": row["receipt"], "sha256": row["sha256"]} for row in rows]
        digest = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()
        _, shadow, sunlit = shadow_window(rows)
        brightness = photographs(manifest, shadow, sunlit)
        deep = deep_shadow(brightness, shadow, sunlit)
        receipts = root / "receipts" / f"{target.lower()}_{digest[:12]}.json"
        atomic_json(receipts, {"target": target, "sequence": str(Path(sequence).resolve()), "encounter_directory": str(directory), "branch": branch, "intervals": index, "shadowed_side_photographs": brightness, "deep_shadow_et": list(deep)})
        events = survey_events(rows, target, lambda et: reference.clock(et)["utc"], deep)
        source = {
            "sequence": {"path": str(Path(sequence).resolve()), "sha256": sha256(sequence), "id": manifest["id"]},
            "encounter_directory": str(directory),
            "branch": branch,
            "receipts": {"path": str(receipts), "sha256": sha256(receipts), "intervals": len(index)},
            "lamps_on": sorted({lamp for row in rows for lamp in row["lamps_on"]}),
        }
        dwell = next(segment["name"] for segment in json.loads(Path(latest["manifest"]).read_text())["segments"] if segment.get("events", {}).get("target") == target and segment["name"].startswith("dwell_"))
        surveys.append({"target": target, "dwell": dwell, "rows": rows, "events": events, "source": source})
        print(f"Survey {target} sequence={manifest['id']} intervals={len(rows)} " + " ".join(f"{row['event']!r}={row['utc']} (et {row['et']:.3f})" for row in events), flush=True)
    identity = hashlib.sha256(json.dumps([(survey["target"], survey["source"]["receipts"]["sha256"]) for survey in surveys] + [latest["sha256"]]).encode()).hexdigest()[:12]
    manifest = splice_surveys(latest["manifest"], surveys, root / identity)
    atomic_json(root / "latest.json", {"manifest": str(manifest), "sha256": sha256(manifest), "base": latest["manifest"], "base_sha256": latest["sha256"]})
    print(f"Survey playback archive written manifest={manifest} pointer={root / 'latest.json'}", flush=True)


if __name__ == "__main__":
    main()
