"""Retain matched native flyover diagnostics without declaring a final operating point."""

import argparse
import csv
import io
import json
import uuid
from pathlib import Path

import numpy as np

from observatory.common import atomic_json, sha256


def analyze(attempt, sessions):
    out = attempt / "outputs/validation/flyover_performance" / uuid.uuid4().hex
    out.mkdir(parents=True)
    rows = []
    sources = []
    identities = []
    routes = {}
    for session in sessions:
        launch_path = attempt / "logs" / session / "launch.json"
        launch = json.loads(launch_path.read_text())
        identity_path = attempt / "logs" / session / "source_identity.json"
        identity = json.loads(identity_path.read_text())
        identities.append(launch)
        for path in (launch_path, identity_path):
            sources.append({"path": str(path), "sha256": sha256(path)})
        results = list((attempt / "outputs/validation/native_flyover" / session).glob("*/result.json"))
        if len(results) != 1:
            raise ValueError(f"expected one native flyover result for {session}, got {len(results)}")
        result = json.loads(results[0].read_text())
        sources.append({"path": str(results[0]), "sha256": sha256(results[0])})
        if result["status"] != "passed" or not result["physical_state_unchanged"]:
            raise ValueError("failed or state-changing run cannot enter the comparison")
        for check in result["checks"]:
            if "body" not in check:
                continue
            body = check["body"]
            path = Path(check["operation"]["result"]["path"])
            flight = json.loads(path.read_text())
            sources.append({"path": str(path), "sha256": sha256(path)})
            route_hash = sha256(flight["terrain_manifest"])
            if body in routes and route_hash != routes[body]:
                raise ValueError(f"prefetched {body} route changed between compared sessions")
            routes[body] = route_hash
            sidecar = json.loads(Path(check["sidecar"]).read_text())
            if sha256(check["capture"]) != sidecar["image_sha256"]:
                raise ValueError("flyover capture checksum differs")
            samples = [sample for sample in check["render_samples"] if sample["state"]["phase"] == "flying"]
            fps = np.array([sample["render_fps"] for sample in samples])
            frame_ids = np.array([sample["frame_number"] for sample in samples])
            times = np.array([sample["wall_s"] for sample in samples])
            if np.any(np.diff(frame_ids) < 0) or np.any(np.diff(times) <= 0):
                raise ValueError("sampled native frame counter reversed or clock did not advance")
            rows.append(
                {
                    "session": session,
                    "body": body,
                    "native_resolution": str(sidecar["resolution"]),
                    "elapsed_including_preparation_s": flight["state"]["elapsed_s"],
                    "configured_motion_s": flight["state"]["duration_s"],
                    "sample_count": len(samples),
                    "repeated_frame_observations": int(np.count_nonzero(np.diff(frame_ids) == 0)),
                    "reported_viewport_fps_median": float(np.median(fps)),
                    "reported_viewport_fps_p05": float(np.percentile(fps, 5)),
                    "reported_viewport_fps_p95": float(np.percentile(fps, 95)),
                    "sampled_frame_counter_rate_s": float((frame_ids[-1] - frame_ids[0]) / (times[-1] - times[0])),
                    "required_tiles": flight["state"]["required_tiles"],
                    "route_sha256": route_hash,
                    "source_sha256": identity["sha256"],
                    "physical_state_unchanged": True,
                    "capture_sha256": sidecar["image_sha256"],
                }
            )
    for launch in identities[1:]:
        for name in ("stage_sha256", "resolution", "shards", "cpus", "workers", "image"):
            if launch[name] != identities[0][name]:
                raise ValueError(f"comparison changed {name}")
        if launch["gpu"]["uuid"] != identities[0]["gpu"]["uuid"]:
            raise ValueError("comparison changed the GPU")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    temporary = out / "measurements.csv.tmp"
    temporary.write_text(stream.getvalue())
    temporary.replace(out / "measurements.csv")
    atomic_json(
        out / "analysis.json",
        {
            "status": "passed",
            "sources": sources,
            "rows": rows,
            "csv_sha256": sha256(out / "measurements.csv"),
            "scope": "same native resolution, GPU allocation, generated stage and complete terrain routes; source revisions differ intentionally; reported viewport FPS and sampled frame counters are separate from Python update frequency; runtime diagnostics and image captures add overhead; not the final steady-state performance ladder or visual acceptance",
        },
    )
    print(f"Flyover diagnostic comparison retained rows={len(rows)} output={out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("sessions", nargs="+")
    args = parser.parse_args()
    analyze(args.attempt, args.sessions)
