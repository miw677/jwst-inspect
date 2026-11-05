"""Verify complete scientific sequence buffers against physical epochs and calibration."""

import argparse
import json
import uuid
from pathlib import Path

import numpy as np
from validate_recording import load

from observatory.capture_contract import require_same
from observatory.common import atomic_json, sha256


def main(path):
    record = json.loads(path.read_text())
    out = path.parent / "validation" / uuid.uuid4().hex
    rows = []
    try:
        if record["status"] != "completed" or len(record["frames"]) != record["count"]:
            raise ValueError("only a complete recording sequence can pass this acceptance")
        previous = None
        for index, frame in enumerate(record["frames"]):
            expected = record["initial_et"] + index * record["step_tdb_seconds"]
            if frame["index"] != index or frame["et"] != expected:
                raise ValueError("frame identifiers or physical cadence differ from the sequence")
            manifest = Path(frame["manifest"])
            if sha256(manifest) != frame["manifest_sha256"]:
                raise ValueError("frame manifest changed after the sequence checkpoint")
            _, state, summary = load(manifest.parent)
            require_same(record["capture_configuration"], state["capture_configuration"])
            if state["snapshot"]["et"] != expected or state["sky"]["rendered_et"] != expected:
                raise ValueError("physical, stellar and sequence epochs differ")
            if state["snapshot"]["force_budget"]["et"] != expected:
                raise ValueError("force telemetry belongs to another epoch")
            if state["snapshot"]["branch"] != record["branch"]:
                raise ValueError("recording mixed physical branches")
            if state["sequence"] != {"id": record["id"], "index": index, "requested_et": expected}:
                raise ValueError("synchronized metadata lost the sequence frame identity")
            if previous is not None and np.array_equal(previous, np.asarray(state["snapshot"]["states"])):
                raise ValueError("distinct physical epochs retained frozen states")
            previous = np.asarray(state["snapshot"]["states"])
            rows.append(dict(summary, index=index, et=expected, sky_epoch_matches=True, force_epoch_matches=True))
            print(f"Sequence frame validated index={index} et={expected} path={manifest.parent}", flush=True)
        atomic_json(
            out / "result.json",
            {
                "status": "passed",
                "source": str(path),
                "source_sha256": sha256(path),
                "frames": rows,
                "schema": record["schema"],
                "scope": "full-resolution RGB/depth/labels, physical depth units, camera calibration, CSV state, exact TDB cadence, sky and force snapshot correspondence; exposure-time integration, apparent sensor astrometry and sustained performance remain separate",
            },
        )
        print(f"Scientific sequence validation passed frames={len(rows)} result={out}/result.json", flush=True)
    except Exception as exc:
        atomic_json(out / "result.json", {"status": "failed", "source": str(path), "error": str(exc), "frames": rows})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    main(parser.parse_args().manifest)
