"""Replay retained encounter intervals from their checkpoints under a profiler, check each reproduces its recorded state, and split the wall between integration and the service's per-interval persistence."""

import argparse
import copy
import cProfile
import hashlib
import io
import json
import pstats
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# the checkpoints restore only under the source that wrote them (the identity hashes the solver and mass-model files), so the source root is chosen before import
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[2])
SOURCE_ROOT = _pre.parse_known_args()[0].source_root.resolve()
sys.path.insert(0, str(SOURCE_ROOT / "src"))

from observatory.common import atomic_json, knob, sha256, utc  # noqa: E402
from observatory.encounter import Encounter  # noqa: E402
from observatory.encounter_service import plain  # noqa: E402


def chain(directory):
    """Checkpoints in epoch order, each paired with the receipt of the interval that starts from it."""
    points = []
    for path in directory.glob("*.checkpoint.json"):
        record = json.loads(path.read_text())
        points.append((float(record["core"]["et"]), path, Path(record["receipt"])))
    points.sort()
    receipts = {}
    for _, _, receipt in points:
        body = json.loads(receipt.read_text())
        receipts[float(body["state"]["et"])] = receipt
    return [(checkpoint, receipts[later]) for (_, checkpoint, _), (later, _, _) in zip(points, points[1:], strict=False) if later in receipts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encounter-dir", type=Path, required=True, help="one encounter branch directory holding *.checkpoint.json and receipts")
    parser.add_argument("--phase", required=True, help="profile only intervals whose recorded result is in this phase")
    parser.add_argument("--count", type=int, default=int(knob("OBS_PROFILE_ENCOUNTER_INTERVALS", 6)))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT, help="package root whose src/ recorded the intervals, such as R/runtime/source/<session>")
    parser.add_argument("--top", type=int, default=int(knob("OBS_PROFILE_ENCOUNTER_TOP", 30)))
    args = parser.parse_args()

    pairs = [(c, r) for c, r in chain(args.encounter_dir) if json.loads(r.read_text())["state"]["phase"] == args.phase][: args.count]
    if not pairs:
        raise SystemExit(f"no {args.phase} intervals under {args.encounter_dir}")
    print(f"profile encounter intervals dir={args.encounter_dir} phase={args.phase} count={len(pairs)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    profiler = cProfile.Profile()
    rows = []
    for checkpoint_path, receipt_path in pairs:
        core = Encounter.restore(json.loads(checkpoint_path.read_text())["core"])
        receipt = json.loads(receipt_path.read_text())
        started = time.perf_counter()
        candidate = copy.deepcopy(core)
        deepcopy_s = time.perf_counter() - started
        started = time.perf_counter()
        profiler.enable()
        result = candidate.advance(receipt["environment"])
        profiler.disable()
        advance_s = time.perf_counter() - started
        recorded, replayed = receipt["state"], json.loads(json.dumps(plain(result)))
        exact = replayed["relative_com_state"] == recorded["relative_com_state"] and replayed["step_id"] == recorded["step_id"]
        started = time.perf_counter()
        stored = plain({key: value for key, value in candidate.__dict__.items() if key not in ("interval_records", "earth_model")})
        digest = hashlib.sha256(json.dumps(stored, sort_keys=True, allow_nan=False).encode()).hexdigest()
        with tempfile.TemporaryDirectory(dir=args.out) as scratch:
            path = Path(scratch) / "receipt.json"
            atomic_json(path, {"environment": plain(receipt["environment"]), "state": result, "physics_steps": getattr(candidate, "interval_records", [])})
            atomic_json(Path(scratch) / "checkpoint.json", {"core": stored, "receipt_sha256": sha256(path)})
            receipt_bytes = path.stat().st_size
        persist_s = time.perf_counter() - started
        rows.append({"checkpoint": str(checkpoint_path), "receipt": str(receipt_path), "et": recorded["et"], "exact": bool(exact), "advance_s": advance_s,
                     "deepcopy_s": deepcopy_s, "persist_s": persist_s, "receipt_bytes": receipt_bytes, "integration_steps": len(getattr(candidate, "interval_records", [])), "digest_prefix": digest[:12]})
        print(f"profile interval et={recorded['et']:.1f} exact={exact} advance={advance_s:.3f}s deepcopy={deepcopy_s:.3f}s persist={persist_s:.3f}s steps={rows[-1]['integration_steps']}", flush=True)
    text = io.StringIO()
    stats = pstats.Stats(profiler, stream=text)
    stats.sort_stats("tottime").print_stats(args.top)
    stats.sort_stats("cumulative").print_stats(args.top)
    (args.out / "profile.txt").write_text(text.getvalue())
    stats.dump_stats(str(args.out / "profile.pstats"))
    summary = {"schema": "observatory-encounter-interval-profile-v1", "created_utc": utc(), "encounter_dir": str(args.encounter_dir), "source_root": str(SOURCE_ROOT), "phase": args.phase, "intervals": rows,
               "mean_s": {key: float(np.mean([row[key] for row in rows])) for key in ("advance_s", "deepcopy_s", "persist_s")}, "all_exact": all(row["exact"] for row in rows)}
    atomic_json(args.out / "summary.json", summary)
    print(f"profile done mean={summary['mean_s']} all_exact={summary['all_exact']} out={args.out}", flush=True)


if __name__ == "__main__":
    main()
