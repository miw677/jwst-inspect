#!/usr/bin/env python
"""Census of sealed captures that rendered HdrColor on the rgb render product before the G1-27 capture fix: every sidecar under the sealed records that carries both rgb and HdrColor with sRGB declared and no recorded rgb encoding, its encoding judged where the record kept HdrColor, and the release specs that cite its attempt."""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from programs.capture_suite import classify_rgb_encoding  # noqa: E402

try:
    import cupy as xp  # device arrays for the per-pixel encoding check
except ImportError:  # pragma: no cover
    xp = None

RECORDS = Path(os.environ.get("DT_CENSUS_RECORDS", "/data/groups/digital_twin/records/runs"))
# release and asset specs searched for the attempts they cite, relative to the package root
SPEC_GLOBS = tuple(g for g in os.environ.get("DT_CENSUS_SPEC_GLOBS", "config/targets/*/*release*.yaml,config/releases/*.yaml").split(",") if g)


def affected(sidecar: dict[str, Any]) -> bool:
    """A capture rendered both buffers under declared sRGB gamma and recorded no encoding, as every capture before the fix did."""
    buffers = sidecar.get("buffers") or {}
    return "rgb" in buffers and "HdrColor" in buffers and bool((sidecar.get("exposure") or {}).get("srgb_to_gamma")) and "rgb_encoding" not in sidecar


def attempt_of(path: Path) -> tuple[str, str]:
    """The study and attempt (or snapshot) a sealed sidecar belongs to."""
    parts = path.relative_to(RECORDS).parts
    return parts[0], parts[1] if not parts[1].startswith("snapshots_") else f"{parts[1]}/{parts[2]}"


def judge(folder: Path, sidecar: dict[str, Any]) -> dict[str, Any]:
    """The encoding of a frame whose record kept both arrays, read on the device."""
    rgb_path, hdr_path = folder / sidecar["buffers"]["rgb"]["path"], folder / sidecar["buffers"]["HdrColor"]["path"]
    if not (rgb_path.is_file() and hdr_path.is_file()):
        return {"hdr_kept": hdr_path.is_file(), "rgb_kept": rgb_path.is_file(), "encoding": "not judged", "lit_share": "", "to_srgb": "", "to_linear": ""}
    judged = classify_rgb_encoding(xp.asarray(np.load(rgb_path)), xp.asarray(np.load(hdr_path)), (sidecar.get("exposure") or {}).get("tonemap_op_name", ""), xp=xp)
    return {"hdr_kept": True, "rgb_kept": True, "encoding": judged["encoding"], "lit_share": round(judged["lit_share"], 5), "to_srgb": judged["mean_abs_to_srgb_of_hdr"], "to_linear": judged["mean_abs_to_linear_hdr"]}


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = list(dict.fromkeys(k for row in rows for k in row)) or ["empty"]
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--package-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if xp is None:
        raise RuntimeError("cupy is absent; the per-pixel encoding check belongs on the granted device")
    started = time.perf_counter()
    specs = {path: path.read_text(encoding="utf-8") for pattern in SPEC_GLOBS for path in sorted(args.package_root.glob(pattern))}
    print(f"[CENSUS start] records={RECORDS} specs={len(specs)} device={xp.cuda.runtime.getDeviceProperties(0)['name'].decode()} out={args.out}", flush=True)
    sidecars = sorted(RECORDS.rglob("*.sidecar.json"))
    print(f"[CENSUS sidecars] found={len(sidecars)} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    frames = []
    for index, path in enumerate(sidecars, 1):
        try:
            sidecar = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"unreadable sidecar {path}: {error}") from error
        if isinstance(sidecar, dict) and affected(sidecar):
            study, attempt = attempt_of(path)
            frames.append({"study": study, "attempt": attempt, "sidecar": str(path.relative_to(RECORDS)), "tonemap_op": (sidecar.get("exposure") or {}).get("tonemap_op_name", ""), **judge(path.parent, sidecar)})
        if index % 2000 == 0:
            print(f"[CENSUS progress] {index}/{len(sidecars)} affected_frames={len(frames)} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    by_attempt: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for frame in frames:
        by_attempt[(frame["study"], frame["attempt"])].append(frame)
    attempts = []
    for (study, attempt), rows in sorted(by_attempt.items()):
        counts = collections.Counter(r["encoding"] for r in rows)
        cited = sorted(str(p.relative_to(args.package_root)) for p, text in specs.items() if attempt.split("/")[-1] in text)
        attempts.append({"study": study, "attempt": attempt, "frames": len(rows), "hdr_kept": sum(r["hdr_kept"] for r in rows), "linear": counts["linear"], "srgb": counts["srgb"], "undetermined": counts["undetermined"], "not_judged": counts["not judged"], "cited_by": ";".join(cited)})
        print(f"[CENSUS attempt] {study}/{attempt} frames={len(rows)} hdr_kept={attempts[-1]['hdr_kept']} encodings={dict(counts)} cited_by={attempts[-1]['cited_by'] or 'none'}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "census_frames.csv", frames)
    write(args.out / "census_attempts.csv", attempts)
    summary = {"records": str(RECORDS), "sidecars": len(sidecars), "affected_frames": len(frames), "affected_attempts": len(attempts), "encodings": dict(collections.Counter(r["encoding"] for r in frames)),
               "attempts_cited_by_a_release_spec": sum(bool(a["cited_by"]) for a in attempts), "elapsed_s": round(time.perf_counter() - started, 1)}
    (args.out / "census_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[CENSUS done] {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
