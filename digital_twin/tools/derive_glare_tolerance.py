"""Derive the release-gate glare tolerance from the stored noise comparisons of measured_optics_v2 runs under the section 5 floor rule, admitting only runs whose noise-arm launches started normally."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dtlib import glare, run  # noqa: E402

NOISE_ARMS = ("v1_reference", "v1_repeat", "v1_anchor")
# a launch that spends longer than this in its shader_warmup NVTX range did not start normally (protocol measured_optics_v2 section 5, D-apmc5-041):
# f1d4c8's 18 degraded launches spent 120.0 to 249.4 s there, against at most 9.9 s for its other 10, 16.3 s in d16dc6 and 7.8 s on the ladder
MAX_SHADER_WARMUP_S = float(os.environ.get("GLARE_TOL_MAX_SHADER_WARMUP_S", "60"))


def shader_warmup_s(report: Path) -> float | None:
    """The time one launch spent in its shader_warmup NVTX range, from its capture report."""
    payload = json.loads(report.read_text(encoding="utf-8"))
    spans = [float(n["total_s"]) for n in payload.get("nvtx") or [] if n.get("range") == "shader_warmup"]
    return max(spans) if spans else None


def rebase(path: Path, anchor: Path) -> Path:
    """A path an attempt recorded, resolved first under the attempt root that holds `anchor`, so a sealed copy reads its own files; the recorded path is the fallback."""
    root = next((p for p in anchor.parents if p.name == "outputs"), None)
    if root is not None and "outputs" in path.parts:
        candidate = root.joinpath(*path.parts[path.parts.index("outputs") + 1:])
        if candidate.exists():
            return candidate
    return path


def _readable_dir(path: Path) -> bool:
    """Whether a directory exists and this account may list it; a private tree of another account is not an error, it is absent."""
    try:
        return path.is_dir() and os.access(path, os.R_OK | os.X_OK)
    except PermissionError:
        return False


def noise_launch_reports(noise_path: Path) -> list[Path]:
    """The capture reports of the noise-arm launches behind a noise record: a notebook run's own launches, or the launches a ladder point scored."""
    launches = noise_path.parent.parent / "renders" / "launches"
    if not launches.is_dir():
        point = noise_path.parent / "ladder_point.json"
        if not point.is_file():
            return []
        meta = json.loads(point.read_text(encoding="utf-8"))
        launches = rebase(Path(meta["replay"]), noise_path) if meta.get("replay") else noise_path.parent / "launches"
    if not _readable_dir(launches):
        return []
    return sorted(p for arm in NOISE_ARMS for p in launches.glob(f"{arm}__*/capture_report.json"))


def expected_launches(noise_path: Path) -> list[str]:
    """Every noise-arm launch the noise record implies: each noise arm over the strata its repeat comparison lists."""
    noise = json.loads(noise_path.read_text(encoding="utf-8"))
    strata = [s["stratum"] if isinstance(s, dict) else str(s) for s in (noise.get("repeat") or {}).get("strata") or []]
    return sorted(f"{arm}__{stratum}" for arm in NOISE_ARMS for stratum in strata)


def validity(noise_path: Path, limit_s: float) -> dict:
    """Whether a run measures the floor: every noise-arm launch must be on record and must have started normally."""
    reports = noise_launch_reports(noise_path)
    warmups = {p.parent.name: shader_warmup_s(p) for p in reports}
    expected = expected_launches(noise_path)
    absent = sorted(set(expected) - set(warmups))
    missing = sorted(k for k, v in warmups.items() if v is None)
    over = {k: round(v, 1) for k, v in sorted(warmups.items()) if v is not None and v > limit_s}
    measured = [v for v in warmups.values() if v is not None]
    if not reports:
        reason = "no noise-arm capture reports beside the noise record, so the launches cannot be shown to have started normally"
    elif absent:
        reason = f"{len(absent)} of {len(expected)} noise-arm launches the noise record implies have no capture report ({', '.join(absent)})"
    elif missing:
        reason = f"{len(missing)} noise-arm launch reports carry no shader_warmup range ({', '.join(missing)})"
    elif over:
        reason = f"{len(over)} of {len(reports)} noise-arm launches spent longer than {limit_s:g} s in shader warmup ({', '.join(f'{k} {v} s' for k, v in over.items())})"
    else:
        reason = f"all {len(reports)} noise-arm launches started normally (shader warmup at most {max(measured):.1f} s against {limit_s:g} s)"
    return {"valid": bool(reports) and not absent and not missing and not over, "launches": len(reports), "expected_launches": len(expected), "max_shader_warmup_s": max(measured) if measured else None,
            "limit_s": limit_s, "over": over, "missing": missing, "absent": absent, "reason": reason}


def derive(noise_path: Path, *, draws: int, seed: int, multiplier: float) -> dict:
    """The floors and tolerance of one run from its glare_noise_floor.json."""
    noise = json.loads(noise_path.read_text(encoding="utf-8"))
    parts = {name: glare.stratum_floors(noise[name], draws=draws, seed=seed) for name in ("repeat", "anchor")}
    floors = {stratum: max(parts[name][stratum]["floor"] for name in parts) for stratum in set.intersection(*(set(p) for p in parts.values()))}
    rule = glare.tolerance_from_floors(floors, multiplier)
    return {"noise_floor": str(noise_path), "sha256": run.sha256_file(noise_path), "floor_parts": parts, "floors_stops": floors, **rule}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("noise_floors", nargs="+", type=Path, help="glare_noise_floor.json of each full measured_optics_v2 run or ladder point")
    parser.add_argument("--draws", type=int, required=True, help="bootstrap resamples, GLARE_TOL_BOOTSTRAP_DRAWS")
    parser.add_argument("--seed", type=int, default=run.PROJECT_SEED)
    parser.add_argument("--multiplier", type=float, required=True, help="GLARE_TOL_NOISE_MULTIPLIER")
    parser.add_argument("--max-shader-warmup-s", type=float, default=MAX_SHADER_WARMUP_S, help="GLARE_TOL_MAX_SHADER_WARMUP_S")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = []
    for path in args.noise_floors:
        entry = derive(path, draws=args.draws, seed=args.seed, multiplier=args.multiplier) | {"validity": validity(path, args.max_shader_warmup_s)}
        runs.append(entry)
        print(f"[DERIVE run] noise={entry['noise_floor']} worst={entry['worst_stratum']} tolerance_stops={entry['tolerance_stops']:.6e} "
              f"valid={entry['validity']['valid']} ({entry['validity']['reason']})", flush=True)
    admitted = [entry for entry in runs if entry["validity"]["valid"]]
    if not admitted:
        raise SystemExit("no run passes the launch validity check; the tolerance cannot be derived from these records")
    largest = max(admitted, key=lambda entry: entry["tolerance_stops"])
    payload = {"schema": "glare_gate_tolerance_v2",
               "rule": "largest tolerance over the runs whose noise-arm launches all started normally (shader_warmup at most max_shader_warmup_s); per run GLARE_TOL_NOISE_MULTIPLIER times the largest stratum floor, floor = max(|stratum median|, bootstrap standard error) over the repeat and the anchor",
               "draws": args.draws, "seed": args.seed, "multiplier": args.multiplier, "max_shader_warmup_s": args.max_shader_warmup_s, "runs": runs,
               "refused": [{"noise_floor": entry["noise_floor"], "reason": entry["validity"]["reason"]} for entry in runs if not entry["validity"]["valid"]],
               "tolerance_stops": largest["tolerance_stops"], "from": largest["noise_floor"], "derived_utc": run.utc_stamp()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"[DERIVE done] runs={len(runs)} admitted={len(admitted)} refused={len(payload['refused'])} tolerance_stops={payload['tolerance_stops']:.6e} from={payload['from']} out={args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
