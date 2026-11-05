"""Write the rtx-spot-calibration-v1 record the raster lane reads from a finished lamp photometry run: per cone angle and softness, the on-axis candela RTX gives per authored lumen and the normalised angular profile it measured."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

SPREAD_LIMIT = float(os.environ.get("OBS_SPOT_CALIBRATION_SPREAD_LIMIT", "0.01"))
PATCH_PX = int(os.environ.get("OBS_SPOT_CALIBRATION_PATCH_PX", "16"))
LUMA = (0.2126, 0.7152, 0.0722)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def light_colour(stage_path: Path, case: str) -> tuple[float | None, list[float]]:
    """Authored colour temperature (None when disabled) and colour of the fixture light in one variant."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(stage_path))
    stage.GetPrimAtPath("/World/Fixture").GetVariantSet("light_case").SetVariantSelection(case)
    prim = stage.GetPrimAtPath("/World/Fixture/Light")
    temperature = float(prim.GetAttribute("inputs:colorTemperature").Get()) if prim.GetAttribute("inputs:enableColorTemperature").Get() else None
    colour = prim.GetAttribute("inputs:color").Get()
    return temperature, [float(v) for v in (colour if colour is not None else (1.0, 1.0, 1.0))]


def rendered_rgb(run_root: Path, case: str) -> list[float]:
    """Luma-normalised channel ratio RTX rendered on the panel centre for one case."""
    import numpy as np

    frame = np.load(run_root / "renders" / "fixture" / f"{case}__HdrColor.npy").astype(np.float64)
    h, w = frame.shape[:2]
    patch = frame[h // 2 - PATCH_PX // 2:h // 2 + PATCH_PX // 2, w // 2 - PATCH_PX // 2:w // 2 + PATCH_PX // 2, :3].reshape(-1, 3).mean(axis=0)
    return [float(v) for v in patch / float(patch @ np.asarray(LUMA))]


def build(run_root: Path, profile_case: str) -> dict:
    """Group the run's shaped-light cases by cone signature and pair them with the measured illuminance and beam profile."""
    tables = run_root / "tables"
    cases = {row["case"]: row for row in _rows(tables / "fixture_cases.csv")}
    measured = {row["case"]: row for row in _rows(tables / "illuminance.csv")}
    profile = _rows(tables / "beam_profile.csv")
    groups: dict[tuple[float, float], list[dict]] = {}
    for name, case in cases.items():
        cone = case.get("inputs:shaping:cone:angle", "")
        row = measured.get(name, {})
        if not cone or not row.get("on_axis_cd") or float(row.get("panel_fraction") or 0.0) <= 0.0 or float(row.get("patch_rgb_clipped_fraction") or 0.0) > 0.0:
            continue
        power = float(case["photometric:power"])
        temperature, colour = light_colour(run_root / "stages" / "lamp_photometry_fixture.usda", name)
        key = (round(float(cone), 6), round(float(case["inputs:shaping:cone:softness"]), 6), temperature, tuple(round(v, 6) for v in colour))
        groups.setdefault(key, []).append({"case": name, "photometric_power_lm": power, "on_axis_cd": float(row["on_axis_cd"]), "cd_per_lm": float(row["on_axis_cd"]) / power, "rendered_rgb": rendered_rgb(run_root, name)})
    if not groups:
        raise SystemExit(f"{run_root} holds no unclipped shaped-light case with a measured on-axis intensity")
    on_axis = next(float(r["on_axis_cd"]) for r in _rows(tables / "illuminance.csv") if r["case"] == profile_case)
    profile_deg = [0.0] + [0.5 * (float(r["theta_lo_deg"]) + float(r["theta_hi_deg"])) for r in profile]
    profile_rel = [float(profile[0]["intensity_cd"]) / on_axis] + [float(r["intensity_cd"]) / on_axis for r in profile]
    entries = []
    for (cone, softness, temperature, colour), members in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1], item[0][2] or 0.0, item[0][3])):
        ratios = [m["cd_per_lm"] for m in members]
        mean = sum(ratios) / len(ratios)
        spread = (max(ratios) - min(ratios)) / mean
        if spread > SPREAD_LIMIT:
            raise SystemExit(f"cone {cone} softness {softness}: per-case cd per lm spread {spread:.4f} exceeds {SPREAD_LIMIT}; the cases disagree")
        rgb = [sum(m["rendered_rgb"][c] for m in members) / len(members) for c in range(3)]
        entries.append({"cone_deg": cone, "softness": softness, "color_temperature_k": temperature, "authored_color": list(colour), "rendered_rgb": rgb, "cd_per_lm": mean, "cd_per_lm_spread": spread, "cases": members,
                        "profile_case": profile_case if cases[profile_case].get("inputs:shaping:cone:angle") and round(float(cases[profile_case]["inputs:shaping:cone:angle"]), 6) == cone else None,
                        "profile_deg": profile_deg, "profile_rel": profile_rel})
    summary = json.loads((run_root / "reports" / "run_summary.json").read_text(encoding="utf-8")) if (run_root / "reports" / "run_summary.json").is_file() else {}
    return {
        "schema": "rtx-spot-calibration-v1", "written_at_utc": datetime.now(timezone.utc).isoformat(), "source_run": str(run_root), "slurm_job_id": summary.get("slurm_job_id"),
        "source_tables": {name: _sha256(tables / name) for name in ("fixture_cases.csv", "illuminance.csv", "beam_profile.csv")},
        "meaning": "on-axis candela RTX renders per authored photometric:power lumen for a shaped point light of this cone, softness and colour authoring, its angular profile relative to on-axis, and the luma-normalised colour it rendered",
        "entries": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="lamp photometry run root holding tables/")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--profile-case", default=os.environ.get("OBS_SPOT_CALIBRATION_PROFILE_CASE", "lamp_v2_d25"))
    args = parser.parse_args()
    print(f"[SPOT CAL before] run={args.run} profile_case={args.profile_case} spread_limit={SPREAD_LIMIT}", flush=True)
    record = build(args.run, args.profile_case)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    for entry in record["entries"]:
        print(f"[SPOT CAL entry] cone={entry['cone_deg']} softness={entry['softness']} colour_temperature_k={entry['color_temperature_k']} rendered_rgb={[round(v, 4) for v in entry['rendered_rgb']]} cd_per_lm={entry['cd_per_lm']:.5f} spread={entry['cd_per_lm_spread']:.5f} cases={[m['case'] for m in entry['cases']]} profile_points={len(entry['profile_deg'])}", flush=True)
    print(f"[SPOT CAL after] wrote {args.out} sha256={_sha256(args.out)[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
