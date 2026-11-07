"""Compare re-renders of Christian's 12 fresh views (render_views_pt.py --poses FRESH12-POSES.json) with his recorded
images of the same cameras, to check that our path-traced setup reproduces his look before rendering new views.

Per view and arm (rt, pt): mean absolute difference in 8-bit RGB over all pixels, over his target pixels (truth
family 1-9) and over his background (truth 0); our and his mean brightness on target and background; and the share
of his labelled target pixels our truth (component_ids.png) gives the same family.

Usage (any Python with numpy and Pillow): python compare_fresh_render.py OURS_ROOT FRESH12_ROOT [--out summary.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ours", type=Path)
    parser.add_argument("fresh", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = []
    for frame in sorted((args.ours / "frames").glob("capture_*/frame.json")):
        view = frame.parent.name
        his_dir = args.fresh / "pairs" / f"{view}_repeat0"
        truth = np.asarray(Image.open(his_dir / "gt_shared" / "component_ids.png"))
        target, background = (truth != 0) & (truth != 255), truth == 0
        ours_ids = np.asarray(Image.open(frame.parent / "component_ids.png"))
        row = {"view": view, "truth_target_agreement": float((ours_ids[target] == truth[target]).mean())}
        for arm in ("rt", "pt"):
            if not (frame.parent / f"rgb_{arm}.png").exists():
                continue
            ours, his = load(frame.parent / f"rgb_{arm}.png"), load(his_dir / f"rgb_{arm}.png")
            diff = np.abs(ours - his).mean(axis=2)
            row[arm] = {"mad_all": float(diff.mean()), "mad_target": float(diff[target].mean()),
                        "mad_background": float(diff[background].mean()),
                        "ours_target_mean": float(ours[target].mean()), "his_target_mean": float(his[target].mean()),
                        "ours_background_mean": float(ours[background].mean()),
                        "his_background_mean": float(his[background].mean())}
        rows.append(row)
        print(view, f"truth agreement {row['truth_target_agreement']:.4f}", "; ".join(
            f"{arm}: MAD all {row[arm]['mad_all']:.1f} target {row[arm]['mad_target']:.1f} background "
            f"{row[arm]['mad_background']:.1f}; target mean ours {row[arm]['ours_target_mean']:.1f} his "
            f"{row[arm]['his_target_mean']:.1f}" for arm in ("rt", "pt") if arm in row), flush=True)
    if not rows:
        raise SystemExit(f"no re-rendered fresh views under {args.ours}/frames")
    summary = {"views": len(rows), "truth_target_agreement_min": min(r["truth_target_agreement"] for r in rows)}
    for arm in ("rt", "pt"):
        arm_rows = [r[arm] for r in rows if arm in r]
        if arm_rows:
            summary[arm] = {key: float(np.mean([r[key] for r in arm_rows])) for key in arm_rows[0]}
    print(json.dumps(summary, indent=1), flush=True)
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "views": rows}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
