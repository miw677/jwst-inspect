"""Check a candidate render set against the published golden set under the frozen G1-18 thresholds: the four image metrics with coincident-surface ties read as unchanged, the embedding included, the label verdict, the change region of an annotated change, and missing buffers; exits 1 when any view fails and 2 when every view passes but the embedding ceiling was not checked."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dtlib import config, regression, renders

TEAM_ROOT = Path(__file__).resolve().parents[2]
QUANTUM = 1.0 / 255.0


def _commit() -> str:
    """The checkout's commit, or a statement that it could not be read."""
    try:
        return subprocess.run(["git", "-C", str(TEAM_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unreadable ({type(exc).__name__})"


def _device():
    """CuPy and its Gaussian filter when this session holds a device, else NumPy and SciPy, said out loud."""
    try:
        import cupy as cp
        from cupyx.scipy import ndimage as cp_ndimage

        if cp.cuda.runtime.getDeviceCount() > 0:
            print(f"[CHECK device] cupy {cp.__version__} on {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}", flush=True)
            return cp, cp_ndimage.gaussian_filter
    except Exception as exc:  # noqa: BLE001 - reported, then the host path runs the identical metrics
        print(f"[CHECK device] no device in this session ({type(exc).__name__}: {exc}); host arrays", flush=True)
    from scipy import ndimage as sp_ndimage

    return np, sp_ndimage.gaussian_filter


def _frame(render_dir: Path, name: str, xp) -> dict:
    loaded = renders.load_view(render_dir, name)
    annotators = (loaded["labels"] or {}).get("annotators") or {}
    return {
        "rgb": xp.asarray(loaded["arrays"]["rgb"]), "semantic": xp.asarray(loaded["arrays"]["semantic_segmentation"]),
        "instance": xp.asarray(loaded["arrays"]["instance_segmentation"]), "distance": xp.asarray(loaded["arrays"]["distance_to_camera"]),
        "semantic_labels": (annotators.get("semantic_segmentation") or {}).get("idToLabels", {}),
        "instance_labels": (annotators.get("instance_segmentation") or {}).get("idToLabels", {}),
        "rgb_path": render_dir / loaded["sidecar"]["buffers"]["rgb"]["path"],
    }


def _region(spec: dict, frames: list[dict], shape, xp):
    mask = xp.zeros(shape, dtype=bool)
    for frame in frames:
        if spec.get("classes"):
            mask |= regression.class_mask(frame["semantic"], frame["semantic_labels"], spec["classes"], xp=xp)
        if spec.get("prims"):
            mask |= regression.prim_mask(frame["instance"], frame["instance_labels"], spec["prims"], xp=xp)
    return mask


def _embeddings(paths: dict[str, Path], out_dir: Path, knobs) -> dict[str, np.ndarray]:
    manifest = out_dir / "embed_manifest.json"
    manifest.write_text(json.dumps([{"key": k, "path": str(p)} for k, p in paths.items()], indent=1) + "\n", encoding="utf-8")
    out, ledger = out_dir / "embeddings.npz", out_dir / "embed_ledger.jsonl"
    argv = [str(knobs["python"]), "-m", "programs.embed_views", "--manifest", str(manifest), "--weights", str(knobs["weights"]), "--weights-sha256", knobs["sha256"],
            "--short-side", str(knobs["short_side"]), "--batch", str(knobs["batch"]), "--precision", str(knobs["precision"]), "--out", str(out), "--ledger", str(ledger)]
    print(f"[CHECK embed] views={len(paths)} python={knobs['python']} weights={Path(knobs['weights']).name}", flush=True)
    result = subprocess.run(argv, env={**os.environ, "PYTHONPATH": str(TEAM_ROOT / "src")}, capture_output=True, text=True)
    (out_dir / "embed_views.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode != 0 or not out.is_file():
        raise SystemExit(f"the embedding step failed with code {result.returncode}; log {out_dir / 'embed_views.log'}")
    loaded = np.load(out)
    return {str(k): v for k, v in zip(loaded["keys"], loaded["embeddings"], strict=True)}


def check(golden: Path, floor: Path, candidate: Path, thresholds_path: Path, expected_path: Path, annotation: str | None, out_dir: Path, embed: bool = True) -> dict:
    """Every view of the golden set compared with the candidate; returns the report the program writes."""
    started = time.perf_counter()
    target = os.environ.get("DT_TARGET", "jwst")
    K = config.Registry("golden_set_design", [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / target / "target.yaml", TEAM_ROOT / "config" / "experiments" / "golden_set_design.yaml", TEAM_ROOT / "config" / "targets" / target / "golden_set_design.yaml"])
    detect = float(K("REGRESSION_DETECT_RATIO", 3.0, float))
    tie_depth = float(K("REGRESSION_TIE_DEPTH_M", 0.0, float))
    sigma = float(K("REGRESSION_REGION_SIGMA_PX", 1.5, float))
    relabel_min = int(K("REGRESSION_RELABEL_MIN_PIXELS", 0, int))
    required = set(str(K("REGRESSION_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation")).split(","))
    thresholds = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
    changes = {c["arm"]: c for c in yaml.safe_load(Path(expected_path).read_text(encoding="utf-8"))["changes"]}
    if annotation and annotation not in changes:
        raise SystemExit(f"annotation {annotation!r} is not in {expected_path}; known: {sorted(changes)}")
    spec = changes[annotation]["region"] if annotation else None
    xp, gaussian = _device()
    views = sorted(p.name[: -len(".sidecar.json")] for p in Path(golden).glob("*.sidecar.json"))
    print(f"[CHECK start] golden={golden} floor={floor} candidate={candidate} views={len(views)} annotation={annotation or 'none'} thresholds={thresholds_path} detect_ratio={detect} tie_depth_m={tie_depth}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, loaded = [], {}
    for name in views:
        inventory = regression.view_inventory(candidate, name)
        missing = regression.missing_buffers(inventory["present"], required, sidecar=inventory["sidecar"])
        if missing:
            rows.append({"view": name, "missing": ",".join(missing), "verdict": regression.view_verdict(missing=missing, breached=[], label="unchanged", annotated=bool(annotation), localized=None)})
            continue
        g, f, c = _frame(golden, name, xp), _frame(floor, name, xp), _frame(candidate, name, xp)
        lg = regression.luma(g["rgb"], xp=xp)
        ties_c = regression.tie_mask(g, c, tie_depth_m=tie_depth, xp=xp)
        ties_f = regression.tie_mask(g, f, tie_depth_m=tie_depth, xp=xp)
        lc = regression.untie(regression.luma(c["rgb"], xp=xp), lg, ties_c, xp=xp)
        lf = regression.untie(regression.luma(f["rgb"], xp=xp), lg, ties_f, xp=xp)
        row = {"view": name, "missing": "", "tie_pixels": int(ties_c.sum()),
               "ssim": regression.ssim(lc, lg, gaussian=gaussian), "mapd": regression.mapd(regression.untie(c["rgb"], g["rgb"], ties_c, xp=xp), g["rgb"], xp=xp),
               "tile_mad": regression.worst_tile_mad(lc, lg, tile=int(thresholds["tile_px"]), xp=xp)}
        drift = regression.share_drift(regression.class_shares(c["semantic"], c["semantic_labels"], xp=xp), regression.class_shares(g["semantic"], g["semantic_labels"], xp=xp),
                                       regression.class_shares(f["semantic"], f["semantic_labels"], xp=xp), detect_ratio=detect, noise_move=thresholds.get("share_noise", {}).get(name, {}))
        relabel = regression.relabelled_pixels(g, c, xp=xp)
        region = _region(spec, [g, c], lg.shape, xp) if spec else None
        moved = regression.moved_instance_region(g, c, region, tie_depth_m=tie_depth, xp=xp) if spec is not None and drift else None
        row["label"] = regression.label_verdict(drifted=bool(drift), relabelled=relabel["relabelled_pixels"], annotated=spec is not None, enrichment=moved["enrichment"] if moved else None, detect_ratio=detect, relabel_min_pixels=relabel_min)
        row["relabelled_pixels"] = relabel["relabelled_pixels"]
        row["drifted_classes"] = ",".join(d["class"] for d in drift)
        if spec is not None:
            located = regression.change_region(lc - lg, lf - lg, region, detect_ratio=detect, quantum=QUANTUM, gaussian=gaussian, sigma=sigma, xp=xp)
            tiles = regression.tile_localization(lc - lg, region, tile=int(thresholds["tile_px"]), ceiling=thresholds.get("per_view", {}).get(name, thresholds)["tile_mad_ceiling"], xp=xp)
            judged = regression.judged_localization(located, tiles, tile=int(thresholds["tile_px"]), detect_ratio=detect)
            row["enrichment"], row["resolution"], row["localized"] = judged["judged_enrichment"], judged["resolution"], judged["localized"]
        loaded[name] = (g, c, ties_c)
        rows.append(row)
    embedding_provenance = None
    if embed and loaded:
        knobs = {"python": K("REGRESSION_EMBED_PYTHON", "/data/shared/env/miniforge3/envs/jwst-base/bin/python", config.as_path),
                 "weights": Path(K("REGRESSION_EMBED_WEIGHTS", "/data/shared/assets/digital_twin/resnet50_imagenet1k_weights/versions/v2/resnet50-0676ba61.pth")).expanduser(),
                 "sha256": K("REGRESSION_EMBED_WEIGHTS_SHA256", "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"),
                 "short_side": K("REGRESSION_EMBED_SHORT_SIDE", 224, int), "batch": K("REGRESSION_EMBED_BATCH", 12, int), "precision": K("REGRESSION_EMBED_PRECISION", "fp32")}
        # the candidate is embedded with its tie pixels taken from golden, as the design run embedded the floor; golden is embedded as rendered
        untied_dir = out_dir / "untied"
        untied_dir.mkdir(parents=True, exist_ok=True)
        paths = {}
        for n, (g, c, ties_c) in loaded.items():
            untied = regression.untie(c["rgb"], g["rgb"], ties_c, xp=xp)
            paths[f"golden::{n}"] = g["rgb_path"]
            paths[f"candidate::{n}"] = untied_dir / f"{n}__rgb.npy"
            np.save(paths[f"candidate::{n}"], untied.get() if xp is not np else np.asarray(untied))
        vectors = _embeddings(paths, out_dir, knobs)
        embedding_provenance = {"weights": str(knobs["weights"]), "weights_sha256": knobs["sha256"], "precision": knobs["precision"], "short_side": knobs["short_side"], "untied_candidate": True}
        for row in rows:
            if row["view"] in loaded:
                row["embedding_rmse"] = regression.embedding_rmse(vectors[f"candidate::{row['view']}"], vectors[f"golden::{row['view']}"])
    for row in rows:
        if row.get("missing"):
            continue
        if "embedding_rmse" not in row:
            row["embedding_rmse"] = float("nan")
            row["embedding_note"] = "not computed; the embedding ceiling was not checked"
        breached = regression.breaches({**row, "embedding_rmse": row["embedding_rmse"] if np.isfinite(row["embedding_rmse"]) else -np.inf}, thresholds)
        row["breaches"] = ",".join(breached)
        row["verdict"] = regression.view_verdict(missing=[], breached=breached, label=row["label"], annotated=spec is not None, localized=row.get("localized"))
    table = pd.DataFrame(rows)
    embedding_checked = bool(embed and loaded)
    table.to_csv(out_dir / "view_verdicts.csv", index=False)
    failed = int(table["verdict"].isin(regression.VIEW_FAILURES).sum())
    report = {"schema": "render_regression_check_v1", "golden": str(golden), "floor": str(floor), "candidate": str(candidate), "thresholds": str(thresholds_path),
              "thresholds_attempt": thresholds.get("attempt"), "annotation": annotation, "views": len(views), "failed_views": failed,
              "verdicts": table["verdict"].value_counts().to_dict(), "passed": failed == 0 and embedding_checked, "views_passed": failed == 0, "embedding_checked": embedding_checked,
              "provenance": {"code_commit": _commit(), "knobs": {"REGRESSION_DETECT_RATIO": detect, "REGRESSION_TIE_DEPTH_M": tie_depth, "REGRESSION_REGION_SIGMA_PX": sigma, "REGRESSION_RELABEL_MIN_PIXELS": relabel_min, "REGRESSION_ANNOTATORS": sorted(required)},
                             "embedding": embedding_provenance},
              "elapsed_s": round(time.perf_counter() - started, 1), "table": "view_verdicts.csv"}
    (out_dir / "check_report.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"[CHECK done] views={len(views)} failed={failed} verdicts={report['verdicts']} passed={report['passed']} embedding_checked={embedding_checked} out={out_dir} elapsed_s={report['elapsed_s']}", flush=True)
    if failed == 0 and not embedding_checked:
        print("[CHECK note] every view passed the three image metrics and the label and buffer checks, but the embedding ceiling was not checked; the check is not a pass", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, required=True, help="the golden render directory")
    parser.add_argument("--floor", type=Path, required=True, help="the repeat render directory the thresholds were measured from")
    parser.add_argument("--candidate", type=Path, required=True, help="the render directory under test, the same views and cameras")
    parser.add_argument("--thresholds", type=Path, default=TEAM_ROOT / "config" / "regression" / "golden_thresholds_v2.json")
    parser.add_argument("--expected", type=Path, default=TEAM_ROOT / "config" / "regression" / "expected_changes_v1.yaml")
    parser.add_argument("--annotation", default=None, help="the expected change this candidate carries, by its arm id; none means any detected change is a regression")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-embed", action="store_true", help="skip the embedding metric; the report says the ceiling was not checked, and a run that otherwise passes exits 2")
    args = parser.parse_args(argv)
    report = check(args.golden, args.floor, args.candidate, args.thresholds, args.expected, args.annotation, args.out, embed=not args.no_embed)
    if report["passed"]:
        return 0
    return 2 if report["views_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
