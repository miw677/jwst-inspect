"""A G2_benchmark segmentation dataset (rows.csv + dataset.json, g3-seg-dataset-v1) from render_set.py's frames.

Our trainer (G2_benchmark.training.train) then trains on Christian's scene unchanged. Each rendered view gives two rows
with one physical_view_id:
  raster  the fixed2k science raster (rgb_raster.png) with its own family labels (component_ids.png);
  rt      a label carrier only: the trainer reads every view's crop window, ignore band and class weights from its RT
          row's labels, so the carrier names the same Raster labels and image. It is never trained on or scored as
          long as the run trains and screens the Raster arm only (--train-renderers raster), and dataset.json says so.
Splits come from the poses (train, val); val rows form the in-training screen (eval_set val, status final). For val
views the nearest training view is recorded with the builder's seen rule (s = max(d / 2 m, theta / 10 deg), seen when
s < 1) and views are grouped in leader clusters of diameter about s = 2. The Group 2 original that unet_ft starts from
is read from G2_ROOT (inputs/manifests/original_models.json and inputs/models/), named in dataset.json roots.g2.

Usage (jwst-base python, PYTHONPATH = autonomous/src/jwst_code):
  python build_dataset.py RENDER_ROOT OUT --g2-root G2_ROOT [--dataset-id cnav_raster_v1] [--atlas ATLAS_NPZ]
then fill the RGB cache: python -m G2_benchmark.dataset.images --dataset OUT --cache-root CACHE
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from G2_benchmark.dataset import tables
from G2_benchmark.models.taxonomy import class_table

SCHEMA = "g3-seg-dataset-v1"
SPLIT_SEEDS = {"train": 50, "val": 51}
SEEN_POS_M, SEEN_ANG_DEG = 2.0, 10.0
PROBE_VIEWS = 48
CARRIER = "label carrier: the Raster image and labels (no RT render of this scene); never trained or scored with --train-renderers raster"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gap(a: dict, b: dict) -> tuple[float, float, float]:
    d = float(np.linalg.norm(a["pos"] - b["pos"]))
    theta = float(np.degrees(np.arccos(np.clip(a["axis"] @ b["axis"], -1.0, 1.0))))
    return max(round(d, 6) / SEEN_POS_M, round(theta, 6) / SEEN_ANG_DEG), d, theta


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("render_root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--g2-root", type=Path, required=True)
    parser.add_argument("--dataset-id", default="cnav_raster_v1")
    parser.add_argument("--atlas", type=Path, help="atlas.npz, for the distance to his target's centre")
    args = parser.parse_args()
    frames = sorted((args.render_root / "frames").iterdir())
    views = []
    for folder in frames:
        if not (folder / "frame.json").exists():
            continue                                              # unfinished view
        record = json.loads((folder / "frame.json").read_text(encoding="utf-8"))
        if record.get("split") not in SPLIT_SEEDS:
            continue                                              # the fresh test views never enter a dataset
        labels = json.loads((folder / "component_labels.json").read_text(encoding="utf-8"))
        R = np.asarray(record["camera_to_world_rotation"], float)
        views.append({"folder": folder, "record": record, "labels": labels, "split": record["split"],
                      "pos": np.asarray(record["camera_position_m"], float), "axis": -R[:, 2]})
    if not views:
        raise SystemExit(f"no finished train/val views under {args.render_root / 'frames'}")
    classes = views[0]["labels"]["class_ids"]
    table = class_table(classes)
    names = table["names"]
    centre = np.asarray(np.load(args.atlas)["center"], float) if args.atlas else None
    train = [v for v in views if v["split"] == "train"]
    leaders: list[dict] = []
    rows = []
    counters = {split: 0 for split in SPLIT_SEEDS}
    for v in sorted(views, key=lambda v: (v["split"] != "train", v["record"]["view_id"])):
        split, record = v["split"], v["record"]
        frame_id = counters[split]
        counters[split] += 1
        run_id = f"cnav-raster-{split}"
        view_id = f"{run_id}:{frame_id}"
        v["view_id"] = view_id
        image = v["folder"] / "rgb_raster.png"
        gt = v["folder"] / "component_ids.png"
        mask = np.asarray(Image.open(gt))
        rgb = np.asarray(Image.open(image).convert("RGB"))
        pose = {"range_m": float(np.linalg.norm(np.asarray(record["draw"]["aim_m"]) - v["pos"]))
                if "draw" in record else None,
                "cam_to_target_center_m": float(np.linalg.norm(v["pos"] - centre)) if centre is not None else None,
                "cam_pos_x": v["pos"][0], "cam_pos_y": v["pos"][1], "cam_pos_z": v["pos"][2],
                "cam_axis_x": v["axis"][0], "cam_axis_y": v["axis"][1], "cam_axis_z": v["axis"][2]}
        if split == "val":
            best = min((gap(v, t) + (t["view_id"],) for t in train if "view_id" in t), key=lambda g: g[0])
            cluster = next((k for k, lead in enumerate(leaders) if gap(v, lead)[0] < 1.0), None)
            if cluster is None:
                leaders.append(v)
                cluster = len(leaders) - 1
            pose.update(nn_train_view=best[3], nn_train_pos_m=best[1], nn_train_ang_deg=best[2], seen=best[0] < 1.0,
                        view_cluster=f"val-c{cluster:04d}")
        counts = {f"gt_px_{name}": int(np.count_nonzero(mask == table["names"].index(name))) for name in names}
        ignore = int(np.count_nonzero(mask == 255))
        base = {"physical_view_id": view_id, "duplicate_of": None, "split": split,
                "eval_set": "val" if split == "val" else None, "capture_run_id": run_id,
                "capture_id": record["view_id"], "flight_id": run_id, "seed": SPLIT_SEEDS[split], "episode_id": 0,
                "frame_id": frame_id, "step": frame_id, "sim_time_s": 0.0, "phase": "inspection",
                "capture_kind": "cnav_raster_pose", **pose, "image_root": "cnav",
                "image_path": image.relative_to(args.render_root).as_posix(), "image_sha256": file_sha256(image),
                "gt_path": gt.relative_to(args.render_root).as_posix(), "gt_sha256": file_sha256(gt), **counts,
                "ignore_px_own": ignore, "ignore_px_union": ignore, "lighting": "fixed_2k"}
        rows.append({**base, "row_id": f"{view_id}:rt", "renderer": "rt", "renderer_detail": CARRIER})
        rows.append({**base, "row_id": f"{view_id}:raster", "renderer": "raster",
                     "renderer_detail": "cnav SciCamera fixed2k classic raster", "gt_rt_path": base["gt_path"],
                     "raster_run": "cnav_sci_fixed2k", "raster_qc_clipped": float((rgb == 255).all(axis=2).mean()),
                     "raster_qc_black": float((rgb == 0).all(axis=2).mean())})
    fields = tables.row_fields(names)
    args.out.mkdir(parents=True, exist_ok=True)
    tables.write_csv(args.out / tables.ROWS_NAME, rows, fields)
    train_rows = sorted((r["row_id"], r["image_sha256"], r["gt_sha256"]) for r in rows if r["split"] == "train")
    fingerprint = hashlib.sha256(json.dumps(train_rows).encode()).hexdigest()
    train_ids = sorted({r["physical_view_id"] for r in rows if r["split"] == "train"},
                       key=lambda s: int(s.rsplit(":", 1)[1]))
    probes = train_ids[::max(1, len(train_ids) // PROBE_VIEWS)][:PROBE_VIEWS]
    meta = {"schema": SCHEMA, "dataset_id": args.dataset_id,
            "split_spec": {"source": "camera_nav_vp make_poses.py + render_set.py", "render_root": str(args.render_root)},
            "classes": classes, "ignore_id": 255, "renderers": ["rt", "raster"],
            "roots": {"g2": str(args.g2_root), "cnav": str(args.render_root)},
            "splits": {split: {"status": "final", "seeds": [seed],
                               "views": sum(v["split"] == split for v in views)} for split, seed in SPLIT_SEEDS.items()}
            | {"test": {"status": "absent", "seeds": [], "views": 0}},
            "train_fingerprint": fingerprint, "probe_views": probes,
            "seen_rule": {"pos_m": SEEN_POS_M, "ang_deg": SEEN_ANG_DEG},
            "raster": {"run": "cnav_sci_fixed2k", "rt_rows": CARRIER},
            "inputs": {"atlas": str(args.atlas) if args.atlas else None},
            "build_args": {k: str(v) for k, v in vars(args).items()},
            "code_sha256": file_sha256(Path(__file__)), "row_fields": fields,
            "rows_sha256": file_sha256(args.out / tables.ROWS_NAME)}
    tables.write_json(args.out / tables.META_NAME, meta)
    print(f"{len(rows)} rows: {counters} views, {len(probes)} probe views, val clusters {len(leaders)}, "
          f"fingerprint {fingerprint[:12]}", flush=True)


if __name__ == "__main__":
    main()
