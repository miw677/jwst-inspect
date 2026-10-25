"""Build one segmentation dataset: rows.csv (one row per frame x renderer) and dataset.json, split by whole flight.

Inputs, all read-only: the verified capture index (capture.source_index) and its frame records, each capture's
Raster run raster/<capture_run_id>/<raster_run>/ (render_flight output, status complete), and optionally Group 2's
Option B handoff (pairs.csv rows with gt_status verified, scored as its own eval set and never trained on). A split
spec (g3-seg-splits-v1, stored as data under <G2>/datasets/splits/) assigns every capture to train, val or test or
excludes it with a reason; a capture left unassigned, a capture in two splits and a seed shared by two splits are
refused, since a same-seed flight repeats its approach frames identically and only distinct seeds keep the split
by flight.

Per view (renderer-independent) the builder records the camera pose (USD row vectors: position row 3, optical axis
-row 2), the route type of its flight and its segment (previous target -> target), whether its camera matrix
duplicates an earlier view, and for eval views the nearest deduplicated training view: gaps d (m) and theta (deg),
s = max(d / 2 m, theta / 10 deg), seen = s < 1. Eval views are grouped into leader clusters of diameter about s = 2
for the block bootstrap. Images are never decoded, only hashed; Raster rows decode their mask and the RT mask once
to count the union of ignore pixels that training uses.

Usage from the package root:
    python -m G2_benchmark.dataset.build --splits <G2>/datasets/splits/t18.json --out <G2>/datasets/<dataset_id>
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np

from G2_benchmark.capture.pose_restore import MATRIX_CONVENTION
from G2_benchmark.capture.source_index import (
    LIGHTING_CONDITION, build_capture_index, file_sha256, load_source, value_sha256)
from G2_benchmark.dataset import images, tables
from G2_benchmark.dataset.tables import RENDERERS
from G2_benchmark.raster import render_flight
from G2_benchmark.raster.families import FAMILY_IDS, IGNORE_ID


DATASET_SCHEMA = "g3-seg-dataset-v1"
SPLITS_SCHEMA = "g3-seg-splits-v1"
SPLITS = ("train", "val", "test")
EVAL_SETS = ("val", "test", "optionb")
SPLIT_STATUS = ("final", "provisional", "absent")
SEEN_POS_M = 2.0
SEEN_ANG_DEG = 10.0
# Gaps are rounded before the threshold, so a view exactly 2 m or 10 deg away is unseen whatever the float noise.
GAP_DECIMALS = 6
DUPLICATE_DECIMALS = 4
PROBE_VIEWS = 48
CLASS_NAMES = [name for name, _ in sorted(FAMILY_IDS.items(), key=lambda item: item[1])]
REGIONS = frozenset(CLASS_NAMES[1:-1])
TOTAL_MODE = "total_nbv"
OPTIONB_CAPTURES = ("group2", "optionB", "auto_capture")
OPTIONB_LIGHTING = "optionb_updated"
VIEW_ORDER = {name: rank for rank, name in enumerate((*SPLITS, "optionb"))}


# ========================================================================================================
# SPLIT SPEC
# ========================================================================================================
def load_split_spec(path) -> dict:
    """Read and check one g3-seg-splits-v1 spec; status per split is final, provisional or absent (train is final)."""
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if spec.get("schema") != SPLITS_SCHEMA or not spec.get("name") or not spec.get("raster_run"):
        raise ValueError(f"{path}: expected a {SPLITS_SCHEMA} spec with a name and a raster_run")
    splits = spec.get("splits", {})
    if set(splits) != set(SPLITS) or not splits["train"]:
        raise ValueError(f"{path}: splits must be exactly {SPLITS} with at least one training capture")
    status = {"train": "final", **{name: spec.get("status", {}).get(name, "absent") for name in SPLITS[1:]}}
    for name in SPLITS[1:]:
        if status[name] not in SPLIT_STATUS or (status[name] == "absent") != (not splits[name]):
            raise ValueError(f"{path}: split {name} has status {status[name]!r} but {len(splits[name])} captures")
    excluded = spec.get("excluded", {})
    if any(not isinstance(reason, str) or not reason.strip() for reason in excluded.values()):
        raise ValueError(f"{path}: every excluded capture needs a reason")
    owner = {}
    for name in SPLITS:
        for capture in splits[name]:
            if capture in owner or capture in excluded:
                raise ValueError(f"{path}: capture {capture} sits in two splits (or is also excluded)")
            owner[capture] = name
    return {"schema": SPLITS_SCHEMA, "name": spec["name"], "raster_run": spec["raster_run"],
            "splits": {name: list(splits[name]) for name in SPLITS}, "status": status, "excluded": dict(excluded),
            "optionb_root": spec.get("optionb_root")}


# ========================================================================================================
# VIEWS: OUR FLIGHTS, OPTION B, POSES, ROUTES AND SEGMENTS
# ========================================================================================================
def flight_views(g2_root) -> tuple[list[dict], dict[str, dict]]:
    """One renderer-independent view per indexed frame of <g2_root>/captures, plus each capture's source manifest.

    build_capture_index verifies every source and archive; the frame records come from load_source(verify=False),
    joined on (capture_run_id, frame_id). Paths are relative to g2_root.
    """
    captures_root = Path(g2_root) / "captures"
    index = build_capture_index(captures_root)
    frames, manifests = {}, {}
    for source in sorted({entry["source"] for entry in index}):
        manifest, rows = load_source(captures_root / source, verify=False)
        entries = [entry for entry in index if entry["source"] == source]
        manifests[manifest["capture_run_id"]] = {
            **manifest, "index_sha256": value_sha256(entries), **{key: entries[0][key] for key in (
                "source_manifest_sha256", "source_frames_sha256")}}
        for row in rows:
            frames[(row["frame"]["capture_run_id"], row["frame"]["frame_id"])] = row["frame"]
    views = []
    for entry in index:
        frame = frames[(entry["capture_run_id"], entry["frame_id"])]
        files = {"rt": f"captures/{entry['rt_rgb']}", "pt": f"captures/{entry['pt_rgb']}",
                 "gt": f"captures/{entry['source_gt']}"}
        views.append(_view(frame, image_root="g2", files=files, gt_sha256=entry["source_gt_sha256"],
                           seed=entry["seed"], capture_id=frame.get("capture_id"), lighting=LIGHTING_CONDITION))
    return views, manifests


def optionb_views(optionb_root) -> tuple[list[dict], dict[str, str]]:
    """Views of Group 2's Option B handoff (verified pairs only) and the sha256 of every pairs.csv read.

    The seed comes from episode.json (pairs.csv has none) and must equal the frame record's; paths are relative to
    optionb_root; the GT is hashed here.
    """
    optionb_root = Path(optionb_root)
    base = optionb_root.joinpath(*OPTIONB_CAPTURES)
    views, pairs_sha256 = [], {}
    for run_dir in sorted(path for path in base.iterdir() if path.is_dir()):
        for episode_dir in sorted(path for path in run_dir.glob("episode_*") if path.is_dir()):
            pairs = episode_dir / "pairs.csv"
            if not pairs.is_file():
                continue
            pairs_sha256[pairs.relative_to(optionb_root).as_posix()] = file_sha256(pairs)
            seed = json.loads((episode_dir / "episode.json").read_text(encoding="utf-8"))["seed"]
            with pairs.open(encoding="utf-8", newline="") as stream:
                verified = [row for row in csv.DictReader(stream) if row["gt_status"] == "verified"]
            for row in verified:
                step_dir = episode_dir / PurePosixPath(row["realtime_rgb"]).parent
                frame = json.loads((step_dir / "frame.json").read_text(encoding="utf-8"))
                if (frame["capture_run_id"], frame["frame_id"], frame["seed"]) != (
                        row["capture_run_id"], int(row["frame_id"]), seed):
                    raise ValueError(f"{step_dir}: frame record disagrees with pairs.csv or episode.json")
                if json.loads((episode_dir / row["component_labels"]).read_text(encoding="utf-8"))["class_ids"] \
                        != FAMILY_IDS:
                    raise ValueError(f"{step_dir}: component_labels.json holds another family table")
                fields = (("rt", "realtime_rgb"), ("pt", "pathtraced_rgb"), ("gt", "component_gt"))
                relative = {key: (episode_dir / row[field]).relative_to(optionb_root).as_posix()
                            for key, field in fields}
                views.append(_view(frame, image_root="optionb", files=relative, seed=seed,
                                   gt_sha256=file_sha256(optionb_root / relative["gt"]), capture_id=row["capture_id"],
                                   lighting=OPTIONB_LIGHTING))
    if not views:
        raise ValueError(f"No verified Option B pairs under {base}")
    return views, pairs_sha256


def camera_pose(frame: dict) -> tuple[np.ndarray, np.ndarray]:
    """Camera position (m) and unit optical axis of one frame record: row 3 and -row 2 of the USD row-vector matrix."""
    if frame.get("matrix_convention") != MATRIX_CONVENTION:
        raise ValueError(f"frame {frame.get('frame_id')}: expected '{MATRIX_CONVENTION}' matrices")
    matrix = np.asarray(frame["camera_world_transform_gt"], dtype=np.float64)
    axis = -matrix[2, :3]
    return matrix[3, :3].copy(), axis / np.linalg.norm(axis)


def route_type(frames: list[dict]) -> str:
    """'total' for a Total NBV flight, 'all_regions' when the flight's selected regions cover all 8, else 'region'.

    selected_regions is a per-frame string ('a|b', '' for Total NBV), so the region set is the union over the flight.
    """
    if {frame.get("inspection_mode") for frame in frames} == {TOTAL_MODE}:
        return "total"
    regions = set().union(*(_regions(frame.get("selected_regions")) for frame in frames))
    return "all_regions" if regions >= REGIONS else "region"


def segment_labels(frames: list[dict]) -> list[str]:
    """'<previous target>-><target>' per frame (input order), scanning the flight by control step.

    The target is the frame's active region, 'total' for a Total NBV flight in inspect or hover, else 'approach';
    the first segment's previous target is 'start'.
    """
    total = route_type(frames) == "total"
    labels = [""] * len(frames)
    previous, current = "start", None
    for i in sorted(range(len(frames)), key=lambda k: frames[k]["control_step"]):
        frame = frames[i]
        target = (frame.get("active_region")
                  or ("total" if total and frame.get("phase") in ("inspect", "hover") else "approach"))
        if target != current:
            previous, current = (current or "start"), target
        labels[i] = f"{previous}->{current}"
    return labels


# ========================================================================================================
# RASTER RUN SELECTION
# ========================================================================================================
def select_raster_run(raster_root, manifest: dict, run_name: str, frame_ids) -> tuple[Path, dict[int, dict]]:
    """Return (run folder, {frame_id: raster_index row}) of one capture's complete Raster run of the source scene.

    Refuses a run that is not complete, does not hold exactly the captured frames, renders another scene, or renders
    at another resolution than the capture (training stacks one crop window over every renderer of a view).
    """
    capture = manifest["capture_run_id"]
    run_dir = Path(raster_root) / capture / run_name
    report = json.loads((run_dir / render_flight.REPORT_NAME).read_text(encoding="utf-8"))
    if report.get("status") != "complete":
        raise ValueError(f"{run_dir}: Raster run status is {report.get('status')!r}, not complete")
    wanted = sorted(int(frame_id) for frame_id in frame_ids)
    if report["frames"]["count"] != len(wanted) or sorted(report["frames"]["ids"]) != wanted:
        raise ValueError(f"{run_dir}: Raster run holds {report['frames']['count']} frames, the capture {len(wanted)}")
    if (report["source"]["scene_sha256"], report["source"]["capture_run_id"]) != (manifest["scene_sha256"], capture):
        raise ValueError(f"{run_dir}: Raster run rendered another scene or capture")
    if [int(value) for value in report.get("resolution") or ()] != [int(value) for value in manifest["resolution"]]:
        raise ValueError(f"{run_dir}: Raster resolution {report.get('resolution')} differs from the capture's "
                         f"{manifest['resolution']}")
    lines = (run_dir / render_flight.INDEX_NAME).read_text(encoding="utf-8").splitlines()
    rows = {row["frame_id"]: row for row in map(json.loads, filter(str.strip, lines))}
    if sorted(rows) != wanted or any(row["schema"] != render_flight.INDEX_SCHEMA for row in rows.values()):
        raise ValueError(f"{run_dir}: {render_flight.INDEX_NAME} does not index exactly the captured frames")
    return run_dir, rows


# ========================================================================================================
# DUPLICATES, NEAREST TRAINING VIEW AND CLUSTERS
# ========================================================================================================
def mark_duplicates(views: list[dict]) -> None:
    """Set duplicate_of to the first view (list order) with the same camera matrix at 1e-4 and the same lighting."""
    first = {}
    for view in views:
        key = (view["lighting"], (np.round(view["cam_matrix"], DUPLICATE_DECIMALS) + 0.0).tobytes())
        view["duplicate_of"] = first.setdefault(key, view["physical_view_id"])
        if view["duplicate_of"] == view["physical_view_id"]:
            view["duplicate_of"] = None


def pose_gaps(pos, axis, ref_pos, ref_axis) -> tuple[np.ndarray, np.ndarray]:
    """(N, M) position gaps in metres and optical-axis gaps in degrees, rounded to GAP_DECIMALS."""
    pos, axis = np.atleast_2d(pos), np.atleast_2d(axis)
    ref_pos, ref_axis = np.atleast_2d(ref_pos), np.atleast_2d(ref_axis)
    metres = np.linalg.norm(pos[:, None, :] - ref_pos[None, :, :], axis=-1)
    cross = np.linalg.norm(np.cross(axis[:, None, :], ref_axis[None, :, :]), axis=-1)
    degrees = np.degrees(np.arctan2(cross, np.einsum("nk,mk->nm", axis, ref_axis)))
    return np.round(metres, GAP_DECIMALS), np.round(degrees, GAP_DECIMALS)


def nearest_train(views: list[dict], train_views: list[dict]) -> None:
    """Give each view its nearest deduplicated training view by s = max(d / 2 m, theta / 10 deg); seen = s < 1."""
    references = [view for view in train_views if view["duplicate_of"] is None]
    if not views:
        return
    metres, degrees = pose_gaps(np.stack([view["pos"] for view in views]), np.stack([view["axis"] for view in views]),
                                np.stack([view["pos"] for view in references]),
                                np.stack([view["axis"] for view in references]))
    score = np.maximum(metres / SEEN_POS_M, degrees / SEEN_ANG_DEG)
    for i, view in enumerate(views):
        j = int(np.argmin(score[i]))
        view.update(nn_train_view=references[j]["physical_view_id"], nn_train_pos_m=float(metres[i, j]),
                    nn_train_ang_deg=float(degrees[i, j]), seen=bool(score[i, j] < 1.0))


def leader_clusters(views: list[dict]) -> None:
    """Per eval set, in (flight, step) order, join the first leader with s < 1 or lead a new cluster.

    Leaders bound a cluster's diameter; connected components would chain a whole orbit into one block.
    """
    by_set = defaultdict(list)
    for view in views:
        by_set[view["eval_set"]].append(view)
    for eval_set, members in by_set.items():
        leaders = []
        for view in sorted(members, key=lambda item: (item["flight_id"], item["step"], item["frame_id"])):
            joined = None
            if leaders:
                metres, degrees = pose_gaps(view["pos"], view["axis"], np.stack([leader["pos"] for leader in leaders]),
                                            np.stack([leader["axis"] for leader in leaders]))
                inside = np.flatnonzero(np.maximum(metres[0] / SEEN_POS_M, degrees[0] / SEEN_ANG_DEG) < 1.0)
                joined = int(inside[0]) if inside.size else None
            if joined is None:
                leaders.append(view)
                joined = len(leaders) - 1
            view["view_cluster"] = f"{eval_set}/c{joined:04d}"


# ========================================================================================================
# ROWS, FINGERPRINT, BUILD AND WRITE
# ========================================================================================================
def renderer_rows(view: dict, raster: dict | None) -> list[dict]:
    """The rt and pt rows of one view, plus its raster row when the view has a Raster frame."""
    base = {key: view.get(key) for key in (*tables.IDENTITY_FIELDS, *tables.ROUTE_FIELDS, *tables.POSE_FIELDS,
                                           "image_root", "lighting")}
    base.update(image_sha256=None, gt_rt_path=None)
    base.update({f"cam_pos_{axis}": float(value) for axis, value in zip("xyz", view["pos"])})
    base.update({f"cam_axis_{axis}": float(value) for axis, value in zip("xyz", view["axis"])})
    counts = {f"gt_px_{name}": int(view["gt_px"].get(name, 0)) for name in CLASS_NAMES}
    rows = [{**base, **counts, "row_id": f"{view['physical_view_id']}:{renderer}", "renderer": renderer,
             "renderer_detail": view["renderer_detail"][renderer], "image_path": view["files"][renderer],
             "gt_path": view["files"]["gt"], "gt_sha256": view["gt_sha256"], "ignore_px_own": view["ignore_px"],
             "ignore_px_union": view["ignore_px"]} for renderer in ("rt", "pt")]
    if raster is not None:
        rows.append({**base, "row_id": f"{view['physical_view_id']}:raster", "renderer": "raster",
                     "renderer_detail": "g3_raster_v1", "image_path": raster["rgb"], "gt_path": raster["mask"],
                     "gt_sha256": raster["mask_sha256"], "gt_rt_path": view["files"]["gt"],
                     **{f"gt_px_{name}": int(raster["mask_counts"][name]) for name in CLASS_NAMES},
                     "ignore_px_own": int(raster["mask_counts"]["ignore"]), "ignore_px_union": raster["ignore_union"],
                     "raster_run": raster["run"], "raster_qc_clipped": raster["clipped"],
                     "raster_qc_black": raster["black"], "raster_hdr_max": raster["hdr_max"]})
    return rows


def train_fingerprint(rows: list[dict]) -> str:
    """sha256 over the sorted (row_id, image_sha256, gt_sha256) of the deduplicated training rows."""
    items = sorted((row["row_id"], row["image_sha256"] or "", row["gt_sha256"] or "") for row in rows
                   if row["split"] == "train" and row["duplicate_of"] is None)
    return hashlib.sha256("".join(f"{a}|{b}|{c}\n" for a, b, c in items).encode()).hexdigest()


def build_dataset(spec: dict, *, g2_root, dataset_id: str | None = None, hash_images: bool = True,
                  expect_train_fingerprint: str | None = None, workers: int = 16) -> tuple[list[dict], dict]:
    """Return (rows, dataset.json) for one checked split spec; nothing is written.

    expect_train_fingerprint refuses a build whose deduplicated training rows differ from an earlier dataset's
    (a val/test wave must not move the training set). The images are only hashed (skipped with hash_images=False,
    which also forbids expect_train_fingerprint).
    """
    if expect_train_fingerprint and not hash_images:
        raise ValueError("A training fingerprint can only be checked with image hashes")
    g2_root = Path(g2_root)
    views, manifests = flight_views(g2_root)
    owner = {capture: name for name in SPLITS for capture in spec["splits"][name]}
    if unknown := sorted((set(owner) | set(spec["excluded"])) - set(manifests)):
        raise ValueError(f"Split spec names captures that are not capture sources: {unknown}")
    if unassigned := sorted(set(manifests) - set(owner) - set(spec["excluded"])):
        raise ValueError(f"Captures neither assigned to a split nor excluded with a reason: {unassigned}")
    views = [view for view in views if view["capture_run_id"] in owner]
    for view in views:
        view["split"] = owner[view["capture_run_id"]]
        view["eval_set"] = None if view["split"] == "train" else view["split"]
    raster, raster_index_sha256 = _raster_frames(g2_root, spec["raster_run"], views, manifests)
    optionb_sha256 = {}
    if spec["optionb_root"]:
        extra, optionb_sha256 = optionb_views(spec["optionb_root"])
        for view in extra:
            view["split"] = view["eval_set"] = "optionb"
        views += extra
    _refuse_seed_overlap(views)

    flights = defaultdict(list)
    for view in views:
        flights[(view["image_root"], view["capture_run_id"])].append(view)
    for members in flights.values():
        frames = [view["frame"] for view in members]
        route, regions = route_type(frames), "|".join(sorted(set().union(*(_regions(f.get("selected_regions"))
                                                                          for f in frames))))
        for view, segment in zip(members, segment_labels(frames)):
            view.update(route_type=route, segment=segment, selected_regions_flight=regions)
    views.sort(key=lambda view: (VIEW_ORDER[view["split"]], view["image_root"], view["capture_run_id"],
                                 view["frame_id"]))
    mark_duplicates(views)
    train_views = [view for view in views if view["split"] == "train"]
    eval_views = [view for view in views if view["split"] != "train"]
    nearest_train(eval_views, train_views)
    leader_clusters(eval_views)

    rows = [row for view in views for row in renderer_rows(view, raster.get(view["physical_view_id"]))]
    data_roots = {"g2": g2_root, "optionb": Path(spec["optionb_root"]) if spec["optionb_root"] else None}
    _hash_and_union(rows, data_roots, hash_images=hash_images, workers=workers)
    fingerprint = train_fingerprint(rows)
    if expect_train_fingerprint and fingerprint != expect_train_fingerprint:
        raise ValueError(f"Training rows changed: fingerprint {fingerprint} != expected {expect_train_fingerprint}")
    probe = sorted((view["physical_view_id"] for view in train_views if view["duplicate_of"] is None),
                   key=lambda name: hashlib.sha256(name.encode()).hexdigest())[:PROBE_VIEWS]
    meta = {
        "schema": DATASET_SCHEMA, "dataset_id": dataset_id, "split_spec": spec, "classes": dict(FAMILY_IDS),
        "ignore_id": IGNORE_ID, "renderers": list(RENDERERS),
        "roots": {name: (str(path) if path is not None else None) for name, path in data_roots.items()},
        "splits": _split_stats(views, rows, spec), "train_fingerprint": fingerprint, "probe_views": probe,
        "seen_rule": {"pos_m": SEEN_POS_M, "ang_deg": SEEN_ANG_DEG, "gap_decimals": GAP_DECIMALS,
                      "duplicate_decimals": DUPLICATE_DECIMALS},
        "raster": {"run": spec["raster_run"],
                   "missing": sorted({view["capture_run_id"] for view in views
                                      if view["image_root"] == "g2" and view["physical_view_id"] not in raster})},
        "inputs": {"captures": {capture: {key: manifest[key] for key in (
                       "source_manifest_sha256", "source_frames_sha256", "index_sha256", "scene_sha256")}
                                for capture, manifest in sorted(manifests.items()) if capture in owner},
                   "raster_index_sha256": raster_index_sha256, "optionb_pairs_sha256": optionb_sha256},
        "build_args": {"hash_images": hash_images, "expect_train_fingerprint": expect_train_fingerprint},
        "code_sha256": {f"dataset/{path.name}": file_sha256(path)
                        for path in sorted(Path(__file__).resolve().parent.glob("*.py"))},
        "row_fields": tables.row_fields(CLASS_NAMES),
    }
    return rows, meta


def write_dataset(out_dir, rows: list[dict], meta: dict) -> None:
    """Write rows.csv, then dataset.json (the completion marker), into a new or empty folder."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Dataset folder is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tables.write_csv(out_dir / tables.ROWS_NAME, rows, meta["row_fields"])
    tables.write_json(out_dir / tables.META_NAME, {**meta, "rows_sha256": file_sha256(out_dir / tables.ROWS_NAME)})


def main(argv=None) -> int:
    """Build a dataset from a split spec into --out (refused when not empty) and print its split statistics."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", type=Path, required=True, help="g3-seg-splits-v1 JSON")
    parser.add_argument("--out", type=Path, required=True, help="new dataset folder <G2>/datasets/<dataset_id>")
    parser.add_argument("--g2-root", type=Path, help="G2_model_output root (default <output root>/G2_model_output)")
    parser.add_argument("--expect-train-fingerprint", help="refuse unless the training rows have this fingerprint")
    parser.add_argument("--no-hash-images", action="store_true", help="skip image hashing (dry runs only)")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    if args.g2_root is None:
        from G2_benchmark.capture.source_index import default_captures_root

        args.g2_root = default_captures_root().parent
    rows, meta = build_dataset(load_split_spec(args.splits), g2_root=args.g2_root, dataset_id=args.out.name,
                               hash_images=not args.no_hash_images,
                               expect_train_fingerprint=args.expect_train_fingerprint, workers=args.workers)
    write_dataset(args.out, rows, meta)
    print(json.dumps({"dataset": str(args.out), "rows": len(rows), "train_fingerprint": meta["train_fingerprint"],
                      "splits": meta["splits"]}), flush=True)
    return 0


# ========================================================================================================
# HELPERS
# ========================================================================================================
def _view(frame: dict, *, image_root: str, files: dict, gt_sha256: str, seed: int, capture_id, lighting: str) -> dict:
    """The renderer-independent record of one captured frame."""
    pos, axis = camera_pose(frame)
    scene = frame["scene"]
    origin = np.asarray(scene.get("mission_origin_m", (0.0, 0.0, 0.0)), dtype=np.float64)
    position = np.asarray(frame["true_state"]["position_m"], dtype=np.float64)
    pathtraced = frame.get("pathtraced") or {}
    return {
        "physical_view_id": f"{frame['capture_run_id']}:{frame['frame_id']}", "image_root": image_root,
        "capture_run_id": frame["capture_run_id"], "capture_id": capture_id, "flight_id": frame["source_flight_id"],
        "seed": int(seed), "episode_id": frame.get("episode_id"), "frame_id": int(frame["frame_id"]),
        "step": int(frame["control_step"]), "sim_time_s": frame.get("sim_time_s"), "phase": frame.get("phase"),
        "capture_kind": frame.get("capture_kind"), "inspection_task_id": frame.get("inspection_task_id"),
        "active_region": frame.get("active_region") or None, "region_visit_id": frame.get("region_visit_id"),
        "region_visit_status": frame.get("region_visit_status") or None, "frame": frame,
        "cam_matrix": np.asarray(frame["camera_world_transform_gt"], dtype=np.float64), "pos": pos, "axis": axis,
        "range_m": float(np.linalg.norm(position - origin)),
        "cam_to_target_center_m": float(np.linalg.norm(pos - np.asarray(scene["visual_target_center_m"]))),
        "files": files, "gt_sha256": gt_sha256, "gt_px": frame["visible_pixel_count"],
        "ignore_px": int(frame["ignore_pixel_count"]), "lighting": lighting,
        "renderer_detail": {"rt": (frame.get("realtime") or {}).get("renderer", "rt"),
                            "pt": f"{pathtraced.get('renderer', 'pt')}:{pathtraced.get('samples_per_pixel')}spp"},
        "duplicate_of": None, "nn_train_view": None, "nn_train_pos_m": None, "nn_train_ang_deg": None,
        "seen": None, "view_cluster": None,
    }


def _regions(value) -> set[str]:
    if not value:
        return set()
    parts = value.split("|") if isinstance(value, str) else list(value)
    return {part.strip() for part in parts if part and part.strip()}


def _raster_frames(g2_root: Path, run_name: str, views: list[dict],
                   manifests: dict) -> tuple[dict[str, dict], dict[str, str]]:
    """({physical_view_id: Raster frame record}, {capture: raster_index sha256}) over captures with run_name."""
    raster_root = g2_root / "raster"
    by_capture = defaultdict(list)
    for view in views:
        by_capture[view["capture_run_id"]].append(view)
    frames, index_sha256 = {}, {}
    for capture, members in sorted(by_capture.items()):
        if not (raster_root / capture / run_name).is_dir():
            continue
        run_dir, rows = select_raster_run(raster_root, manifests[capture], run_name,
                                          [view["frame_id"] for view in members])
        index_sha256[capture] = file_sha256(run_dir / render_flight.INDEX_NAME)
        for view in members:
            row = rows[view["frame_id"]]
            frames[view["physical_view_id"]] = {
                "run": run_name, "rgb": (run_dir / row["files"]["rgb"]).relative_to(g2_root).as_posix(),
                "mask": (run_dir / row["files"]["mask"]).relative_to(g2_root).as_posix(), "mask_sha256": None,
                "mask_counts": row["mask_counts"], "ignore_union": None, "clipped": row["foreground_clipped_fraction"],
                "black": row["foreground_black_fraction"], "hdr_max": row["hdr_max"]}
    return frames, index_sha256


def _refuse_seed_overlap(views: list[dict]) -> None:
    seeds = defaultdict(set)
    for view in views:
        seeds[view["split"]].add(view["seed"])
    names = sorted(seeds)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if shared := sorted(seeds[first] & seeds[second]):
                raise ValueError(f"Splits {first} and {second} share seeds {shared}; split by flight needs new seeds")


def _hash_and_union(rows: list[dict], data_roots: dict, *, hash_images: bool, workers: int) -> None:
    """Fill image_sha256 (when hashing), the Raster masks' gt_sha256 and their RT-union ignore counts in place."""
    def one(row):
        root = data_roots[row["image_root"]]
        if hash_images:
            row["image_sha256"] = file_sha256(root / row["image_path"])
        if row["renderer"] == "raster":
            row["gt_sha256"] = file_sha256(root / row["gt_path"])
            raster_gt, rt_gt = images.decode_mask(root / row["gt_path"]), images.decode_mask(root / row["gt_rt_path"])
            if raster_gt.shape != rt_gt.shape:
                raise ValueError(f"{row['row_id']}: Raster mask {raster_gt.shape} and RT mask {rt_gt.shape} differ")
            row["ignore_px_union"] = int(((raster_gt == IGNORE_ID) | (rt_gt == IGNORE_ID)).sum())

    with ThreadPoolExecutor(max(1, workers)) as pool:
        list(pool.map(one, rows))


def _split_stats(views: list[dict], rows: list[dict], spec: dict) -> dict:
    status = {**spec["status"], "optionb": "final"}
    stats = {}
    for name in (*SPLITS, "optionb"):
        members = [view for view in views if view["split"] == name]
        if not members and name == "optionb":
            continue
        stats[name] = {"status": status[name],
                       "flights": len({(view["image_root"], view["capture_run_id"]) for view in members}),
                       "views": len(members), "views_dedup": sum(view["duplicate_of"] is None for view in members),
                       "rows": sum(row["split"] == name for row in rows),
                       "seeds": sorted({view["seed"] for view in members})}
    return stats


if __name__ == "__main__":
    raise SystemExit(main())
