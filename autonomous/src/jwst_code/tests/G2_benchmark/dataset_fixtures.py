"""Synthetic capture sources, Raster runs and Option B handoffs shaped like the workstation's, for CPU tests.

frame/archive/write_source were first written for test_source_index.py; the pose, region and image options, the
Raster run and the Option B handoff serve the dataset, training and scoring tests.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math

import numpy as np

from G2_benchmark.capture.pose_restore import MATRIX_CONVENTION
from G2_benchmark.capture.source_index import SOURCE_SCHEMA, file_sha256, value_sha256


# Original records name the retired raw tree of whichever account captured them.
OLD_ACCOUNT = "olduser"
OLD_RAW = f"/data/scratch/{OLD_ACCOUNT}/group2_model/datasets/raw/"
EPISODE = "episode_01792715868273604498_15cc85a3dd5f4240b5ed8a8312f6530e"
FLIGHT_A, FLIGHT_B = "scripted_seed1009_sensor_L0_a01", "scripted_seed1002_sensor_antenna_L0_a01"
LIVE_FILES = {"realtime_rgb": "rgb_rt.png", "pathtraced_rgb": "rgb_pt.png", "semantic_gt": "semantic_segmentation.png",
              "semantic_labels": "class_mapping.json", "component_gt": "component_ids.png",
              "component_labels": "component_labels.json"}
FAMILY_IDS = {"background": 0, "mirror": 1, "structure": 2, "sunshield": 3, "bus": 4, "solar_array": 5, "antenna": 6,
              "sensor": 7, "mli": 8, "inspector": 9}
TARGET_CENTER = [-4.46, 0.0, 5.23]


# ========================================================================================================
# POSES AND IMAGES
# ========================================================================================================
def look_at(position, target=(0.0, 0.0, 0.0)) -> list[list[float]]:
    """USD row-vector camera matrix at position looking at target (+Z up): rows x, y, z = -forward, translation."""
    position, target = np.asarray(position, float), np.asarray(target, float)
    forward = (target - position) / np.linalg.norm(target - position)
    z = -forward
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return [[*x, 0.0], [*y, 0.0], [*z, 0.0], [*position, 1.0]]


def orbit_position(angle_deg: float, radius: float = 27.0, height: float = 0.0) -> list[float]:
    angle = math.radians(angle_deg)
    return [radius * math.cos(angle), radius * math.sin(angle), height]


def png_bytes(array: np.ndarray) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def synthetic_mask(frame_id: int, shape=(64, 80), *, ignore_band: bool = False, shift: int = 0) -> np.ndarray:
    """A uint8 family mask: background with blocks of four or more classes that move with the frame id."""
    height, width = shape
    mask = np.zeros(shape, dtype=np.uint8)
    offset = (frame_id * 4 + shift) % 16
    mask[8:40, 8 + offset:40 + offset] = 3                      # sunshield
    mask[16:32, 16 + offset:28 + offset] = 1                    # mirror
    mask[40:56, 44:60] = 4                                      # bus
    mask[44:52, 64 - frame_id % 4:72 - frame_id % 4] = 6        # antenna
    mask[2:6, 70:76] = 7                                        # sensor
    if ignore_band:
        mask[56:60, :] = 255
    return mask


def synthetic_rgb(mask: np.ndarray, salt: int = 0, alpha: bool = True) -> np.ndarray:
    """RGB(A) whose colour follows the mask class, with deterministic noise; alpha 255 like the RTX captures."""
    rng = np.random.default_rng(salt)
    base = np.array([[10, 10, 10], [200, 200, 220], [120, 90, 60], [180, 160, 200], [90, 90, 90], [30, 30, 160],
                     [220, 220, 220], [250, 40, 40], [200, 180, 40], [0, 0, 0]], dtype=np.int16)
    rgb = base[np.where(mask == 255, 0, mask)] + rng.integers(-8, 9, size=(*mask.shape, 3))
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return np.dstack([rgb, np.full(mask.shape, 255, np.uint8)]) if alpha else rgb


# ========================================================================================================
# CAPTURE SOURCES
# ========================================================================================================
def frame(capture_run_id, flight, frame_id, step, *, seed=1009, position=None, mode="segment_total_nbv",
          selected="sensor", active=None, counts=None, ignore=None):
    """Frame record with the field shapes of a captured source row (paths under the retired raw tree)."""
    archive = f"{OLD_RAW}{flight}/captures/cadence_50/{EPISODE}/step_{step:08d}/frame.json"
    live = f"{OLD_RAW}{flight}/captures/mode_0/pair_{frame_id:032x}/"
    phase = "approach" if step == 0 else "inspect"
    position = orbit_position(frame_id * 3.0) if position is None else position
    return {"frame_id": frame_id, "run_id": capture_run_id, "capture_run_id": capture_run_id,
            "source_flight_id": flight, "episode_id": 1, "seed": seed, "control_step": step,
            "sim_time_s": step * 0.1, "phase": phase, "episode_key": EPISODE,
            "freeze_check": "passed", "quaternion_order": "xyzw", "matrix_convention": MATRIX_CONVENTION,
            "camera_world_transform_gt": look_at(position), "true_state": {"position_m": list(position)},
            "scene": {"visual_target_center_m": TARGET_CENTER, "mission_origin_m": [0.0, 0.0, 0.0]},
            "inspection_mode": mode, "selected_regions": selected, "inspection_task_id": 1,
            "active_region": ("" if step == 0 else selected.split("|")[0]) if active is None else active,
            "region_visit_id": 0 if step == 0 else 1, "region_visit_status": "" if step == 0 else "inspecting",
            "capture_kind": "automatic", "capture_id": f"capture_{capture_run_id}_{frame_id:04d}",
            "realtime": {"renderer": "RealTimePathTracing"},
            "pathtraced": {"renderer": "PathTracing", "samples_per_pixel": 128},
            "image_storage": {"schema": "group3-image-storage-v1", "root": f"{OLD_RAW}{flight}/captures",
                              "save_mode": 0, "save_interval_steps": 50, "archive_selected": True,
                              "archive_record": archive,
                              "path_lifetime": "live cache; archive availability requires checking archive_record"},
            **{field: live + name for field, name in LIVE_FILES.items()},
            "visible_pixel_count": counts if counts is not None else
            {"background": 4174223 - frame_id, "mirror": 272387 + frame_id, "inspector": 0},
            "ignore_pixel_count": (46266 if frame_id == 1 else 0) if ignore is None else ignore}


def archive(captures, flight, step):
    return captures / "raw" / flight / "captures" / "cadence_50" / EPISODE / f"step_{step:08d}"


def write_source(captures, capture_run_id, flight, steps, *, images=None, **frame_options):
    """Write one source as the capture export does, plus its archived RT/PT/GT files under captures/raw.

    images(frame_id) -> {"rt": bytes, "pt": bytes, "gt": bytes} gives real files (default: short fake bytes);
    frame_options go to frame() (seed, mode, selected, ...); a callable value is called with the frame id.
    """
    source = captures / "sources" / capture_run_id
    source.mkdir(parents=True)
    (source / "source_scene.usdc").write_bytes(b"flattened scene " + capture_run_id.encode())
    manifest = {"schema": SOURCE_SCHEMA, "scene_file": "source_scene.usdc",
                "scene_sha256": file_sha256(source / "source_scene.usdc"), "lighting_condition": "L0_formal_fixed",
                "lighting_state_sha256": "4" * 64, "capture_run_id": capture_run_id, "source_flight_id": flight,
                "resolution": [2464, 2056]}
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    lines = []
    for frame_id, step in enumerate(steps):
        options = {key: (value(frame_id) if callable(value) else value) for key, value in frame_options.items()}
        record = frame(capture_run_id, flight, frame_id, step, **options)
        payload = images(frame_id) if images else {"rt": b"rt", "pt": b"pt",
                                                   "gt": f"component ids {capture_run_id} {frame_id}".encode()}
        mask = source / "source_frames" / f"{frame_id:06d}" / "component_ids.png"
        mask.parent.mkdir(parents=True)
        mask.write_bytes(payload["gt"])
        directory = archive(captures, flight, step)
        directory.mkdir(parents=True)
        (directory / "frame.json").write_text(json.dumps(record), encoding="utf-8")
        (directory / "rgb_rt.png").write_bytes(payload["rt"])
        (directory / "rgb_pt.png").write_bytes(payload["pt"])
        (directory / "component_ids.png").write_bytes(payload["gt"])
        row = {"frame": record, "source_component_gt": mask.relative_to(source).as_posix(),
               "source_component_gt_sha256": hashlib.sha256(payload["gt"]).hexdigest(),
               "scene_sha256": manifest["scene_sha256"], "lighting_state_sha256": manifest["lighting_state_sha256"],
               "light_world_transforms": {"/World/envs/env_0/Environment/Sun": [[1, 0, 0, 0], [0, 1, 0, 0],
                                                                                [0, 0, 1, 0], [0, 0, 0, 1]]},
               "source_frame_sha256": value_sha256(record)}
        row["source_record_sha256"] = value_sha256(row)
        lines.append(json.dumps(row, allow_nan=False))
    (source / "frames.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return source


# ========================================================================================================
# RASTER RUNS AND OPTION B
# ========================================================================================================
def write_raster_run(g2_root, capture_run_id, run_name, frames, *, status="complete", scene_sha256=None):
    """Write raster/<capture>/<run>/ with report.json, raster_index.jsonl and frame_<id>/{rgb_raster, component_ids}.

    frames: [(frame_id, rgb uint8 HxWx3, mask uint8 HxW)]. scene_sha256 defaults to the source manifest's.
    """
    source = g2_root / "captures" / "sources" / capture_run_id
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    run_dir = g2_root / "raster" / capture_run_id / run_name
    run_dir.mkdir(parents=True)
    lines = []
    for frame_id, rgb, mask in frames:
        frame_dir = run_dir / f"frame_{frame_id:06d}"
        frame_dir.mkdir()
        (frame_dir / "rgb_raster.png").write_bytes(png_bytes(rgb))
        (frame_dir / "component_ids.png").write_bytes(png_bytes(mask))
        counts = {name: int((mask == value).sum()) for name, value in FAMILY_IDS.items()}
        lines.append(json.dumps({
            "schema": "g3-raster-index-v1", "frame_id": frame_id, "capture_run_id": capture_run_id,
            "source_flight_id": manifest["source_flight_id"], "frame_dir": frame_dir.name,
            "mask_counts": {**counts, "ignore": int((mask == 255).sum())}, "hdr_max": 3.5,
            "files": {"rgb": f"{frame_dir.name}/rgb_raster.png", "mask": f"{frame_dir.name}/component_ids.png"},
            "foreground_pixels": int((mask != 0).sum()), "foreground_clipped_fraction": 0.0,
            "foreground_black_fraction": 0.01}))
    (run_dir / "raster_index.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    report = {"schema": "g3-raster-flight-report-v1", "status": status,
              "source": {"capture_run_id": capture_run_id, "scene_sha256": scene_sha256 or manifest["scene_sha256"]},
              "frames": {"count": len(frames), "ids": [frame_id for frame_id, _, _ in frames]},
              "resolution": list(manifest["resolution"])}
    (run_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return run_dir


def write_optionb(root, run_id, seed, steps, *, shape=(64, 80), angle0=200.0, unverified=()):
    """Write one Option B flight run (group2/optionB/auto_capture/<run>/episode_*/) with real PNGs."""
    episode_dir = root / "group2" / "optionB" / "auto_capture" / run_id / f"episode_{seed:020d}_x"
    episode_dir.mkdir(parents=True)
    (episode_dir / "episode.json").write_text(json.dumps({"seed": seed, "episode_id": 1}), encoding="utf-8")
    capture_run_id = f"capture_ob{seed:010d}"
    fields = ["capture_id", "source_flight_id", "capture_run_id", "frame_id", "episode_id", "control_step",
              "sim_time_s", "capture_kind", "realtime_rgb", "pathtraced_rgb", "semantic_gt", "semantic_labels",
              "component_gt", "component_labels", "gt_status"]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for frame_id, step in enumerate(steps):
        step_dir = episode_dir / f"step_{step:08d}"
        step_dir.mkdir()
        mask = synthetic_mask(frame_id, shape, shift=5)
        counts = {name: int((mask == value).sum()) for name, value in FAMILY_IDS.items()}
        record = frame(capture_run_id, f"{run_id}_group1", frame_id, step, seed=seed, mode="total_nbv", selected="",
                       active="", counts=counts, ignore=int((mask == 255).sum()),
                       position=orbit_position(angle0 + frame_id * 7.0, radius=31.0, height=2.0))
        record["capture_id"] = f"capture_{seed}_{frame_id:04d}"
        (step_dir / "frame.json").write_text(json.dumps(record), encoding="utf-8")
        (step_dir / "rgb_rt.png").write_bytes(png_bytes(synthetic_rgb(mask, salt=seed * 100 + frame_id)))
        (step_dir / "rgb_pt.png").write_bytes(png_bytes(synthetic_rgb(mask, salt=seed * 100 + frame_id + 1)))
        (step_dir / "component_ids.png").write_bytes(png_bytes(mask))
        (step_dir / "component_labels.json").write_text(json.dumps(
            {"class_ids": FAMILY_IDS, "ignore_id": 255, "visible_pixel_count": counts}), encoding="utf-8")
        writer.writerow({"capture_id": record["capture_id"], "source_flight_id": record["source_flight_id"],
                         "capture_run_id": capture_run_id, "frame_id": frame_id, "episode_id": 1,
                         "control_step": step, "sim_time_s": step * 0.1, "capture_kind": "auto",
                         "realtime_rgb": f"{step_dir.name}/rgb_rt.png", "pathtraced_rgb": f"{step_dir.name}/rgb_pt.png",
                         "semantic_gt": f"{step_dir.name}/semantic_segmentation.png",
                         "semantic_labels": f"{step_dir.name}/class_mapping.json",
                         "component_gt": f"{step_dir.name}/component_ids.png",
                         "component_labels": f"{step_dir.name}/component_labels.json",
                         "gt_status": "unverified" if frame_id in unverified else "verified"})
    (episode_dir / "pairs.csv").write_text(buffer.getvalue(), encoding="utf-8")
    return episode_dir


# ========================================================================================================
# A COMPLETE SYNTHETIC G2 ROOT
# ========================================================================================================
def image_payload(capture_salt: int, *, ignore_frames=(), shape=(64, 80)):
    """images() callback for write_source: real RT/PT RGBA PNGs and a family mask per frame."""
    def images(frame_id):
        mask = synthetic_mask(frame_id + capture_salt, shape, ignore_band=frame_id in ignore_frames)
        return {"rt": png_bytes(synthetic_rgb(mask, salt=capture_salt * 1000 + frame_id)),
                "pt": png_bytes(synthetic_rgb(mask, salt=capture_salt * 1000 + frame_id + 500)),
                "gt": png_bytes(mask)}
    return images


def mask_counts(mask: np.ndarray) -> dict:
    return {name: int((mask == value).sum()) for name, value in FAMILY_IDS.items()}


def write_flight(g2_root, capture_run_id, flight, steps, *, seed, salt, angle0=0.0, selected="sensor",
                 mode="segment_total_nbv", raster_run="g3_raster_v1_test", raster=True, ignore_frames=(),
                 shape=(64, 80), active=None, position=None):
    """One capture source with real images (and a matching Raster run) under g2_root.

    position(frame_id) overrides the default orbit angle0 + 5 deg per frame.
    """
    def counts(frame_id):
        return mask_counts(synthetic_mask(frame_id + salt, shape, ignore_band=frame_id in ignore_frames))

    def ignore(frame_id):
        return int((synthetic_mask(frame_id + salt, shape, ignore_band=frame_id in ignore_frames) == 255).sum())

    options = {"seed": seed, "mode": mode, "selected": selected, "counts": counts, "ignore": ignore,
               "position": position or (lambda frame_id: orbit_position(angle0 + frame_id * 5.0))}
    if active is not None:
        options["active"] = active
    write_source(g2_root / "captures", capture_run_id, flight, steps,
                 images=image_payload(salt, ignore_frames=ignore_frames, shape=shape), **options)
    if raster:
        frames = []
        for frame_id in range(len(steps)):
            mask = synthetic_mask(frame_id + salt, shape)
            mask[mask == 1] = np.where(frame_id % 2, 1, 3)       # the Raster disagrees on mirror every other frame
            frames.append((frame_id, synthetic_rgb(mask, salt=salt * 7 + frame_id, alpha=False), mask))
        write_raster_run(g2_root, capture_run_id, raster_run, frames)


def write_g2_root(g2_root, *, optionb=True, val=True, shape=(64, 80)):
    """Three training flights, one val flight and (optionally) one Option B run; returns the split spec dict."""
    write_flight(g2_root, "capture_aaaa00000001", "scripted_seed1001_L0", [0, 50, 100, 150, 200, 250], seed=1001,
                 salt=1, selected="mirror|structure|sunshield|bus|solar_array|antenna|sensor|mli", shape=shape)
    write_flight(g2_root, "capture_aaaa00000002", "scripted_seed1002_sensor_L0", [0, 50, 100, 150], seed=1002,
                 salt=2, angle0=40.0, ignore_frames=(1,), shape=shape)
    # Same seed as 0002: its approach frame repeats 0002's camera exactly (a duplicate), the rest fly elsewhere.
    write_flight(g2_root, "capture_aaaa00000003", "scripted_seed1002_antenna_L0", [0, 50, 100, 150], seed=1002,
                 salt=2, selected="antenna", shape=shape,
                 position=lambda frame_id: orbit_position(40.0 if frame_id == 0 else 120.0 + frame_id * 5.0))
    if val:
        write_flight(g2_root, "capture_bbbb00000001", "scripted_seed2001_sensor_L0", [0, 50, 100, 150], seed=2001,
                     salt=3, angle0=1.0, shape=shape)
    if optionb:
        write_optionb(g2_root / "optionb", "20261017_0814_scripted_webrtc_5949", 50, [0, 50, 100, 150], shape=shape)
    return {"schema": "g3-seg-splits-v1", "name": "synthetic", "raster_run": "g3_raster_v1_test",
            "splits": {"train": ["capture_aaaa00000001", "capture_aaaa00000002", "capture_aaaa00000003"],
                       "val": ["capture_bbbb00000001"] if val else [], "test": []},
            "status": {"val": "final" if val else "absent", "test": "absent"}, "excluded": {},
            "optionb_root": str(g2_root / "optionb") if optionb else None}


def write_originals(g2_root, kinds=("unet",), seeds=(1, 2, 3)):
    """Random-weight originals at inputs/models/<kind>/seed<k>/unet_best.pt with a matching manifest."""
    import torch

    from G2_benchmark.models.checkpoints import ORIGINAL_MANIFEST, build_original

    entries = []
    for kind in kinds:
        for seed in seeds:
            torch.manual_seed(seed)
            path = g2_root / "inputs" / "models" / kind / f"seed{seed}" / "unet_best.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(build_original(kind).state_dict(), path)
            entries.append({"model": kind, "seed": seed, "path": f"/data/scratch/{OLD_ACCOUNT}/group2_model/x.pt",
                            "bytes": path.stat().st_size, "sha256": file_sha256(path), "state": "copied"})
    manifest = g2_root / ORIGINAL_MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"schema": "group2-original-models-v1", "models": entries}), encoding="utf-8")


def write_variant_runs(dataset_dir, out_root, variants: int = 2, *, shift: int = 40) -> list:
    """Randomized Raster runs (G2_benchmark.raster.randomize's layout), one folder per capture run, for every training
    view of a built dataset. Variant k is the view's nominal Raster image with every value shifted by k x shift
    (mod 256), so a training crop shows which image it came from. Returns the run folders."""
    from G2_benchmark.dataset.images import decode_rgb
    from G2_benchmark.dataset.tables import read_dataset, roots

    rows, meta = read_dataset(dataset_dir)
    data_roots, runs = roots(meta), {}
    for row in rows:
        if row["split"] != "train" or row["renderer"] != "raster":
            continue
        capture, frame_id = row["physical_view_id"].rsplit(":", 1)
        folder = out_root / capture
        nominal = decode_rgb(data_roots[row["image_root"]] / row["image_path"]).astype(np.int64)
        for variant in range(1, variants + 1):
            relative = f"frame_{int(frame_id):06d}/rgb_raster_dr{variant:02d}.png"
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png_bytes((nominal + variant * shift) % 256))
            runs.setdefault(folder, []).append({
                "schema": "g3-raster-randomized-index-v1", "capture_run_id": capture, "frame_id": int(frame_id),
                "variant": variant, "file": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    for folder, index in runs.items():
        (folder / "randomization_index.jsonl").write_text("".join(json.dumps(row) + "\n" for row in index),
                                                          encoding="utf-8")
        (folder / "report.json").write_text(json.dumps({
            "schema": "g3-raster-randomized-report-v1", "status": "complete", "images": len(index), "seed": 50,
            "randomization": {"sha256": "f" * 64}}), encoding="utf-8")
    return sorted(runs)
