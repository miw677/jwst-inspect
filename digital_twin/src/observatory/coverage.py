"""Per-frame coverage of the target's labelled components from a mounted camera's rendered semantic segmentation: which components the frame resolves above a pixel floor, written as CSV beside a scientific sequence with a sha256 manifest."""

import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from .common import atomic_json, knob, sha256, utc
from .sequence_grid import frame_indices

SCHEMA = "observatory-coverage-v1"
# labels the renderer emits for everything that is not a component of any body
RENDERER_LABELS = ("BACKGROUND", "UNLABELLED")


def semantic_counts(array, *, backend="cuda"):
    """Count every semantic identifier exactly on the allocation device or an explicit test oracle."""
    if array.dtype.kind not in "iu":
        raise ValueError(f"semantic identifiers must be integers, found {array.dtype}")
    if backend == "numpy-test":
        return np.unique(array, return_counts=True)
    if backend != "cuda":
        raise ValueError(f"unknown coverage backend: {backend}")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU coverage requires a Slurm allocation; numpy-test is an explicit test oracle only")
    import cupy as cp

    device = int(knob("OBS_COVERAGE_DEVICE", 0))
    if not 0 <= device < cp.cuda.runtime.getDeviceCount():
        raise RuntimeError(f"coverage device {device} is outside the allocation's visible CUDA devices")
    with cp.cuda.Device(device):
        ids, counts = cp.unique(cp.asarray(array), return_counts=True)
        return cp.asnumpy(ids), cp.asnumpy(counts)


def frame_coverage(capture_directory, target, body_labels, *, backend="cuda"):
    """Count components only from rendered classes containing the requested target's body label."""
    directory = Path(capture_directory)
    replicator = json.loads((directory / "replicator.json").read_text())
    entries = replicator["annotators"]["semantic_segmentation"]
    if len(entries) != 1:
        raise ValueError(f"expected one semantic segmentation render product in {directory}, found {sorted(entries)}")
    entry = next(iter(entries.values()))
    if not isinstance(entry, dict) or "idToLabels" not in entry:
        raise ValueError(f"semantic segmentation record in {directory} carries no idToLabels map")
    array = np.load(directory / entry["data"]["array_file"], mmap_mode="r", allow_pickle=False)
    if list(array.shape) != list(entry["data"]["shape"]):
        raise ValueError(f"semantic array shape {array.shape} differs from its record {entry['data']['shape']} in {directory}")
    ids, counts = semantic_counts(array, backend=backend)
    labels = {int(key): value["class"] for key, value in entry["idToLabels"].items()}
    pixels = int(array.size)
    rows = {}
    for identifier, count in zip(ids.tolist(), counts.tolist(), strict=True):
        rendered = labels.get(int(identifier), f"id_{identifier}")
        if target.lower() not in {token.lower() for token in rendered.split(",")}:
            continue
        component = component_label(rendered, body_labels)
        if component is None:
            continue
        rows[component] = rows.get(component, 0) + int(count)
    return {"target": target, "frame_pixels": pixels, "components": rows, "labels": sorted(set(labels.values()) - set(RENDERER_LABELS))}


def component_label(rendered, body_labels):
    """The component behind a rendered class string: the renderer joins a prim's class labels with commas, so the body's own label is dropped and what remains names the component; None for renderer labels and bare bodies."""
    if rendered in RENDERER_LABELS:
        return None
    bodies = {label.lower() for label in body_labels}
    tokens = [token for token in rendered.split(",") if token and token.lower() not in bodies]
    return ",".join(sorted(tokens)) if tokens else None


def sequence_coverage(record, target, body_labels, components, minimum_pixels=None, *, backend="cuda"):
    """Coverage rows for every retained frame of a scientific sequence, the per-component summary, and the CSV files with their manifest beside the sequence manifest."""
    floor = int(knob("OBS_COVERAGE_MIN_PIXELS", 64) if minimum_pixels is None else minimum_pixels)
    if floor < 1:
        raise ValueError("OBS_COVERAGE_MIN_PIXELS must be at least one pixel")
    directory = Path(record["manifest"]).parent
    frames = []
    progress_frames = int(knob("OBS_COVERAGE_PROGRESS_FRAMES", 32))
    if progress_frames < 1:
        raise ValueError("OBS_COVERAGE_PROGRESS_FRAMES must be positive")
    print(f"Coverage started sequence={record['id']} target={target} frames={len(record['frames'])} backend={backend} floor_px={floor}", flush=True)
    for completed, frame in enumerate(record["frames"], 1):
        capture = Path(frame["manifest"]).parent
        coverage = frame_coverage(capture, target, body_labels, backend=backend)
        for label in components:
            count = coverage["components"].get(label, 0)
            frames.append(
                {
                    "frame": int(frame["index"]),
                    "et": float(frame["et"]),
                    "camera_path": record.get("camera_path"),
                    "target": target,
                    "component": label,
                    "pixels": count,
                    "frame_fraction": count / coverage["frame_pixels"],
                    "resolved": count >= floor,
                    "capture": str(capture),
                }
            )
        unexpected = sorted(set(coverage["components"]) - set(components))
        if unexpected:
            print(f"Coverage frame {frame['index']} carries labels outside the target's component list: {unexpected}", flush=True)
        if completed % progress_frames == 0:
            print(f"Coverage progress sequence={record['id']} frames={completed}/{len(record['frames'])} backend={backend}", flush=True)
    summary = []
    for label in components:
        rows = [row for row in frames if row["component"] == label]
        resolved = [row for row in rows if row["resolved"]]
        summary.append(
            {
                "component": label,
                "target": target,
                "frames": len(rows),
                "frames_resolved": len(resolved),
                "resolved_fraction": len(resolved) / len(rows) if rows else 0.0,
                "max_pixels": max((row["pixels"] for row in rows), default=0),
                "first_resolved_et": min((row["et"] for row in resolved), default=None),
                "last_resolved_et": max((row["et"] for row in resolved), default=None),
            }
        )
    frames_path = directory / "coverage_frames.csv"
    summary_path = directory / "coverage_summary.csv"
    for path, rows in ((frames_path, frames), (summary_path, summary)):
        temporary = path.with_suffix(".partial.csv")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()) if rows else ["component"])
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    manifest = {
        "schema": SCHEMA,
        "utc": utc(),
        "sequence": record["id"],
        "sequence_manifest": record["manifest"],
        "target": target,
        "camera_path": record.get("camera_path"),
        "minimum_pixels": floor,
        "rule": "a component is resolved in a frame when the renderer's semantic segmentation gives it at least minimum_pixels pixels; occlusion and lighting are the renderer's, sensor noise is not modelled",
        "components": list(components),
        "frames": len(record["frames"]),
        "resolved_components": sum(1 for row in summary if row["frames_resolved"] > 0),
        "files": {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size, "rows": len(rows)} for path, rows in ((frames_path, frames), (summary_path, summary))},
    }
    atomic_json(directory / "coverage_manifest.json", manifest)
    print(
        f"Coverage written sequence={record['id']} target={target} frames={len(record['frames'])} components={len(components)} resolved_components={manifest['resolved_components']} floor_px={floor} path={directory / 'coverage_manifest.json'}",
        flush=True,
    )
    return {"frames": frames, "summary": summary, "manifest": str(directory / "coverage_manifest.json")}


def verify_sequence_coverage(directory, evidence_root, source_attempt=None, *, backend="cuda"):
    """Recompute retained target pixels and compare the complete CSV grid without changing evidence."""
    started = time.perf_counter()
    directory, root = Path(directory).resolve(), Path(evidence_root).resolve()
    original = Path(source_attempt or evidence_root).resolve()
    if not directory.is_relative_to(root):
        raise ValueError(f"coverage directory escapes evidence root: {directory}")

    def retained(value):
        path = Path(value)
        if not path.is_absolute() or not path.is_relative_to(original):
            raise ValueError(f"coverage reference escapes its source attempt: {path}")
        mapped = (root / path.relative_to(original)).resolve(strict=True)
        if not mapped.is_relative_to(root):
            raise ValueError(f"coverage reference escapes retained evidence: {mapped}")
        return mapped

    manifests = {name: directory / name for name in ("manifest.json", "coverage_manifest.json", "coverage_frames.csv")}
    identities = {name: sha256(path) for name, path in manifests.items()}
    source_sha = sha256(__file__)
    record = json.loads(manifests["manifest.json"].read_text())
    coverage = json.loads(manifests["coverage_manifest.json"].read_text())
    frames, components, target = record["frames"], coverage["components"], coverage["target"]
    floor = coverage["minimum_pixels"]
    if not frames or not components or len(set(components)) != len(components) or not isinstance(floor, int) or floor < 1:
        raise ValueError("coverage verification requires frames, unique components and a positive pixel floor")
    if coverage["sequence"] != record["id"] or coverage["frames"] != len(frames) or record.get("coverage", {}).get("target") != target:
        raise ValueError("coverage sequence identity or frame grid disagrees")
    frame_indices(record)
    csv_identity = coverage["files"]["coverage_frames.csv"]
    if identities["coverage_frames.csv"] != csv_identity["sha256"] or manifests["coverage_frames.csv"].stat().st_size != csv_identity["bytes"]:
        raise ValueError("retained coverage CSV differs from its manifest")
    with manifests["coverage_frames.csv"].open(newline="") as stream:
        observations = list(csv.DictReader(stream))
    expected = {(frame["index"], component) for frame in frames for component in components}
    rows = {(int(row["frame"]), row["component"]): row for row in observations}
    if set(rows) != expected or len(rows) != len(observations) or len(rows) != csv_identity["rows"]:
        raise ValueError("coverage CSV omits or duplicates a frame/component pair")
    if backend == "cuda":
        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("GPU coverage verification requires a Slurm allocation")
        import cupy as cp

        device = int(knob("OBS_COVERAGE_DEVICE", 0))
        count = cp.cuda.runtime.getDeviceCount()
        if not 0 <= device < count:
            raise RuntimeError(f"coverage device {device} is outside the allocation's visible CUDA devices")
        properties = cp.cuda.runtime.getDeviceProperties(device)
        name = properties["name"]
        device_receipt = {"backend": backend, "logical_device": device, "visible_devices": count,
                          "name": name.decode() if isinstance(name, bytes) else name,
                          "total_memory_bytes": properties["totalGlobalMem"], "cupy": cp.__version__,
                          "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(), "job_id": os.environ["SLURM_JOB_ID"]}
    elif backend == "numpy-test":
        device_receipt = {"backend": backend, "qualification": "explicit CPU test oracle; not production GPU verification"}
    else:
        raise ValueError(f"unknown coverage backend: {backend}")
    progress_frames = int(knob("OBS_COVERAGE_PROGRESS_FRAMES", 32))
    if progress_frames < 1:
        raise ValueError("OBS_COVERAGE_PROGRESS_FRAMES must be positive")
    print(f"Coverage verification starts sequence={record['id']} target={target} frames={len(frames)} device={device_receipt}", flush=True)
    capture_digest = hashlib.sha256()
    resolved = set()
    total_pixels = 0
    for completed, frame in enumerate(frames, 1):
        capture_path = retained(frame["manifest"])
        before = sha256(capture_path)
        if before != frame["manifest_sha256"]:
            raise ValueError(f"capture manifest differs from sequence: {capture_path}")
        capture = json.loads(capture_path.read_text())
        metadata = {}
        for name in ("state.json", "replicator.json"):
            matches = [item for item in capture["files"] if Path(item["path"]).name == name]
            if len(matches) != 1:
                raise ValueError(f"capture requires one retained {name}: {capture_path}")
            item = matches[0]
            path = retained(item["path"])
            if sha256(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
                raise ValueError(f"capture metadata differs from manifest: {path}")
            metadata[name] = (path, item["sha256"])
        if metadata["replicator.json"][0] != capture_path.parent / "replicator.json":
            raise ValueError("retained segmentation metadata belongs to another capture directory")
        replicator = json.loads(metadata["replicator.json"][0].read_text())
        entries = replicator["annotators"]["semantic_segmentation"]
        if len(entries) != 1:
            raise ValueError("coverage verification requires one semantic render product")
        array_path = (capture_path.parent / next(iter(entries.values()))["data"]["array_file"]).resolve(strict=True)
        arrays = [item for item in capture["files"] if retained(item["path"]) == array_path]
        if not array_path.is_relative_to(capture_path.parent) or len(arrays) != 1 or array_path.stat().st_size != arrays[0]["bytes"]:
            raise ValueError("semantic array is not a retained buffer in this capture")
        def buffer_identity():
            stat = array_path.stat()
            return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

        array_stat = buffer_identity()
        state = json.loads(metadata["state.json"][0].read_text())
        camera = record.get("camera_path") or ""
        if state["snapshot"]["et"] != frame["et"] or (state["camera"]["path"] or "") != camera:
            raise ValueError(f"capture epoch or camera differs from its sequence frame: {capture_path}")
        actual = frame_coverage(capture_path.parent, target, [*state["body_names"], target], backend=backend)
        total_pixels += actual["frame_pixels"]
        for component in components:
            row = rows[(frame["index"], component)]
            count = actual["components"].get(component, 0)
            visible = count >= floor
            if (row["target"] != target or float(row["et"]) != frame["et"] or row["camera_path"] != camera
                    or retained(row["capture"]) != capture_path.parent):
                raise ValueError(f"coverage row target, epoch, camera or capture differs: frame={frame['index']} component={component}")
            if (int(row["pixels"]) != count or float(row["frame_fraction"]) != count / actual["frame_pixels"]
                    or row["resolved"].lower() != str(visible).lower()):
                raise ValueError(f"coverage pixels disagree with retained segmentation: frame={frame['index']} component={component} stored={row['pixels']} actual={count}")
            if visible:
                resolved.add(component)
        if sha256(capture_path) != before or any(sha256(path) != digest for path, digest in metadata.values()) or buffer_identity() != array_stat:
            raise ValueError(f"capture evidence changed during coverage verification: {capture_path}")
        capture_digest.update(f"{frame['index']}:{before}\n".encode())
        if completed % progress_frames == 0 or completed == len(frames):
            print(f"Coverage verification progress sequence={record['id']} frames={completed}/{len(frames)} pixels={total_pixels} backend={backend}", flush=True)
    if len(resolved) != coverage["resolved_components"]:
        raise ValueError("coverage resolved-component total differs from retained segmentation")
    if identities != {name: sha256(path) for name, path in manifests.items()} or sha256(__file__) != source_sha:
        raise ValueError("coverage manifests, CSV or verifier source changed during verification")
    result = {"schema": "observatory-coverage-verification-v1", "status": "passed", "sequence": record["id"], "target": target,
              "frames": len(frames), "rows": len(rows), "pixels_examined": total_pixels, "resolved_components": len(resolved),
              "elapsed_s": time.perf_counter() - started, "device": device_receipt, "manifest_sha256": identities,
              "capture_manifests_sha256": capture_digest.hexdigest(), "verifier_sha256": source_sha,
              "qualification": "pixel counts recomputed read-only; full buffer hashes are validated separately before this audit"}
    print(f"Coverage verification completed sequence={record['id']} target={target} frames={len(frames)} rows={len(rows)} elapsed_s={result['elapsed_s']:.6f}", flush=True)
    return result


def target_components(stage, target):
    """The semantic component classes authored under a target body in the stage, apart from the body's own label."""
    from pxr import Usd, UsdSemantics

    root = stage.GetPrimAtPath(f"/World/Bodies/{target}")
    if not root or not root.IsValid():
        raise ValueError(f"target {target} is absent from the stage")
    labels = set()
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdSemantics.LabelsAPI):
            for instance in UsdSemantics.LabelsAPI.GetAll(prim):
                labels.update(str(label) for label in (instance.GetLabelsAttr().Get() or []))
    return sorted(label for label in labels if label.lower() != target.lower())
