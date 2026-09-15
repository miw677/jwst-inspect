"""Read existing Group 2 Factory releases and validate their paired frame metadata.

This reader consumes the flat release layout; live capture and our episode archives have separate interfaces.
Camera world position describes the viewpoint, not the Inspector's body state. No state is inferred from images.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


# ========================================================================================================
# FILE CONTRACT: RENDERER NAMES, PAIR CONTROLS AND CONTRACT ERRORS
# ========================================================================================================
SUPPORTED_RENDERERS = frozenset({"realtime", "pathtraced"})
PAIR_CONTROL_FIELDS = (
    "same_randomized_state", "same_camera", "same_render_product",
    "same_resolution", "renderer_only_difference",
)


class Group2ContractError(ValueError):
    """Raised when Group 2 data cannot satisfy the reader's expected metadata contract."""


# ========================================================================================================
# FRAME DATA: CAMERA METADATA, MODEL INPUT AND PAIRED ARTIFACTS
# ========================================================================================================
@dataclass(frozen=True, slots=True)
class CameraMetadata:
    """Factory camera paths, world-space viewpoint/aim point in metres and copied intrinsics."""

    camera_path: str
    target_path: str
    position_world_m: tuple[float, float, float]
    look_at_world_m: tuple[float, float, float]
    intrinsics: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Group2ModelInput:
    """Paths and metadata supplied to a perception model; image decoding belongs to that model."""

    frame_id: int
    renderer: str
    rgb_path: Path
    depth_path: Path
    camera: CameraMetadata
    frame_metadata: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Group2FrameBundle:
    """One paired Factory frame; paths and metadata are retained without eagerly loading image arrays."""

    # Shared identity, image size (width, height) and camera.
    frame_id: int
    run_id: str
    seed: int
    resolution: tuple[int, int]
    camera: CameraMetadata

    # Two RGB views of the same reported state, followed by shared auxiliary artifacts.
    realtime_rgb_path: Path
    pathtraced_rgb_path: Path
    depth_path: Path
    semantic_segmentation_path: Path
    bbox_path: Path
    refined_bbox_path: Path

    # Original sidecars remain available to downstream consumers.
    frame_metadata: Mapping[str, Any]
    pair_metadata: Mapping[str, Any]
    depth_statistics: Mapping[str, Any]
    segmentation_classes: Mapping[str, Any]

    # --- Renderer selection and access checks ------------------------------------------------------------
    def rgb_path(self, renderer: str) -> Path:
        """Return the selected RGB path; reject unknown renderer names without decoding the image."""
        if renderer == "realtime":
            return self.realtime_rgb_path
        if renderer == "pathtraced":
            return self.pathtraced_rgb_path
        raise Group2ContractError(f"renderer must be one of {sorted(SUPPORTED_RENDERERS)}")

    def require_readable_model_inputs(self, renderer: str, *, include_depth: bool = False) -> None:
        """Check current read access for the selected RGB and, when requested, depth; return no data."""
        paths = [self.rgb_path(renderer)]
        if include_depth:
            paths.append(self.depth_path)
        for path in paths:
            if not os.access(path, os.R_OK):
                raise PermissionError(f"Group 2 artifact is not readable: {path}")

    # --- Lazy model input and depth loading --------------------------------------------------------------
    def model_input(self, renderer: str) -> Group2ModelInput:
        """Build model input after checking RGB access; depth is a path, not an eagerly checked/loaded array."""
        self.require_readable_model_inputs(renderer)
        return Group2ModelInput(
            frame_id=self.frame_id, renderer=renderer, rgb_path=self.rgb_path(renderer),
            depth_path=self.depth_path, camera=self.camera, frame_metadata=self.frame_metadata,
        )

    def load_depth(self) -> np.ndarray:
        """Load depth without pickle and require (height, width); retain the stored NumPy dtype."""
        depth = np.load(self.depth_path, allow_pickle=False)
        expected_shape = (self.resolution[1], self.resolution[0])
        if depth.shape != expected_shape:
            raise Group2ContractError(f"depth shape {depth.shape} does not match {expected_shape}")
        return depth


# ========================================================================================================
# DATASET LIFECYCLE: OPEN RELEASE, DISCOVER FRAMES, LOAD ONE FRAME, RESOLVE ARTIFACTS
# ========================================================================================================
class Group2Dataset:
    """Read the flat Factory layout: run_manifest.json beside a dataset/ directory of frame artifacts."""

    # --- Release initialization and frame discovery ------------------------------------------------------
    def __init__(self, release_root: str | Path) -> None:
        """Resolve the release root, require its dataset directory and load the run manifest as an object."""
        self.release_root = Path(release_root).expanduser().resolve()
        self.dataset_root = self.release_root / "dataset"
        if not self.dataset_root.is_dir():
            raise FileNotFoundError(self.dataset_root)
        self.run_manifest = _read_json_object(self.release_root / "run_manifest.json")

    def frame_ids(self) -> tuple[int, ...]:
        """Discover and numerically sort frame sidecar IDs; reject filenames with non-integer suffixes."""
        frame_ids: list[int] = []
        for path in self.dataset_root.glob("frame_*.json"):
            try:
                frame_ids.append(int(path.stem.removeprefix("frame_")))
            except ValueError as exc:
                raise Group2ContractError(f"invalid Factory frame filename: {path.name}") from exc
        return tuple(sorted(frame_ids))

    def __len__(self) -> int:
        """Count the currently discoverable sidecars without loading all frames."""
        return len(self.frame_ids())

    def __iter__(self) -> Iterator[Group2FrameBundle]:
        """Load frames lazily in numeric ID order, propagating each frame's contract errors."""
        for frame_id in self.frame_ids():
            yield self.load_frame(frame_id)

    # --- One-frame loading in file, validation and result order -------------------------------------------
    def load_frame(self, frame_id: int) -> Group2FrameBundle:
        """Read four JSON sidecars, validate pair/camera/run identity and require the referenced artifacts."""
        if frame_id < 0:
            raise Group2ContractError("frame_id cannot be negative")
        stem = f"{frame_id:04d}"

        # Each JSON reader checks existence once; keep the established read and error order.
        frame = _read_json_object(self.dataset_root / f"frame_{stem}.json")
        pair = _read_json_object(self.dataset_root / f"counterfactual_pair_{stem}.json")
        depth_statistics = _read_json_object(self.dataset_root / f"depth_statistics_{stem}.json")
        segmentation_classes = _read_json_object(self.dataset_root / f"segmentation_classes_{stem}.json")

        resolution = _validate_frame_pair(pair, frame_id)
        camera = _read_camera_metadata(frame, pair)
        run_id, seed = _read_experiment_identity(frame, self.run_manifest)

        return Group2FrameBundle(
            frame_id=frame_id, run_id=run_id, seed=seed, resolution=resolution, camera=camera,
            realtime_rgb_path=self._resolve_paired_rgb_path(pair, "realtime"),
            pathtraced_rgb_path=self._resolve_paired_rgb_path(pair, "pathtraced"),
            depth_path=self._require_artifact_path(f"depth_{stem}.npy"),
            semantic_segmentation_path=self._require_artifact_path(f"semantic_segmentation_{stem}.png"),
            bbox_path=self._require_artifact_path(f"bbox_{stem}.json"),
            refined_bbox_path=self._require_artifact_path(f"refined_bbox_{stem}.json"),
            frame_metadata=frame, pair_metadata=pair,
            depth_statistics=depth_statistics, segmentation_classes=segmentation_classes,
        )

    # --- Private artifact resolution --------------------------------------------------------------------
    def _require_artifact_path(self, name: str) -> Path:
        """Return an existing artifact under dataset/; callers provide a filename, not a remote location."""
        path = self.dataset_root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def _resolve_paired_rgb_path(self, pair: Mapping[str, Any], renderer: str) -> Path:
        """Resolve a renderer's recorded RGB basename within this copied release and require the file."""
        entry = pair.get(renderer)
        if not isinstance(entry, Mapping) or "rgb" not in entry:
            raise Group2ContractError(f"pair is missing {renderer}.rgb")
        # Factory sidecars store absolute workstation paths; use the basename for a relocated release.
        return self._require_artifact_path(Path(str(entry["rgb"])).name)


# ========================================================================================================
# PRIVATE METADATA VALIDATION: PAIR CONTROLS, CAMERA RECORD AND EXPERIMENT IDENTITY
# ========================================================================================================
def _validate_frame_pair(pair: Mapping[str, Any], frame_id: int) -> tuple[int, int]:
    """Require matching frame ID and five explicitly true pair controls; return (width, height)."""
    if int(pair.get("frame_id", -1)) != frame_id:
        raise Group2ContractError("counterfactual pair frame_id mismatch")
    controls = pair.get("controls")
    if not isinstance(controls, Mapping):
        raise Group2ContractError("counterfactual pair controls are missing")
    failed_controls = [name for name in PAIR_CONTROL_FIELDS if controls.get(name) is not True]
    if failed_controls:
        raise Group2ContractError("counterfactual controls are not proven: " + ", ".join(failed_controls))
    return _parse_resolution(pair.get("resolution"))


def _read_camera_metadata(frame: Mapping[str, Any], pair: Mapping[str, Any]) -> CameraMetadata:
    """Select the pair's camera or the sole available camera, then validate its target, vectors and intrinsics."""
    cameras = frame.get("cameras")
    if not isinstance(cameras, Mapping) or not cameras:
        raise Group2ContractError("Factory frame contains no camera metadata")
    camera_path = str(pair.get("camera", ""))
    if camera_path not in cameras:
        if len(cameras) != 1:
            raise Group2ContractError("pair camera does not identify one Factory camera")
        camera_path = str(next(iter(cameras)))
    camera_record = cameras[camera_path]
    if not isinstance(camera_record, Mapping):
        raise Group2ContractError("camera metadata must be an object")
    target_path = str(camera_record.get("target_path", ""))
    if not target_path:
        raise Group2ContractError("camera target_path is missing")
    intrinsics = camera_record.get("intrinsics")
    if not isinstance(intrinsics, Mapping):
        raise Group2ContractError("camera intrinsics must be an object")
    return CameraMetadata(
        camera_path=camera_path, target_path=target_path,
        position_world_m=_read_finite_vector(camera_record, "position", 3),
        look_at_world_m=_read_finite_vector(camera_record, "look_at", 3),
        intrinsics=dict(intrinsics),
    )


def _read_experiment_identity(frame: Mapping[str, Any], run_manifest: Mapping[str, Any]) -> tuple[str, int]:
    """Read (run_id, seed), use existing manifest fallbacks and reject identity disagreements."""
    experiment = frame.get("experiment")
    if not isinstance(experiment, Mapping):
        raise Group2ContractError("Factory experiment metadata is missing")
    seed = int(experiment.get("seed", run_manifest.get("seed", -1)))
    run_id = str(experiment.get("run_id", run_manifest.get("run_id", "")))
    if not run_id:
        raise Group2ContractError("Factory run_id is missing")
    manifest_run_id = str(run_manifest.get("run_id", ""))
    if not manifest_run_id or run_id != manifest_run_id:
        raise Group2ContractError("frame run_id does not match run manifest")
    if seed != int(run_manifest.get("seed", seed)):
        raise Group2ContractError("frame seed does not match run manifest")
    return run_id, seed


# ========================================================================================================
# PRIVATE VALUE READERS: JSON OBJECTS, FINITE VECTORS AND RESOLUTION
# ========================================================================================================
def _read_json_object(path: Path) -> dict[str, Any]:
    """Require a file and decode a JSON object; wrap syntax errors while preserving filesystem errors."""
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise Group2ContractError(f"invalid JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise Group2ContractError(f"expected a JSON object: {path}")
    return value


def _read_finite_vector(record: Mapping[str, Any], key: str, size: int) -> tuple[float, ...]:
    """Read a required one-dimensional numeric vector of the specified size and return finite floats."""
    if key not in record:
        raise Group2ContractError(f"missing required metadata field: {key}")
    value = np.asarray(record[key], dtype=np.float64)
    if value.shape != (size,) or not np.all(np.isfinite(value)):
        raise Group2ContractError(f"{key} must contain {size} finite numbers, got {record[key]!r}")
    return tuple(float(item) for item in value)


def _parse_resolution(value: Any) -> tuple[int, int]:
    """Parse a two-item list as positive integer (width, height), preserving the existing int conversion."""
    if not isinstance(value, list) or len(value) != 2:
        raise Group2ContractError("invalid counterfactual resolution")
    try:
        resolution = (int(value[0]), int(value[1]))
    except (TypeError, ValueError) as exc:
        raise Group2ContractError("invalid counterfactual resolution") from exc
    if any(item <= 0 for item in resolution):
        raise Group2ContractError("invalid counterfactual resolution")
    return resolution

