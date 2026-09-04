"""Read and validate Group 2 Synthetic Data Factory output.

This module understands the published flat file layout only. It does not run a
perception model, build policy observations, choose actions, or advance PhysX.
Camera world position remains viewpoint metadata rather than inspector state.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


SUPPORTED_RENDERERS = frozenset({"realtime", "pathtraced"})
PAIR_CONTROL_FIELDS = (
    "same_randomized_state",
    "same_camera",
    "same_render_product",
    "same_resolution",
    "renderer_only_difference",
)


class Group2ContractError(ValueError):
    """Raised when Group 2 data cannot safely satisfy the local contract."""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise Group2ContractError(f"invalid JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise Group2ContractError(f"expected a JSON object: {path}")
    return value


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _vector(
    record: Mapping[str, Any], key: str, size: int
) -> tuple[float, ...]:
    if key not in record:
        raise Group2ContractError(f"missing required metadata field: {key}")
    value = np.asarray(record[key], dtype=np.float64)
    if value.shape != (size,) or not np.all(np.isfinite(value)):
        raise Group2ContractError(
            f"{key} must contain {size} finite numbers, got {record[key]!r}"
        )
    return tuple(float(item) for item in value)


def _positive_resolution(value: Any) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2:
        raise Group2ContractError("invalid counterfactual resolution")
    try:
        resolution = (int(value[0]), int(value[1]))
    except (TypeError, ValueError) as exc:
        raise Group2ContractError("invalid counterfactual resolution") from exc
    if any(item <= 0 for item in resolution):
        raise Group2ContractError("invalid counterfactual resolution")
    return resolution


@dataclass(frozen=True, slots=True)
class CameraMetadata:
    """Camera values exactly as reported by one Group 2 Factory frame."""

    camera_path: str
    target_path: str
    position_world_m: tuple[float, float, float]
    look_at_world_m: tuple[float, float, float]
    intrinsics: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Group2ModelInput:
    """One real Group 2 image bundle ready for a perception model."""

    frame_id: int
    renderer: str
    rgb_path: Path
    depth_path: Path
    camera: CameraMetadata
    frame_metadata: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Group2FrameBundle:
    """Paths and metadata for one paired Factory frame."""

    frame_id: int
    run_id: str
    seed: int
    resolution: tuple[int, int]
    camera: CameraMetadata
    realtime_rgb_path: Path
    pathtraced_rgb_path: Path
    depth_path: Path
    semantic_segmentation_path: Path
    bbox_path: Path
    refined_bbox_path: Path
    frame_metadata: Mapping[str, Any]
    pair_metadata: Mapping[str, Any]
    depth_statistics: Mapping[str, Any]
    segmentation_classes: Mapping[str, Any]

    def rgb_path(self, renderer: str) -> Path:
        """Return the paired RGB path without loading an image dependency."""

        if renderer == "realtime":
            return self.realtime_rgb_path
        if renderer == "pathtraced":
            return self.pathtraced_rgb_path
        raise Group2ContractError(
            f"renderer must be one of {sorted(SUPPORTED_RENDERERS)}"
        )

    def require_readable_model_inputs(
        self, renderer: str, *, include_depth: bool = False
    ) -> None:
        """Fail clearly when cross-group permissions block model input."""

        paths = [self.rgb_path(renderer)]
        if include_depth:
            paths.append(self.depth_path)
        for path in paths:
            if not os.access(path, os.R_OK):
                raise PermissionError(f"Group 2 artifact is not readable: {path}")

    def model_input(self, renderer: str) -> Group2ModelInput:
        """Build a model input from the actual paired Factory artifacts."""

        self.require_readable_model_inputs(renderer)
        return Group2ModelInput(
            frame_id=self.frame_id,
            renderer=renderer,
            rgb_path=self.rgb_path(renderer),
            depth_path=self.depth_path,
            camera=self.camera,
            frame_metadata=self.frame_metadata,
        )

    def load_depth(self) -> np.ndarray:
        """Load the current float32 depth channel without allowing pickle."""

        depth = np.load(self.depth_path, allow_pickle=False)
        expected = (self.resolution[1], self.resolution[0])
        if depth.shape != expected:
            raise Group2ContractError(
                f"depth shape {depth.shape} does not match {expected}"
            )
        return depth


class Group2Dataset:
    """Reader for the current flat ``jwst_synth_v0.1`` Factory release."""

    def __init__(self, release_root: str | Path) -> None:
        self.release_root = Path(release_root).expanduser().resolve()
        self.dataset_root = self.release_root / "dataset"
        if not self.dataset_root.is_dir():
            raise FileNotFoundError(self.dataset_root)
        self.run_manifest = _read_json(self.release_root / "run_manifest.json")

    def frame_ids(self) -> tuple[int, ...]:
        """Return frame IDs discovered from the Factory's frame sidecars."""

        ids: list[int] = []
        for path in self.dataset_root.glob("frame_*.json"):
            try:
                ids.append(int(path.stem.removeprefix("frame_")))
            except ValueError as exc:
                raise Group2ContractError(
                    f"invalid Factory frame filename: {path.name}"
                ) from exc
        return tuple(sorted(ids))

    def __len__(self) -> int:
        return len(self.frame_ids())

    def __iter__(self) -> Iterator[Group2FrameBundle]:
        for frame_id in self.frame_ids():
            yield self.load_frame(frame_id)

    def _file(self, name: str) -> Path:
        return _require_file(self.dataset_root / name)

    def _paired_rgb(self, pair: Mapping[str, Any], renderer: str) -> Path:
        entry = pair.get(renderer)
        if not isinstance(entry, Mapping) or "rgb" not in entry:
            raise Group2ContractError(f"pair is missing {renderer}.rgb")
        # Current JSON stores absolute workstation paths. Resolve by basename so
        # a copied release remains portable without trusting an external path.
        return self._file(Path(str(entry["rgb"])).name)

    def load_frame(self, frame_id: int) -> Group2FrameBundle:
        """Load and cross-check one frame's current Group 2 sidecars."""

        if frame_id < 0:
            raise Group2ContractError("frame_id cannot be negative")
        stem = f"{frame_id:04d}"
        frame = _read_json(self._file(f"frame_{stem}.json"))
        pair = _read_json(self._file(f"counterfactual_pair_{stem}.json"))
        depth_statistics = _read_json(
            self._file(f"depth_statistics_{stem}.json")
        )
        segmentation_classes = _read_json(
            self._file(f"segmentation_classes_{stem}.json")
        )

        if int(pair.get("frame_id", -1)) != frame_id:
            raise Group2ContractError("counterfactual pair frame_id mismatch")
        controls = pair.get("controls")
        if not isinstance(controls, Mapping):
            raise Group2ContractError("counterfactual pair controls are missing")
        failed = [
            name for name in PAIR_CONTROL_FIELDS if controls.get(name) is not True
        ]
        if failed:
            raise Group2ContractError(
                "counterfactual controls are not proven: " + ", ".join(failed)
            )

        resolution = _positive_resolution(pair.get("resolution"))
        cameras = frame.get("cameras")
        if not isinstance(cameras, Mapping) or not cameras:
            raise Group2ContractError("Factory frame contains no camera metadata")
        camera_path = str(pair.get("camera", ""))
        if camera_path not in cameras:
            if len(cameras) != 1:
                raise Group2ContractError(
                    "pair camera does not identify one Factory camera"
                )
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
        camera = CameraMetadata(
            camera_path=camera_path,
            target_path=target_path,
            position_world_m=_vector(camera_record, "position", 3),
            look_at_world_m=_vector(camera_record, "look_at", 3),
            intrinsics=dict(intrinsics),
        )

        experiment = frame.get("experiment")
        if not isinstance(experiment, Mapping):
            raise Group2ContractError("Factory experiment metadata is missing")
        seed = int(experiment.get("seed", self.run_manifest.get("seed", -1)))
        run_id = str(experiment.get("run_id", self.run_manifest.get("run_id", "")))
        if not run_id:
            raise Group2ContractError("Factory run_id is missing")
        manifest_run_id = str(self.run_manifest.get("run_id", ""))
        if not manifest_run_id or run_id != manifest_run_id:
            raise Group2ContractError("frame run_id does not match run manifest")
        if seed != int(self.run_manifest.get("seed", seed)):
            raise Group2ContractError("frame seed does not match run manifest")

        return Group2FrameBundle(
            frame_id=frame_id,
            run_id=run_id,
            seed=seed,
            resolution=resolution,
            camera=camera,
            realtime_rgb_path=self._paired_rgb(pair, "realtime"),
            pathtraced_rgb_path=self._paired_rgb(pair, "pathtraced"),
            depth_path=self._file(f"depth_{stem}.npy"),
            semantic_segmentation_path=self._file(
                f"semantic_segmentation_{stem}.png"
            ),
            bbox_path=self._file(f"bbox_{stem}.json"),
            refined_bbox_path=self._file(f"refined_bbox_{stem}.json"),
            frame_metadata=frame,
            pair_metadata=pair,
            depth_statistics=depth_statistics,
            segmentation_classes=segmentation_classes,
        )
