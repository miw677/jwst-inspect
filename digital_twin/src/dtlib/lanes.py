"""Render lanes as declared specifications: backend, mode, every renderer setting the lane depends on, and what each frame must read back."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from dtlib import kitcontract

BACKENDS = ("rtx", "storm", "nvdiffrast")
MATERIAL_MODELS = ("mdl", "preview")
# the release's preview variant wires bump maps into UsdPreviewSurface normal inputs; a lane either drops those connections or keeps them
PREVIEW_NORMAL_INPUTS = ("drop", "keep", "detail")
# Reconstruction decides what a fast lane's pixels are made of, so every RTX frame reads it back whether or not a lane declares it.
RECONSTRUCTION_PATHS = (
    "/rtx/post/aa/op",
    "/rtx/post/dlss/execMode",
    "/rtx/post/scaling/mode",
    "/rtx/post/scaling/renderResolutionScale",
    "/rtx-transient/dlssg/enabled",
)
# The documented RTX Real-Time (Legacy) effect switches and sample counts, read back on every RTX frame.
LEGACY_EFFECT_PATHS = (
    "/rtx/directLighting/enabled",
    "/rtx/directLighting/sampledLighting/samplesPerPixel",
    "/rtx/shadows/enabled",
    "/rtx/indirectDiffuse/enabled",
    "/rtx/indirectDiffuse/fetchSampleCount",
    "/rtx/ambientOcclusion/enabled",
    "/rtx/reflections/enabled",
    "/rtx/reflections/sampledLighting/samplesPerPixel",
    "/rtx/translucency/enabled",
)
MINIMAL_PATHS = ("/rtx/minimal/mode", "/rtx/minimal/constantColor", "/rtx/sceneDb/ambientLightIntensity", "/rtx/sceneDb/ambientLightColor")
PATH_TRACING_PATHS = ("/rtx/pathtracing/spp", "/rtx/pathtracing/totalSpp", "/rtx/pathtracing/clampSpp", "/rtx/pathtracing/optixDenoiser/enabled")
OBSERVED_PATHS = (kitcontract.RT_MODE_ENABLED_PATH, "/rtx/rendermode", *RECONSTRUCTION_PATHS, *LEGACY_EFFECT_PATHS, *MINIMAL_PATHS, *PATH_TRACING_PATHS)


class LaneError(ValueError):
    """Raised when a lane specification is incomplete or contradicts itself."""


@dataclass(frozen=True)
class Lane:
    """One render lane: what draws the pixels and every setting the lane's frames depend on."""

    id: str
    backend: str
    description: str
    mode: str | None = None
    material_model: str = "mdl"
    launch_settings: dict[str, Any] = field(default_factory=dict)
    launch_config: dict[str, Any] = field(default_factory=dict)
    runtime_settings: dict[str, Any] = field(default_factory=dict)
    settle_frames: int = 0
    role: str = "candidate"
    preview_normal_inputs: str = "drop"

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise LaneError(f"lane {self.id!r}: backend {self.backend!r} is not one of {BACKENDS}")
        if self.material_model not in MATERIAL_MODELS:
            raise LaneError(f"lane {self.id!r}: material_model {self.material_model!r} is not one of {MATERIAL_MODELS}")
        if self.backend == "rtx" and not self.mode:
            raise LaneError(f"lane {self.id!r}: an RTX lane names its render mode")
        if self.backend != "rtx" and (self.mode or self.launch_settings or self.launch_config or self.runtime_settings):
            raise LaneError(f"lane {self.id!r}: only RTX lanes carry Kit render modes and settings")
        if self.backend != "rtx" and self.material_model != "preview":
            raise LaneError(f"lane {self.id!r}: {self.backend} shades UsdPreviewSurface only, so its material model is preview")
        if self.preview_normal_inputs not in PREVIEW_NORMAL_INPUTS:
            raise LaneError(f"lane {self.id!r}: preview_normal_inputs {self.preview_normal_inputs!r} is not one of {PREVIEW_NORMAL_INPUTS}")
        if self.settle_frames < 0:
            raise LaneError(f"lane {self.id!r}: settle_frames must be zero or positive")

    def contract_kwargs(self) -> dict[str, Any]:
        """The kitcontract.build arguments this lane launches under."""
        if self.backend != "rtx":
            raise LaneError(f"lane {self.id!r} is not an RTX lane and has no Kit contract")
        return {
            "renderer": self.mode,
            "launch_settings": dict(self.launch_settings),
            "launch_config": dict(self.launch_config),
            "readback_paths": OBSERVED_PATHS,
            "lane": self.identity(),
        }

    def identity(self) -> dict[str, Any]:
        """Everything that distinguishes this lane, as recorded in every sidecar it writes."""
        return {
            "id": self.id,
            "backend": self.backend,
            "mode": self.mode,
            "material_model": self.material_model,
            "launch_settings": dict(self.launch_settings),
            "launch_config": dict(self.launch_config),
            "runtime_settings": dict(self.runtime_settings),
            "settle_frames": self.settle_frames,
            "role": self.role,
            "preview_normal_inputs": self.preview_normal_inputs if self.material_model == "preview" else None,
        }


def load_catalogue(path: Path) -> dict[str, Lane]:
    """Read the lane catalogue, refusing duplicate ids and specifications that contradict their backend."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("lanes") if isinstance(payload, dict) else None
    if not rows:
        raise LaneError(f"lane catalogue {path} declares no lanes")
    lanes: dict[str, Lane] = {}
    for row in rows:
        lane = Lane(
            id=str(row["id"]),
            backend=str(row["backend"]),
            description=str(row.get("description", "")),
            mode=row.get("mode"),
            material_model=str(row.get("material_model", "mdl" if row["backend"] == "rtx" else "preview")),
            launch_settings=dict(row.get("launch_settings") or {}),
            launch_config=dict(row.get("launch_config") or {}),
            runtime_settings=dict(row.get("runtime_settings") or {}),
            settle_frames=int(row.get("settle_frames", 0)),
            role=str(row.get("role", "candidate")),
            preview_normal_inputs=str(row.get("preview_normal_inputs", "drop")),
        )
        if lane.id in lanes:
            raise LaneError(f"lane catalogue {path} declares {lane.id!r} twice")
        lanes[lane.id] = lane
    references = [lane.id for lane in lanes.values() if lane.role == "reference"]
    if len(references) != 1:
        raise LaneError(f"lane catalogue {path} must declare exactly one reference lane, found {references}")
    return lanes


def select(catalogue: dict[str, Lane], ids: list[str]) -> list[Lane]:
    """Return the named lanes in the order given, refusing an unknown id rather than skipping it."""
    missing = [lane_id for lane_id in ids if lane_id not in catalogue]
    if missing:
        raise LaneError(f"lanes {missing} are not in the catalogue; available {sorted(catalogue)}")
    return [catalogue[lane_id] for lane_id in ids]
