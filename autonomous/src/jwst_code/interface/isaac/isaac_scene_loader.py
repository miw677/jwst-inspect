"""Load Simple or Group 1 into Isaac Lab and return the shared scene information.

Isaac Lab creates ``/World/envs/env_0`` before ``_setup_scene`` runs. Attach references to that existing prim.
This module assembles scene assets and returns configuration; task rules and flight control stay in autonomous.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from autonomous.environment.definitions import FreeFlyerConfig
from interface.group1.group1_inspector import configure_inspector, inspector_metadata
from interface.runtime_assets import published_assets_metadata, runtime_assets_metadata
from interface.group1.asset_baseline import published_scene_assets
from interface.group1.group1_adapter import (
    DEFAULT_GROUP1_SCENE_MODE, mission_config_from_group1, mount_group1_scene,
)


# =============================================================================
# SCENE PATHS AND PRIM CONTRACT
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIMPLE_SCENE_USD = (PROJECT_ROOT / "autonomous" / "scenes" / "simple_scene.usd").resolve()
SCENE_SOURCES = ("simple", "group1")

MOUNT_PRIM = "/World/envs/env_0"
INSPECTOR_PRIM = f"{MOUNT_PRIM}/Inspector"
INSPECTOR_PRIM_PATTERN = "/World/envs/env_.*/Inspector"
INSPECTION_CAMERA_PRIM = f"{INSPECTOR_PRIM}/InspectionCamera"
OVERVIEW_CAMERA_PRIM = f"{MOUNT_PRIM}/OverviewCamera"
SIMPLE_TARGET_PRIM = f"{MOUNT_PRIM}/Target"


# =============================================================================
# SHARED LOAD RESULT AND RECORDED METADATA
# =============================================================================
@dataclass(frozen=True, slots=True)
class LoadedScene:
    """Return the same scene information to the PhysX bridge for either scene source."""

    # Asset provenance.
    scene_source: str
    source_usd: str

    # Mission origin sets task distances; visual target center sets camera aiming. They need not coincide.
    mission: FreeFlyerConfig
    mission_origin_m: tuple[float, float, float]
    visual_target_center_m: tuple[float, float, float]

    # Composed USD paths used to bind the Inspector and cameras.
    inspector_prim: str = INSPECTOR_PRIM
    inspection_camera_prim: str = INSPECTION_CAMERA_PRIM
    overview_camera_prim: str = OVERVIEW_CAMERA_PRIM

    # Optional Simple target replacement and original Group 1 scene measurements.
    target_override_usd: str | None = None
    source_metadata: Mapping[str, Any] | None = None
    group1_scene_mode: str = DEFAULT_GROUP1_SCENE_MODE
    survey_geometry: Any = None
    regional_geometry_factory: Any = None

    def as_metadata(self) -> dict[str, Any]:
        """Expose source paths, reference points and scene distances for logs and recorded artifacts."""

        metadata = {
            "scene_source": self.scene_source,
            "source_usd": self.source_usd,
            "target_override_usd": self.target_override_usd,
            "mission_origin_m": list(self.mission_origin_m),
            "visual_target_center_m": list(self.visual_target_center_m),
            "inspector_prim": self.inspector_prim,
            "inspection_camera_prim": self.inspection_camera_prim,
            "overview_camera_prim": self.overview_camera_prim,
            "keepout_m": self.mission.keepout_m,
            "standoff_m": self.mission.standoff_m,
            "outer_range_m": self.mission.max_range_m,
        }
        if self.source_metadata:
            metadata["source_contract"] = dict(self.source_metadata)
        if self.scene_source == "group1":
            metadata["group1_scene_mode"] = self.group1_scene_mode
        return metadata


# =============================================================================
# MAIN SCENE LOADING FLOW
# =============================================================================
def load_scene(
    stage: Any,
    *,
    scene_source: str,
    simple_scene_usd_path: str | Path,
    group1_scene_usd_path: str | Path,
    target_usd_path: str | Path | None,
    mission: FreeFlyerConfig,
    group1_scene_mode: str = DEFAULT_GROUP1_SCENE_MODE,
    enable_region_inspection: bool = False,
) -> LoadedScene:
    """Validate the selection, mount its assets and return the common load result."""

    # Validate the selected scene only; Simple and Group 1 have independent asset compositions.
    selected = str(scene_source).strip().lower()
    if selected not in SCENE_SOURCES:
        raise ValueError(f"scene_source must be one of: {', '.join(SCENE_SOURCES)}")

    target_override = str(target_usd_path or "").strip()

    # The Group 1 adapter mounts its complete scene and maps its measured zones to the core configuration.
    if selected == "group1":
        if target_override:
            raise ValueError("target_usd_path cannot be combined with the complete Group 1 scene")
        group1 = mount_group1_scene(
            stage,
            source_usd_path=group1_scene_usd_path,
            scene_mode=group1_scene_mode,
        )
        configured_mission = mission_config_from_group1(mission, group1)
        configure_inspector(stage, MOUNT_PRIM, configured_mission)
        from interface.group1.group1_survey import read_surface_survey

        survey_geometry = read_surface_survey(stage, MOUNT_PRIM, group1.mission_origin_m,
                                              scene_mode=group1_scene_mode, inspection_mode="total_nbv")
        regional_geometry_factory = None
        if enable_region_inspection and group1_scene_mode in {"jwst", "jwst_eval", "solar"}:
            def regional_geometry_factory():
                """Read optional labelled samples in this stage only when the core explicitly requests them."""
                return read_surface_survey(stage, MOUNT_PRIM, group1.mission_origin_m,
                                           scene_mode=group1_scene_mode, enable_region_inspection=True,
                                           standoff_m=configured_mission.standoff_m)
        source_metadata = {**group1.as_metadata(), "inspector": inspector_metadata(configured_mission),
                           "surface_survey": survey_geometry.provenance,
                           "runtime_assets": runtime_assets_metadata()}
        published = published_scene_assets(group1.source_usd)
        if published:
            # Only a composition that reads a published version in place records its pin; snapshot modes keep their metadata.
            source_metadata["published_assets"] = published_assets_metadata(published)
        return LoadedScene(
            scene_source="group1",
            source_usd=group1.source_usd,
            mission=configured_mission,
            mission_origin_m=group1.mission_origin_m,
            visual_target_center_m=group1.visual_target_center_m,
            source_metadata=source_metadata,
            group1_scene_mode=group1_scene_mode,
            survey_geometry=survey_geometry,
            regional_geometry_factory=regional_geometry_factory,
        )

    from pxr import Sdf, UsdGeom

    # Simple attaches /Scene to Isaac Lab's existing env_0; a second spawn would skip this reference.
    simple_scene = _resolve_usd_file(simple_scene_usd_path, label="simple scene")
    mount = UsdGeom.Xform.Define(stage, MOUNT_PRIM).GetPrim()
    mount.GetReferences().AddReference(Sdf.Reference(simple_scene, Sdf.Path("/Scene")))
    mount.SetCustomDataByKey("group3_source_usd", simple_scene)
    resolved_target = _replace_simple_target(stage, target_usd_path=target_override) if target_override else None
    return LoadedScene(
        scene_source="simple",
        source_usd=simple_scene,
        mission=mission,
        mission_origin_m=(0.0, 0.0, 0.0),
        visual_target_center_m=(0.0, 0.0, 0.0),
        target_override_usd=resolved_target,
    )


# =============================================================================
# USD PATH VALIDATION AND OPTIONAL SIMPLE TARGET REPLACEMENT
# =============================================================================
def _resolve_usd_file(path: str | Path, *, label: str) -> str:
    """Expand and resolve a local USD path, then require an existing file; USD content is loaded separately."""

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} USD not found: {resolved}")
    return str(resolved)


def _replace_simple_target(stage: Any, *, target_usd_path: str | Path) -> str:
    """Replace only Simple's target reference, preserving the Inspector and camera prims."""

    from pxr import Sdf

    source = _resolve_usd_file(target_usd_path, label="target")
    target_path = Sdf.Path(SIMPLE_TARGET_PRIM)
    if stage.GetPrimAtPath(target_path).IsValid():
        stage.RemovePrim(target_path)
    target = stage.DefinePrim(target_path, "Xform")
    target.GetReferences().AddReference(source)
    target.SetCustomDataByKey("group3_source_usd", source)
    return source


__all__ = [
    "DEFAULT_SIMPLE_SCENE_USD",
    "INSPECTOR_PRIM_PATTERN",
    "LoadedScene",
    "OVERVIEW_CAMERA_PRIM",
    "SCENE_SOURCES",
    "load_scene",
]
