"""Compose one supported USD source into Isaac Lab's existing environment.

The simple scene is Group 3's native USD. Group 1's complete published scene
is adapted by ``interface_group1``. Both paths return the same ``LoadedScene``
contract to the Isaac environment.

Isaac Lab creates ``/World/envs/env_0`` before ``_setup_scene`` runs.  This
module therefore adds a USD reference to that existing prim instead of trying
to spawn or replace the environment root.  The rule is shared by both launch
paths and prevents the earlier duplicate-``env_0`` mount failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from autonomous.mission.definitions import FreeFlyerConfig
from interface_group1.group1_adapter import (
    DEFAULT_GROUP1_SCENE_USD,
    mission_config_from_group1,
    mount_group1_scene,
)


# =============================================================================
# SCENE PATHS AND PRIM CONTRACT
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIMPLE_SCENE_USD = (
    PROJECT_ROOT / "scenes" / "simple_scene.usd"
).resolve()
SCENE_SOURCES = ("simple", "group1")

MOUNT_PRIM = "/World/envs/env_0"
INSPECTOR_PRIM = f"{MOUNT_PRIM}/Inspector"
INSPECTOR_PRIM_PATTERN = "/World/envs/env_.*/Inspector"
INSPECTION_CAMERA_PRIM = f"{INSPECTOR_PRIM}/InspectionCamera"
OVERVIEW_CAMERA_PRIM = f"{MOUNT_PRIM}/OverviewCamera"
SIMPLE_TARGET_PRIM = f"{MOUNT_PRIM}/Target"


# =============================================================================
# NORMALIZED SCENE METADATA
# =============================================================================
@dataclass(frozen=True, slots=True)
class LoadedScene:
    """Common result returned for both native and cross-group scenes."""

    scene_source: str
    source_usd: str
    mission: FreeFlyerConfig
    mission_origin_m: tuple[float, float, float]
    visual_target_center_m: tuple[float, float, float]
    inspector_prim: str = INSPECTOR_PRIM
    inspection_camera_prim: str = INSPECTION_CAMERA_PRIM
    overview_camera_prim: str = OVERVIEW_CAMERA_PRIM
    target_override_usd: str | None = None
    source_metadata: Mapping[str, Any] | None = None

    def as_metadata(self) -> dict[str, Any]:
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
        return metadata


# =============================================================================
# LOCAL SCENE VALIDATION AND TARGET REPLACEMENT
# =============================================================================
def _existing_file(path: str | Path, *, label: str) -> str:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} USD not found: {resolved}")
    return str(resolved)


def _replace_simple_target(
    stage: Any,
    *,
    target_usd_path: str | Path,
) -> str:
    """Replace only the target prim in Group 3's simple scene."""

    from pxr import Sdf

    source = _existing_file(target_usd_path, label="target")
    target_path = Sdf.Path(SIMPLE_TARGET_PRIM)
    if stage.GetPrimAtPath(target_path).IsValid():
        stage.RemovePrim(target_path)
    target = stage.DefinePrim(target_path, "Xform")
    target.GetReferences().AddReference(source)
    target.SetCustomDataByKey("group3_source_usd", source)
    return source


# =============================================================================
# COMMON SIMPLE AND GROUP 1 SCENE LOADER
# =============================================================================
def load_scene(
    stage: Any,
    *,
    scene_source: str,
    simple_scene_usd_path: str | Path,
    group1_scene_usd_path: str | Path,
    target_usd_path: str | Path | None,
    mission: FreeFlyerConfig,
) -> LoadedScene:
    """Load one selected scene and normalize it to the shared scene contract."""

    selected = str(scene_source).strip().lower()
    if selected not in SCENE_SOURCES:
        raise ValueError(f"scene_source must be one of: {', '.join(SCENE_SOURCES)}")

    simple_scene = _existing_file(simple_scene_usd_path, label="simple scene")
    target_override = str(target_usd_path or "").strip()
    if selected == "group1":
        if target_override:
            raise ValueError(
                "target_usd_path cannot be combined with the complete Group 1 scene"
            )
        group1 = mount_group1_scene(
            stage,
            source_usd_path=group1_scene_usd_path,
            inspector_template_usd=simple_scene,
        )
        configured_mission = mission_config_from_group1(mission, group1)
        return LoadedScene(
            scene_source="group1",
            source_usd=group1.source_usd,
            mission=configured_mission,
            mission_origin_m=group1.mission_origin_m,
            visual_target_center_m=group1.visual_target_center_m,
            source_metadata=group1.as_metadata(),
        )

    from pxr import Sdf, UsdGeom

    # InteractiveScene creates env_0 before this hook.  Add the scene reference
    # to that existing prim; UsdFileCfg would only warn and skip the reference.
    mount = UsdGeom.Xform.Define(stage, MOUNT_PRIM).GetPrim()
    mount.GetReferences().AddReference(
        Sdf.Reference(simple_scene, Sdf.Path("/Scene"))
    )
    mount.SetCustomDataByKey("group3_source_usd", simple_scene)
    resolved_target = (
        _replace_simple_target(stage, target_usd_path=target_override)
        if target_override
        else None
    )
    return LoadedScene(
        scene_source="simple",
        source_usd=simple_scene,
        mission=mission,
        mission_origin_m=(0.0, 0.0, 0.0),
        visual_target_center_m=(0.0, 0.0, 0.0),
        target_override_usd=resolved_target,
    )


__all__ = [
    "DEFAULT_GROUP1_SCENE_USD",
    "DEFAULT_SIMPLE_SCENE_USD",
    "INSPECTOR_PRIM_PATTERN",
    "LoadedScene",
    "OVERVIEW_CAMERA_PRIM",
    "SCENE_SOURCES",
    "load_scene",
]
