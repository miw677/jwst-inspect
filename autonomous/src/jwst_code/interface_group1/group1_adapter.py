"""Adapt the published Group 1 scene to the Group 3 runtime.

Group 1 owns the target geometry, materials, semantic labels, collision
meshes, lighting variants, and authored safety-zone radii. Group 3 continues
to own the dynamic inspector, mission state, controller, reward, and gate.

The USD imports are deliberately local to the scene functions so this module's
mission-configuration helpers remain testable without Isaac Sim installed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
from typing import Any

from autonomous.mission.definitions import FreeFlyerConfig


DEFAULT_GROUP1_SCENE_USD = Path(
    "/data/shared/assets/jwst_inspect_scene_v1.usd"
)
# Current v1.1 value documented by Group 1. It is deliberately separate from
# the safety-zone origin and must be refreshed if the stable release changes.
GROUP1_VISUAL_TARGET_CENTER_M = (-4.460, 0.000, 5.229)
GROUP1_MOUNT_PRIM = "/World/envs/env_0"
GROUP1_ZONES_SCOPE = "Zones"


@dataclass(frozen=True, slots=True)
class Group1SceneSpec:
    """Values read from one mounted Group 1 scene."""

    source_usd: str
    mounted_world_prim: str
    mission_origin_m: tuple[float, float, float]
    keepout_m: float
    standoff_m: float
    outer_range_m: float
    mirror_survey_m: float
    sunshield_survey_m: float
    visual_target_center_m: tuple[float, float, float] = (
        GROUP1_VISUAL_TARGET_CENTER_M
    )

    def __post_init__(self) -> None:
        if not 0.0 < self.keepout_m < self.standoff_m < self.outer_range_m:
            raise ValueError(
                "Group 1 zones must satisfy keepout < standoff < outer range"
            )
        if self.mirror_survey_m <= self.keepout_m:
            raise ValueError("mirror survey radius must be outside keep-out")
        if self.sunshield_survey_m <= self.keepout_m:
            raise ValueError("sunshield survey radius must be outside keep-out")

    def as_metadata(self) -> dict[str, Any]:
        """Return JSON-safe scene provenance for logs and artifacts."""

        return asdict(self)


def mission_config_from_group1(
    base: FreeFlyerConfig,
    scene: Group1SceneSpec,
) -> FreeFlyerConfig:
    """Apply Group 1 geometry distances without taking over Group 3 policy.

    Group 1's ``ApproachCorridor`` is an outer spherical transit volume, not
    Group 3's angular approach corridor. It therefore supplies
    ``max_range_m`` while the policy keeps its own corridor angle, velocity
    limit, controller gains, and abort semantics.
    """

    span = scene.outer_range_m - scene.standoff_m
    abort_clearance = base.abort_clearance_m
    if not scene.standoff_m < abort_clearance < scene.outer_range_m:
        abort_clearance = scene.standoff_m + 0.35 * span

    approach_min = base.approach_start_min_m
    approach_max = base.approach_start_max_m
    if not (
        scene.standoff_m < approach_min <= approach_max < scene.outer_range_m
    ):
        approach_min = scene.standoff_m + 0.55 * span
        approach_max = scene.standoff_m + 0.90 * span

    return replace(
        base,
        keepout_m=scene.keepout_m,
        standoff_m=scene.standoff_m,
        abort_clearance_m=abort_clearance,
        max_range_m=scene.outer_range_m,
        approach_start_min_m=approach_min,
        approach_start_max_m=approach_max,
    )


def _existing_file(path: str | Path, *, label: str) -> str:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return str(resolved)


def _zone_measurement(
    stage: Any,
    *,
    mount_prim: str,
    zone_name: str,
) -> tuple[float, tuple[float, float, float]]:
    from pxr import Usd, UsdGeom

    path = f"{mount_prim}/{GROUP1_ZONES_SCOPE}/{zone_name}"
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsA(UsdGeom.Sphere):
        found = "nothing" if not prim else prim.GetTypeName()
        raise ValueError(f"expected Group 1 Sphere at {path}; found {found}")

    sphere = UsdGeom.Sphere(prim)
    radius = float(sphere.GetRadiusAttr().Get())
    derived = prim.GetAttribute("zone:derivedRadiusMeters").Get()
    if derived is None:
        raise ValueError(f"Group 1 zone {path} lacks derived radius provenance")
    if not math.isclose(radius, float(derived), rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError(
            f"Group 1 zone {path} radius {radius} disagrees with "
            f"zone:derivedRadiusMeters {float(derived)}"
        )

    time = Usd.TimeCode.Default()
    mount = stage.GetPrimAtPath(mount_prim)
    mount_world = UsdGeom.Xformable(mount).ComputeLocalToWorldTransform(time)
    zone_world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time)
    centre_world = zone_world.ExtractTranslation()
    centre_local = mount_world.GetInverse().Transform(centre_world)
    return radius, tuple(float(centre_local[index]) for index in range(3))


def inspect_group1_scene(
    stage: Any,
    *,
    source_usd: str,
    mount_prim: str = GROUP1_MOUNT_PRIM,
) -> Group1SceneSpec:
    """Read the authored Group 1 zone contract from a composed USD stage."""

    measurements = {
        name: _zone_measurement(
            stage,
            mount_prim=mount_prim,
            zone_name=zone_name,
        )
        for name, zone_name in {
            "outer": "ApproachCorridor",
            "keepout": "KeepOutShell",
            "standoff": "StandoffShell",
            "mirror": "MirrorSurvey",
            "sunshield": "SunshieldSurvey",
        }.items()
    }
    centres = [measurement[1] for measurement in measurements.values()]
    origin = centres[0]
    if any(
        math.dist(origin, centre) > 1e-5
        for centre in centres[1:]
    ):
        raise ValueError("Group 1 safety zones do not share one mission origin")

    return Group1SceneSpec(
        source_usd=source_usd,
        mounted_world_prim=mount_prim,
        mission_origin_m=origin,
        keepout_m=measurements["keepout"][0],
        standoff_m=measurements["standoff"][0],
        outer_range_m=measurements["outer"][0],
        mirror_survey_m=measurements["mirror"][0],
        sunshield_survey_m=measurements["sunshield"][0],
        visual_target_center_m=GROUP1_VISUAL_TARGET_CENTER_M,
    )


def _reference_template_prim(
    stage: Any,
    *,
    destination: str,
    template_usd: str,
    template_prim: str,
    type_name: str,
) -> None:
    from pxr import Sdf

    prim = stage.DefinePrim(destination, type_name)
    prim.GetReferences().AddReference(
        Sdf.Reference(template_usd, Sdf.Path(template_prim))
    )


def mount_group1_scene(
    stage: Any,
    *,
    source_usd_path: str | Path,
    inspector_template_usd: str | Path,
    mount_prim: str = GROUP1_MOUNT_PRIM,
) -> Group1SceneSpec:
    """Mount Group 1's complete world and add Group 3's controlled inspector."""

    source = _existing_file(source_usd_path, label="Group 1 scene USD")
    template = _existing_file(
        inspector_template_usd,
        label="Group 3 inspector template USD",
    )

    mounted_world = stage.DefinePrim(mount_prim, "Xform")
    mounted_world.GetReferences().AddReference(source)
    mounted_world.SetCustomDataByKey("group1_source_usd", source)

    # The Group 1 release is a complete /World scene. Group 3 supplies only
    # the controllable inspector and overview camera from its simple template.
    _reference_template_prim(
        stage,
        destination=f"{mount_prim}/Inspector",
        template_usd=template,
        template_prim="/Scene/Inspector",
        type_name="Xform",
    )
    _reference_template_prim(
        stage,
        destination=f"{mount_prim}/OverviewCamera",
        template_usd=template,
        template_prim="/Scene/OverviewCamera",
        type_name="Camera",
    )

    # Isaac Lab owns the active SimulationContext. Keep Group 1's collision
    # meshes, but deactivate its nested PhysicsScene to avoid two solvers.
    group1_physics_scene = stage.GetPrimAtPath(f"{mount_prim}/PhysicsScene")
    if group1_physics_scene and group1_physics_scene.IsValid():
        group1_physics_scene.SetActive(False)

    scene = inspect_group1_scene(
        stage,
        source_usd=source,
        mount_prim=mount_prim,
    )
    return scene
