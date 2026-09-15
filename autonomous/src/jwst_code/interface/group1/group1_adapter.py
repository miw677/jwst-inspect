"""Mount the published Group 1 world and read its scene contract for Group 3.

Group 1 owns the target geometry, materials, labels, collision meshes, lights and authored zone radii.
Group 3 supplies its Inspector and overview camera, then applies its own task rules and policy.
Zone radii come from the composed USD; the visual target center remains the documented v1.1 constant.
USD imports stay inside scene functions so configuration conversion works without Isaac installed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

from autonomous.environment.definitions import FreeFlyerConfig


# ========================================================================================================
# PUBLISHED ASSET, MOUNT LOCATION AND ZONE NAMES
# ========================================================================================================
DEFAULT_GROUP1_SCENE_USD = Path("/data/shared/assets/jwst_inspect_scene_v1.usd")
GROUP1_MOUNT_PRIM = "/World/envs/env_0"
GROUP1_ZONES_SCOPE = "Zones"
GROUP1_ZONE_NAMES = (
    ("outer", "ApproachCorridor"), ("keepout", "KeepOutShell"), ("standoff", "StandoffShell"),
    ("mirror", "MirrorSurvey"), ("sunshield", "SunshieldSurvey"),
)
# Documented v1.1 center in the mounted world's local axes, in metres; it is not measured at load time.
# Keep it separate from the authored safety-zone origin and review it when the published asset changes.
GROUP1_VISUAL_TARGET_CENTER_M = (-4.460, 0.000, 5.229)


# ========================================================================================================
# SCENE CONTRACT: PROVENANCE, DISTANCES AND VALIDATION
# ========================================================================================================
@dataclass(frozen=True, slots=True)
class Group1SceneSpec:
    """Authored zone measurements plus the version-specific visual center, in metres and mount-local axes."""

    # Source identity and the shared safety-zone center.
    source_usd: str
    mounted_world_prim: str
    mission_origin_m: tuple[float, float, float]

    # Authored safety and component-survey radii; task rules interpret these values.
    keepout_m: float
    standoff_m: float
    outer_range_m: float
    mirror_survey_m: float
    sunshield_survey_m: float

    # Visual pointing uses the documented target center, independently of the safety origin.
    visual_target_center_m: tuple[float, float, float] = GROUP1_VISUAL_TARGET_CENTER_M

    def __post_init__(self) -> None:
        """Require ordered safety radii and component-survey spheres outside keep-out."""
        if not 0.0 < self.keepout_m < self.standoff_m < self.outer_range_m:
            raise ValueError("Group 1 zones must satisfy keepout < standoff < outer range")
        if self.mirror_survey_m <= self.keepout_m:
            raise ValueError("mirror survey radius must be outside keep-out")
        if self.sunshield_survey_m <= self.keepout_m:
            raise ValueError("sunshield survey radius must be outside keep-out")

    def as_metadata(self) -> dict[str, Any]:
        """Return scene provenance and distances as a JSON-serializable dictionary with the existing field names."""
        return asdict(self)


# ========================================================================================================
# PUBLIC FLOW: MOUNT THE WORLD, READ ITS CONTRACT, DERIVE TASK CONFIGURATION
# ========================================================================================================
def mount_group1_scene(
    stage: Any, *, source_usd_path: str | Path, inspector_template_usd: str | Path,
    mount_prim: str = GROUP1_MOUNT_PRIM,
) -> Group1SceneSpec:
    """Reference the complete Group 1 world, add Group 3's Inspector/camera and return its scene contract.

    Preserve the published geometry, materials, lights and collision meshes. Deactivate only the nested
    PhysicsScene because Isaac Lab owns the active solver. Both files are checked before stage mutation.
    """
    source_usd = _resolve_usd_file(source_usd_path, label="Group 1 scene USD")
    template_usd = _resolve_usd_file(inspector_template_usd, label="Group 3 inspector template USD")

    # Reference the published default world, including its asset hierarchy and relative dependencies.
    mounted_world = stage.DefinePrim(mount_prim, "Xform")
    mounted_world.GetReferences().AddReference(source_usd)
    mounted_world.SetCustomDataByKey("group1_source_usd", source_usd)

    # Simple remains the template for our controlled body and overview camera, not a second target scene.
    _add_template_reference(
        stage, destination=f"{mount_prim}/Inspector", template_usd=template_usd,
        template_prim="/Scene/Inspector", type_name="Xform",
    )
    _add_template_reference(
        stage, destination=f"{mount_prim}/OverviewCamera", template_usd=template_usd,
        template_prim="/Scene/OverviewCamera", type_name="Camera",
    )

    # Removing the nested solver must not disable Group 1's static collision geometry.
    group1_physics_scene = stage.GetPrimAtPath(f"{mount_prim}/PhysicsScene")
    if group1_physics_scene and group1_physics_scene.IsValid():
        group1_physics_scene.SetActive(False)

    return read_group1_scene_spec(stage, source_usd=source_usd, mount_prim=mount_prim)


def read_group1_scene_spec(
    stage: Any, *, source_usd: str, mount_prim: str = GROUP1_MOUNT_PRIM,
) -> Group1SceneSpec:
    """Read five authored zone spheres from an already-mounted world and validate their shared origin.

    Centers are converted from world coordinates to the mount's local axes. Radii retain the published
    metre-valued sphere attributes; the compatible asset supplies their derived-radius provenance.
    The visual target center comes from the version constant, independently of these measured centers.
    """
    from pxr import Usd, UsdGeom

    # All five zones share this stable mount transform at the same default USD time.
    time_code = Usd.TimeCode.Default()
    mounted_world = stage.GetPrimAtPath(mount_prim)
    mount_to_world = UsdGeom.Xformable(mounted_world).ComputeLocalToWorldTransform(time_code)
    world_to_mount = mount_to_world.GetInverse()

    measurements = {
        name: _read_zone_radius_and_center(
            stage, zone_path=f"{mount_prim}/{GROUP1_ZONES_SCOPE}/{zone_name}",
            world_to_mount=world_to_mount, time_code=time_code,
        )
        for name, zone_name in GROUP1_ZONE_NAMES
    }
    zone_centers_m = [measurement[1] for measurement in measurements.values()]
    mission_origin_m = zone_centers_m[0]
    if any(math.dist(mission_origin_m, center_m) > 1e-5 for center_m in zone_centers_m[1:]):
        raise ValueError("Group 1 safety zones do not share one mission origin")

    return Group1SceneSpec(
        source_usd=source_usd, mounted_world_prim=mount_prim, mission_origin_m=mission_origin_m,
        keepout_m=measurements["keepout"][0], standoff_m=measurements["standoff"][0],
        outer_range_m=measurements["outer"][0],
        mirror_survey_m=measurements["mirror"][0], sunshield_survey_m=measurements["sunshield"][0],
        visual_target_center_m=GROUP1_VISUAL_TARGET_CENTER_M,
    )


def mission_config_from_group1(base: FreeFlyerConfig, scene: Group1SceneSpec) -> FreeFlyerConfig:
    """Return core task configuration derived from Group 1's keep-out, standoff and outer radii.

    ApproachCorridor is the published outer sphere and supplies max_range_m. The core retains ownership
    of the directional corridor, velocity limits, controller gains and approach/abort distance rules.
    """
    from autonomous.environment.task_rules import derive_config_from_scene_zones

    return derive_config_from_scene_zones(
        base, keepout_m=scene.keepout_m, standoff_m=scene.standoff_m, outer_range_m=scene.outer_range_m,
    )


# ========================================================================================================
# PRIVATE USD HELPERS: FILE VALIDATION, TEMPLATE REFERENCES AND ZONE MEASUREMENT
# ========================================================================================================
def _resolve_usd_file(path: str | Path, *, label: str) -> str:
    """Resolve a local file to an absolute path or raise a labelled error; USD composition happens later."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return str(resolved)


def _add_template_reference(
    stage: Any, *, destination: str, template_usd: str, template_prim: str, type_name: str,
) -> None:
    """Define the destination prim and reference the specified Inspector or camera prim from its template."""
    from pxr import Sdf

    prim = stage.DefinePrim(destination, type_name)
    prim.GetReferences().AddReference(Sdf.Reference(template_usd, Sdf.Path(template_prim)))


def _read_zone_radius_and_center(
    stage: Any, *, zone_path: str, world_to_mount: Any, time_code: Any,
) -> tuple[float, tuple[float, float, float]]:
    """Return (authored radius, mount-local center) in metres after checking sphere type and radius provenance.

    Reuse the caller's world-to-mount matrix; each zone still needs its own world transform. Reject absent
    spheres, missing derived radii and disagreements with the authored radius using the existing tolerances.
    """
    from pxr import UsdGeom

    zone_prim = stage.GetPrimAtPath(zone_path)
    if not zone_prim or not zone_prim.IsA(UsdGeom.Sphere):
        found = "nothing" if not zone_prim else zone_prim.GetTypeName()
        raise ValueError(f"expected Group 1 Sphere at {zone_path}; found {found}")

    # Radius provenance is an asset contract check; task constraints are evaluated separately by the core.
    sphere = UsdGeom.Sphere(zone_prim)
    radius_m = float(sphere.GetRadiusAttr().Get())
    derived_radius = zone_prim.GetAttribute("zone:derivedRadiusMeters").Get()
    if derived_radius is None:
        raise ValueError(f"Group 1 zone {zone_path} lacks derived radius provenance")
    derived_radius_m = float(derived_radius)
    if not math.isclose(radius_m, derived_radius_m, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError(
            f"Group 1 zone {zone_path} radius {radius_m} disagrees with "
            f"zone:derivedRadiusMeters {derived_radius_m}"
        )

    # Convert only the center into the mount's axes; keep the published radius value unchanged.
    zone_to_world = UsdGeom.Xformable(zone_prim).ComputeLocalToWorldTransform(time_code)
    center_world_m = zone_to_world.ExtractTranslation()
    center_mount_m = world_to_mount.Transform(center_world_m)
    return radius_m, tuple(float(center_mount_m[index]) for index in range(3))
