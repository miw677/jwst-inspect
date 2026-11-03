"""Mount the independent Group 1 inspection scene and read its contract for Group 3.

Group 1 owns the target geometry, materials, labels, collision meshes, lights and authored zone radii.
The local composition adds the Inspector, cameras and space background without using Simple.
Zone radii and the target's visual bounding centre come from the composed USD.
USD imports stay inside scene functions so configuration conversion works without Isaac installed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

from autonomous.environment.definitions import FreeFlyerConfig
from interface.group1.group1_inspector import inspector_mission


# ========================================================================================================
# PUBLISHED ASSET, MOUNT LOCATION AND ZONE NAMES
# ========================================================================================================
DEFAULT_GROUP1_SCENE_USD = Path(__file__).with_name("group1_scene") / "solar_scene.usda"
GROUP1_SCENE_FILES = {
    "jwst": DEFAULT_GROUP1_SCENE_USD.with_name("jwst_scene.usda"),
    # JWST v3 read in place from its pinned version folder under Group 1's evaluation lighting, for R2P evaluation.
    "jwst_eval": DEFAULT_GROUP1_SCENE_USD.with_name("jwst_eval_scene.usda"),
    "roman": DEFAULT_GROUP1_SCENE_USD.with_name("roman_scene.usda"),
    "solar": DEFAULT_GROUP1_SCENE_USD,
}
GROUP1_SCENE_MODES = tuple(GROUP1_SCENE_FILES)
DEFAULT_GROUP1_SCENE_MODE = "solar"
GROUP1_MOUNT_PRIM = "/World/envs/env_0"
GROUP1_ZONES_SCOPE = "Zones"
GROUP1_ZONE_NAMES = (
    ("outer", "ApproachCorridor"), ("keepout", "KeepOutShell"), ("standoff", "StandoffShell"),
    ("mirror", "MirrorSurvey"), ("sunshield", "SunshieldSurvey"),
)
# Default only for programmatically constructed specs; mounted scenes measure their actual render geometry.
GROUP1_VISUAL_TARGET_CENTER_M = (-4.460, 0.000, 5.229)


# ========================================================================================================
# SCENE CONTRACT: PROVENANCE, DISTANCES AND VALIDATION
# ========================================================================================================
@dataclass(frozen=True, slots=True)
class Group1SceneSpec:
    """Authored zones and measured visual centre, in metres and mount-local axes."""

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

    # Visual pointing uses the target centre, independently of the safety origin.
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
    stage: Any, *, source_usd_path: str | Path,
    mount_prim: str = GROUP1_MOUNT_PRIM,
    scene_mode: str = DEFAULT_GROUP1_SCENE_MODE,
) -> Group1SceneSpec:
    """Reference the composed Group 1 scene, validate its Inspector/cameras and return its zone contract.

    Select the independent JWST, JWST evaluation, Roman or Solar composition before loading. An explicit USD path
    overrides that default. Isaac Lab owns the solver; geometry and lighting come from the chosen file.
    """
    if scene_mode not in GROUP1_SCENE_MODES:
        raise ValueError(f"Group 1 scene mode must be one of: {', '.join(GROUP1_SCENE_MODES)}")
    source_usd = _resolve_usd_file(source_usd_path or GROUP1_SCENE_FILES[scene_mode], label="Group 1 scene USD")
    from pxr import Sdf, UsdGeom, UsdPhysics

    source_layer = Sdf.Layer.FindOrOpen(source_usd)
    if not source_layer:
        raise ValueError(f"Cannot open Group 1 scene USD: {source_usd}")
    metadata = source_layer.pseudoRoot
    if metadata.GetInfo("metersPerUnit") != 1.0 or metadata.GetInfo("upAxis") != "Z":
        raise ValueError("Group 1 composition must declare metersPerUnit=1 and upAxis=Z")
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("The simulation stage must use metres and Z-up for Group 1")

    # Reference the published default world, including its asset hierarchy and relative dependencies.
    mounted_world = stage.DefinePrim(mount_prim, "Xform")
    from interface.group1.asset_baseline import bind_scene_assets

    bound_source, bound_layers = bind_scene_assets(source_usd)
    mounted_world.GetReferences().AddReference(bound_source)
    mounted_world.SetCustomDataByKey("group1_source_usd", source_usd)

    # Each composition owns its Inspector model and cameras.
    inspector = stage.GetPrimAtPath(f"{mount_prim}/Inspector")
    if not inspector or not inspector.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError("Group 1 composition must contain an Inspector rigid body")
    for camera_path in ("Inspector/InspectionCamera", "OverviewCamera"):
        camera = stage.GetPrimAtPath(f"{mount_prim}/{camera_path}")
        if not camera or not camera.IsA(UsdGeom.Camera):
            raise ValueError(f"Group 1 composition is missing camera {camera_path}")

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
    The visual target centre is measured independently from target render bounds.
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
        visual_target_center_m=_target_visual_center(stage, mount_prim),
    )


def mission_config_from_group1(base: FreeFlyerConfig, scene: Group1SceneSpec) -> FreeFlyerConfig:
    """Return core task configuration derived from Group 1's keep-out, standoff and outer radii.

    ApproachCorridor is the published outer sphere and supplies max_range_m. The core retains ownership
    of the directional corridor, velocity limits, controller gains and approach/abort distance rules.
    """
    from autonomous.environment.task_rules import derive_config_from_scene_zones

    return derive_config_from_scene_zones(
        inspector_mission(base), keepout_m=scene.keepout_m, standoff_m=scene.standoff_m,
        outer_range_m=scene.outer_range_m,
    )


# ========================================================================================================
# PRIVATE USD HELPERS: FILE VALIDATION AND ZONE MEASUREMENT
# ========================================================================================================
def _resolve_usd_file(path: str | Path, *, label: str) -> str:
    """Resolve a local file to an absolute path or raise a labelled error; USD composition happens later."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return str(resolved)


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


def _target_visual_center(stage, mount_prim):
    """Measure only target render geometry; cameras, Inspector, lights and safety zones are excluded."""
    from pxr import Gf, Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bounds = Gf.Range3d()
    root = stage.GetPrimAtPath(mount_prim)
    for child in root.GetChildren():
        if child.GetName() in ("Inspector", "Zones", "InspectionZonesV2", "SpaceBackground", "Environment"):
            continue
        if any(prim.IsA(UsdGeom.Mesh) for prim in Usd.PrimRange(child)):
            box = cache.ComputeRelativeBound(child, root).ComputeAlignedRange()
            if not box.IsEmpty():
                bounds.UnionWith(box)
    if bounds.IsEmpty():
        raise ValueError("Group 1 scene has no target render bounds")
    return tuple(bounds.GetMidpoint())
