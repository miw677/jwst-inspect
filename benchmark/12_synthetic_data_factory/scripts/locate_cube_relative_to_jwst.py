from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": True
})

import omni.usd
from pxr import UsdGeom


SCENE = (
    "/data/groups/benchmark/jwst_inspect/"
    "3D_world_baseline/"
    "satellite_and_telescope.usdz"
)

PATHS = [
    "/root/Cube/Cube",

    "/root/James_Webb_Space_Telescope_jwst_all",

    "/root/James_Webb_Space_Telescope_jwst_all/"
    "James_Webb_Space_Telescope_jwst_z_up",

    "/root/James_Webb_Space_Telescope_jwst_all/"
    "James_Webb_Space_Telescope_jwst_z_up/"
    "James_Webb_Space_Telescope_jwst/"
    "James_Webb_Space_Telescope_nu_jwst_sc",

    "/root/James_Webb_Space_Telescope_jwst_all/"
    "James_Webb_Space_Telescope_jwst_z_up/"
    "James_Webb_Space_Telescope_jwst/"
    "James_Webb_Space_Telescope_jwst_tower",
]


context = omni.usd.get_context()
context.open_stage(SCENE)

for _ in range(20):
    simulation_app.update()

stage = context.get_stage()

bbox_cache = UsdGeom.BBoxCache(
    0,
    [
        UsdGeom.Tokens.default_,
        UsdGeom.Tokens.render,
        UsdGeom.Tokens.proxy,
    ]
)

print("\n========================================")
print("CUBE POSITION VS JWST ASSEMBLIES")
print("========================================")

for path in PATHS:

    prim = stage.GetPrimAtPath(path)

    print(f"\nPATH:")
    print(path)

    if not prim.IsValid():
        print("  INVALID")
        continue

    xformable = UsdGeom.Xformable(prim)

    world_transform = (
        xformable.ComputeLocalToWorldTransform(0)
    )

    position = world_transform.ExtractTranslation()

    bbox = bbox_cache.ComputeWorldBound(prim)
    aligned = bbox.ComputeAlignedRange()

    minimum = aligned.GetMin()
    maximum = aligned.GetMax()

    center = (
        (minimum[0] + maximum[0]) / 2,
        (minimum[1] + maximum[1]) / 2,
        (minimum[2] + maximum[2]) / 2,
    )

    size = (
        maximum[0] - minimum[0],
        maximum[1] - minimum[1],
        maximum[2] - minimum[2],
    )

    print(
        f"  World position : "
        f"{tuple(position)}"
    )

    print(
        f"  BBox center    : "
        f"{center}"
    )

    print(
        f"  BBox size      : "
        f"{size}"
    )

simulation_app.close()
