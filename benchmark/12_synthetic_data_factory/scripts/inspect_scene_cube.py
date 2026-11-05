from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": True
})

import omni.usd

from pxr import (
    UsdGeom,
    UsdShade,
)


SCENE = (
    "/data/groups/benchmark/jwst_inspect/"
    "3D_world_baseline/"
    "satellite_and_telescope.usdz"
)

CUBE_PATH = "/root/Cube/Cube"


context = omni.usd.get_context()

context.open_stage(
    SCENE
)

for _ in range(20):
    simulation_app.update()

stage = context.get_stage()

prim = stage.GetPrimAtPath(
    CUBE_PATH
)


print("\n========================================")
print("CUBE INSPECTION")
print("========================================")

print(
    f"Path       : {CUBE_PATH}"
)

print(
    f"Valid      : {prim.IsValid()}"
)

if prim.IsValid():

    print(
        f"Type       : {prim.GetTypeName()}"
    )

    print(
        f"Active     : {prim.IsActive()}"
    )

    print(
        f"Loaded     : {prim.IsLoaded()}"
    )

    # ----------------------------------------
    # Visibility
    # ----------------------------------------

    imageable = UsdGeom.Imageable(
        prim
    )

    visibility = (
        imageable.ComputeVisibility()
    )

    print(
        f"Visibility : {visibility}"
    )


    # ----------------------------------------
    # Local and world transform
    # ----------------------------------------

    xformable = UsdGeom.Xformable(
        prim
    )

    world_transform = (
        xformable.ComputeLocalToWorldTransform(
            0
        )
    )

    translation = (
        world_transform.ExtractTranslation()
    )

    print(
        "World position:"
    )

    print(
        f"  X: {translation[0]}"
    )

    print(
        f"  Y: {translation[1]}"
    )

    print(
        f"  Z: {translation[2]}"
    )


    # ----------------------------------------
    # Bounding box
    # ----------------------------------------

    bbox_cache = UsdGeom.BBoxCache(
        0,
        [
            UsdGeom.Tokens.default_,
            UsdGeom.Tokens.render,
            UsdGeom.Tokens.proxy,
        ]
    )

    bbox = bbox_cache.ComputeWorldBound(
        prim
    )

    aligned = bbox.ComputeAlignedRange()

    minimum = aligned.GetMin()
    maximum = aligned.GetMax()

    size = maximum - minimum

    print(
        "\nWorld bounding box:"
    )

    print(
        f"  Min : {minimum}"
    )

    print(
        f"  Max : {maximum}"
    )

    print(
        f"  Size: {size}"
    )


    # ----------------------------------------
    # Material
    # ----------------------------------------

    binding_api = (
        UsdShade.MaterialBindingAPI(
            prim
        )
    )

    material, relationship = (
        binding_api.ComputeBoundMaterial()
    )

    if material:

        print(
            "\nMaterial:"
        )

        print(
            f"  {material.GetPath()}"
        )

    else:

        print(
            "\nMaterial: NONE"
        )


    # ----------------------------------------
    # Parent hierarchy
    # ----------------------------------------

    print(
        "\nParent hierarchy:"
    )

    current = prim

    while (
        current
        and
        current.IsValid()
    ):

        print(
            f"  {current.GetPath()} "
            f"[{current.GetTypeName()}]"
        )

        if str(
            current.GetPath()
        ) == "/":

            break

        current = current.GetParent()


simulation_app.close()
