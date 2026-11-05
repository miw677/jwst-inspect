"""Author a Camera prim onto Group 1's scene without touching their files.

The Factory requires a pre-existing Camera-typed prim at a configured path
(factory/camera.py's positioning system fully recomputes its pose from scene
bounds every frame, azimuth/elevation only; it never reads the prim's
existing transform). Group 1's published scene ships zero cameras, so this
writes a tiny sublayer that references their scene and adds one Camera prim,
then reopens and verifies it the same way the Factory's own validity check
does before calling it done.
"""

import os
from pathlib import Path

from pxr import Usd, UsdGeom

GROUP1_ASSETS_ROOT = os.environ.get("GROUP1_ASSETS_ROOT", "/data/shared/assets")
GROUP1_SCENE_VERSION = os.environ.get("GROUP1_SCENE_VERSION", "jwst_inspect_scene_v1_1")

SOURCE_SCENE = os.environ.get(
    "GROUP1_SCENE_USD",
    f"{GROUP1_ASSETS_ROOT}/{GROUP1_SCENE_VERSION}/{GROUP1_SCENE_VERSION}.usda",
)
CAMERA_PATH = os.environ.get("CAMERA_OVERLAY_PATH", "/World/Camera")
OUTPUT_PATH = os.environ.get(
    "CAMERA_OVERLAY_OUTPUT",
    str(Path(__file__).resolve().parents[2] / "interface" / f"group1_camera_overlay_{GROUP1_SCENE_VERSION}.usda"),
)


def main():
    print(f"[before] source_scene={SOURCE_SCENE}")
    print(f"[before] camera_path={CAMERA_PATH}")
    print(f"[before] output={OUTPUT_PATH}")

    if not Path(SOURCE_SCENE).exists():
        raise FileNotFoundError(f"source scene not found: {SOURCE_SCENE}")

    out_path = Path(OUTPUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        out_path.unlink()

    source_stage = Usd.Stage.Open(SOURCE_SCENE)
    source_default_prim = source_stage.GetDefaultPrim()
    if not source_default_prim:
        raise RuntimeError(f"source scene has no defaultPrim set: {SOURCE_SCENE}")
    print(f"[during] source defaultPrim={source_default_prim.GetName()!r}")

    stage = Usd.Stage.CreateNew(str(out_path))
    stage.GetRootLayer().subLayerPaths.append(SOURCE_SCENE)
    # defaultPrim is per-layer metadata, not inherited through a sublayer
    # composition, so this new root layer needs its own or Kit refuses to load it
    stage.SetDefaultPrim(stage.GetPrimAtPath(f"/{source_default_prim.GetName()}"))

    parent_path = str(Path(CAMERA_PATH).parent)
    if parent_path != "/":
        stage.OverridePrim(parent_path)

    UsdGeom.Camera.Define(stage, CAMERA_PATH)
    stage.GetRootLayer().Save()
    print(f"[during] wrote sublayer referencing {SOURCE_SCENE}, defined Camera at {CAMERA_PATH}")

    # verify with a fresh stage open, mirroring generate_dataset.py's own check exactly
    verify_stage = Usd.Stage.Open(str(out_path))
    camera_prim = verify_stage.GetPrimAtPath(CAMERA_PATH)

    if not camera_prim.IsValid():
        raise RuntimeError(f"verification failed: {CAMERA_PATH} is not a valid prim after reopening")

    if camera_prim.GetTypeName() != "Camera":
        raise RuntimeError(f"verification failed: {CAMERA_PATH} is type {camera_prim.GetTypeName()!r}, not Camera")

    # confirm the sublayered geometry is still reachable through this stage,
    # not just the camera we added
    mesh_count = sum(1 for p in verify_stage.Traverse() if p.GetTypeName() == "Mesh")
    if mesh_count == 0:
        raise RuntimeError("verification failed: 0 Mesh prims visible through the overlay, sublayer did not compose")

    print(f"[after] verified: Camera prim valid at {CAMERA_PATH}, {mesh_count} mesh prims still reachable through the sublayer")
    print(f"[after] wrote {out_path}")


if __name__ == "__main__":
    main()
