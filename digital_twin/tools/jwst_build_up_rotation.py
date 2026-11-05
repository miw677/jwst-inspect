"""Author a turntable layer over the JWST scene: the craft spins about its centre while its subsystems (or single parts) appear bottom to top or smallest to largest."""

import getpass  # account for the private output default
import math  # angle and step arithmetic
import os  # knobs from the environment
import time  # elapsed reporting
from pathlib import Path  # output paths

import numpy as np  # size ordering and step partition
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # stage composition, authoring and the star dome

# pinned published scene, never the current pointer
SOURCE_STAGE = Path(os.environ.get("DEMO_SOURCE_STAGE", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/jwst_inspect_scene_v4.usda"))
OUT_STAGE = Path(os.environ.get("DEMO_OUT", f"{os.environ.get('DT_PRIVATE_SCRATCH', f'/data/scratch/{getpass.getuser()}')}/jwst_build_up_rotation.usda"))
# 60 keeps the per-frame turn near 1.3 degrees at the default spin, where 24 would step 3.2 degrees
FPS = float(os.environ.get("DEMO_FPS", "60"))
# the groups appear over the build; the craft then turns DEMO_FINAL_REVOLUTIONS more full turns with every group visible
BUILD_SECONDS = float(os.environ.get("DEMO_BUILD_SECONDS", "7.704"))
# one constant spin rate through the build and the final turns
SPIN_DEG_PER_S = float(os.environ.get("DEMO_SPIN_DEG_PER_S", "75.94"))
FINAL_REVOLUTIONS = float(os.environ.get("DEMO_FINAL_REVOLUTIONS", "1"))
# the spin rises from rest and settles back to rest along a cosine over this many seconds; 0 starts and stops at full speed
EASE_SECONDS = float(os.environ.get("DEMO_EASE_SECONDS", "1.0"))
STEPS = int(os.environ.get("DEMO_STEPS", "60"))
AXIS = os.environ.get("DEMO_AXIS", "Z").upper()
# diagonal ranks thin booms and struts by their length; volume ranks them by their box
SIZE_METRIC = os.environ.get("DEMO_SIZE_METRIC", "diagonal")
LIGHTING_VARIANT = os.environ.get("DEMO_LIGHTING_VARIANT", "")
# star dome brightness for the background; the 8k map's brightest 0.1 percent of texels sit at 0.19 or above, so 5000 puts them near a quarter of a sunlit diffuse surface; 0 keeps the authored value
STAR_INTENSITY = float(os.environ.get("DEMO_STAR_INTENSITY", "5000"))
CAMERA_DISTANCE_FACTOR = float(os.environ.get("DEMO_CAMERA_DISTANCE_FACTOR", "1.6"))
CAMERA_ELEVATION_DEG = float(os.environ.get("DEMO_CAMERA_ELEVATION_DEG", "20"))
CAMERA_FOCAL_MM = float(os.environ.get("DEMO_CAMERA_FOCAL_MM", "24"))
# children of the default prim that hold no meshes (environment, scopes, physics) are not part of the craft
CRAFT_ROOT = os.environ.get("DEMO_CRAFT_ROOT", "/World")
# group reveals each top-level subsystem (Propulsion, DeploymentTower, ...) whole; mesh reveals individual parts in DEMO_STEPS waves
GRANULARITY = os.environ.get("DEMO_GRANULARITY", "group")
# height reveals bottom to top by each element's box centre along the stage up axis; size reveals smallest first
ORDER = os.environ.get("DEMO_ORDER", "height")
# trees the output may never resolve into; the published copies are read, never written
PROTECTED_ROOTS = tuple(p for p in os.environ.get("DEMO_PROTECTED_ROOTS", "/data/shared,/data/groups").split(",") if p)
# the mark this tool leaves on its own layer, so it only ever clears a layer it wrote
GENERATOR = "jwst_build_up_rotation"


def mesh_size(box: Gf.Range3d) -> float:
    """Size of one mesh's world box under the chosen metric."""
    extent = np.array(box.GetSize())
    if SIZE_METRIC == "volume":
        return float(np.prod(np.maximum(extent, 1e-6)))
    if SIZE_METRIC == "diagonal":
        return float(np.linalg.norm(extent))
    raise ValueError(f"DEMO_SIZE_METRIC must be diagonal or volume, got {SIZE_METRIC!r}")


def frames() -> tuple[int, int]:
    """Check the knobs and return the clip's last frame and the frame the build finishes on."""
    if AXIS not in ("X", "Y", "Z"):
        raise ValueError(f"DEMO_AXIS must be X, Y or Z, got {AXIS!r}")
    if ORDER not in ("height", "size"):
        raise ValueError(f"DEMO_ORDER must be height or size, got {ORDER!r}")
    if GRANULARITY not in ("group", "mesh"):
        raise ValueError(f"DEMO_GRANULARITY must be group or mesh, got {GRANULARITY!r}")
    if EASE_SECONDS < 0 or EASE_SECONDS > BUILD_SECONDS:
        raise ValueError(f"need 0 <= DEMO_EASE_SECONDS <= DEMO_BUILD_SECONDS, got ease={EASE_SECONDS} build={BUILD_SECONDS}")
    if BUILD_SECONDS <= 0 or SPIN_DEG_PER_S <= 0 or FINAL_REVOLUTIONS < 0 or STEPS < 1:
        raise ValueError(f"need DEMO_BUILD_SECONDS > 0, DEMO_SPIN_DEG_PER_S > 0, DEMO_FINAL_REVOLUTIONS >= 0, DEMO_STEPS >= 1; got build={BUILD_SECONDS} spin={SPIN_DEG_PER_S} final={FINAL_REVOLUTIONS} steps={STEPS}")
    build_frames = round(BUILD_SECONDS * FPS)
    # an ease-out runs at half speed on average, so the final turns need half the ease longer
    return build_frames + round((FINAL_REVOLUTIONS * 360.0 / SPIN_DEG_PER_S + 0.5 * EASE_SECONDS) * FPS), build_frames


def spin_angles(end_frame: int, build_frames: int) -> np.ndarray:
    """Per-frame turntable angle: constant spin with cosine ease-in and ease-out, and exactly FINAL_REVOLUTIONS after the build."""
    t = np.arange(end_frame + 1) / FPS
    total = end_frame / FPS
    rate = np.full_like(t, SPIN_DEG_PER_S)
    if EASE_SECONDS > 0:
        rate *= 0.5 - 0.5 * np.cos(np.pi * np.clip(t / EASE_SECONDS, 0.0, 1.0))
        rate *= 0.5 - 0.5 * np.cos(np.pi * np.clip((total - t) / EASE_SECONDS, 0.0, 1.0))
    # trapezoid integration of the rate gives the angle at every frame
    angle = np.concatenate(([0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) / FPS)))
    # rescale only the post-build part so it covers exactly the requested turns
    final = angle[build_frames:] - angle[build_frames]
    if FINAL_REVOLUTIONS > 0:
        angle[build_frames:] = angle[build_frames] + final * (360.0 * FINAL_REVOLUTIONS / final[-1])
    return angle


def author(stage: Usd.Stage, *, end_frame: int, build_frames: int, started: float) -> None:
    """Author the turntable rotation, the size-ordered reveal and the demo camera into the stage's current edit target."""
    # craft groups are the children of the craft root that carry meshes
    root = stage.GetPrimAtPath(CRAFT_ROOT)
    groups = [child for child in root.GetChildren() if child.IsA(UsdGeom.Xformable) and any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(child))]
    preset = [str(g.GetPath()) for g in groups if UsdGeom.Xformable(g).GetXformOpOrderAttr().Get()]
    if preset:
        raise RuntimeError(f"craft groups already carry transforms, which a shared pivot would override: {preset}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    meshes = []
    for group in groups:
        for prim in Usd.PrimRange(group):
            if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if box.IsEmpty():
                continue
            meshes.append((mesh_size(box), str(prim.GetPath()), box, str(group.GetPath())))
    if not meshes:
        raise RuntimeError(f"no visible meshes under {CRAFT_ROOT}")
    meshes.sort(key=lambda item: (item[0], item[1]))
    whole = Gf.Range3d()
    for _, _, box, _ in meshes:
        whole.UnionWith(box)
    centre = whole.GetMidpoint()
    sizes = np.array([m[0] for m in meshes])
    print(f"[DEMO meshes] groups={len(groups)} meshes={len(meshes)} size_min={sizes.min():.4g} size_median={np.median(sizes):.4g} size_max={sizes.max():.4g} centre={tuple(round(v, 3) for v in centre)} extent={tuple(round(v, 3) for v in whole.GetSize())} elapsed_s={time.perf_counter() - started:.1f}", flush=True)

    angles = spin_angles(end_frame, build_frames)
    build_degrees = float(angles[build_frames])
    # one pivot rotation on every craft group turns the craft as one rigid body while the lights under the environment stay fixed
    for group in groups:
        xform = UsdGeom.Xformable(group)
        xform.AddTranslateOp(opSuffix="pivot").Set(Gf.Vec3d(centre))
        rotate = {"X": xform.AddRotateXOp, "Y": xform.AddRotateYOp, "Z": xform.AddRotateZOp}[AXIS](opSuffix="turntable")
        # one key per frame carries the eased profile; linear interpolation between keys covers any playback rate
        for frame, degrees in enumerate(angles):
            rotate.Set(float(degrees), Usd.TimeCode(frame))
        xform.AddTranslateOp(opSuffix="pivot", isInverseOp=True)
    print(f"[DEMO rotation] groups={len(groups)} axis={AXIS} degrees=0..{build_degrees:.0f} over build frames 0..{build_frames} then +{360.0 * FINAL_REVOLUTIONS:.0f} to frame {end_frame} ease_s={EASE_SECONDS} fps={FPS:g} keys={len(angles)} pivot=bbox_centre", flush=True)

    # each element is a whole top-level group (the union of its mesh boxes) or a single mesh, keyed by height or by size
    if GRANULARITY == "group":
        boxes: dict[str, Gf.Range3d] = {}
        for _, _, box, group_path in meshes:
            boxes.setdefault(group_path, Gf.Range3d()).UnionWith(box)
    else:
        boxes = {path: box for _, path, box, _ in meshes}
    up = "XYZ".index(UsdGeom.GetStageUpAxis(stage).upper())
    elements = sorted(((box.GetMidpoint()[up] if ORDER == "height" else mesh_size(box)), path) for path, box in boxes.items())
    steps = len(elements) if GRANULARITY == "group" else min(STEPS, len(elements))
    batches = np.array_split(np.arange(len(elements)), steps)
    # step 0 is visible from the first frame and the last step lands on the build's final frame
    for step, batch in enumerate(batches):
        frame = round(step * build_frames / max(len(batches) - 1, 1))
        for index in batch:
            vis = UsdGeom.Imageable(stage.GetPrimAtPath(elements[index][1])).GetVisibilityAttr()
            if frame > 0:
                vis.Set(UsdGeom.Tokens.invisible, Usd.TimeCode(0))
            vis.Set(UsdGeom.Tokens.inherited, Usd.TimeCode(frame))
        if GRANULARITY == "group" or step % max(len(batches) // 10, 1) == 0 or step == len(batches) - 1:
            names = ",".join(elements[i][1].rsplit("/", 1)[-1] for i in batch) if GRANULARITY == "group" else f"{len(batch)} meshes"
            print(f"[DEMO reveal] step={step + 1}/{len(batches)} frame={frame} t_s={frame / FPS:.2f} {names} {'height_m' if ORDER == 'height' else 'size'}={elements[batch[0]][0]:.4g}..{elements[batch[-1]][0]:.4g}", flush=True)

    # the dome stays background-only: zero diffuse and specular, so brighter stars never light the craft
    if STAR_INTENSITY > 0:
        dome_prim = stage.GetPrimAtPath(f"{CRAFT_ROOT}/Environment/StarDome")
        if not dome_prim.IsValid() or not dome_prim.IsA(UsdLux.DomeLight):
            raise RuntimeError(f"no star dome at {CRAFT_ROOT}/Environment/StarDome")
        dome = UsdLux.DomeLight(dome_prim)
        dome.CreateIntensityAttr().Set(STAR_INTENSITY)
        dome.CreateDiffuseAttr().Set(0.0)
        dome.CreateSpecularAttr().Set(0.0)
        print(f"[DEMO stars] dome={dome_prim.GetPath()} intensity={STAR_INTENSITY:g} diffuse=0 specular=0 texture={dome.GetTextureFileAttr().Get()}", flush=True)
    if LIGHTING_VARIANT:
        vset = stage.GetPrimAtPath(f"{CRAFT_ROOT}/Environment").GetVariantSets().GetVariantSet("lighting")
        if LIGHTING_VARIANT not in vset.GetVariantNames():
            raise ValueError(f"DEMO_LIGHTING_VARIANT {LIGHTING_VARIANT!r} not in {vset.GetVariantNames()}")
        vset.SetVariantSelection(LIGHTING_VARIANT)

    # a fixed camera framing the whole craft from a raised three-quarter view
    radius = 0.5 * whole.GetSize().GetLength()
    # the bounding sphere fills the horizontal field at factor 1: tan(half field) = aperture / (2 focal)
    distance = CAMERA_DISTANCE_FACTOR * radius * (2 * CAMERA_FOCAL_MM) / 36.0
    up = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[UsdGeom.GetStageUpAxis(stage).upper()]
    side = Gf.Vec3d(0, 1, 0) if up[1] == 0 else Gf.Vec3d(1, 0, 0)
    elevation = math.radians(CAMERA_ELEVATION_DEG)
    eye = Gf.Vec3d(centre) + (side * math.cos(elevation) + up * math.sin(elevation)) * distance
    camera = UsdGeom.Camera.Define(stage, "/DemoCamera")
    camera.CreateFocalLengthAttr(CAMERA_FOCAL_MM)
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, float(distance * 4)))
    look = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(centre), up).GetInverse()
    camera.AddTransformOp().Set(look)
    print(f"[DEMO camera] path=/DemoCamera eye={tuple(round(v, 2) for v in eye)} distance_m={distance:.2f} focal_mm={CAMERA_FOCAL_MM}", flush=True)


def guard_output(out: Path, source: Path) -> None:
    """Refuse an output that would clear the source stage, a layer it composes, a file in a protected tree, or a file this tool did not write, before anything is opened for writing."""
    target = out.resolve()
    source_stage = Usd.Stage.Open(str(source))
    composed = {Path(layer.realPath).resolve() for layer in source_stage.GetUsedLayers() if layer.realPath}
    if target == source.resolve() or target in composed:
        raise SystemExit(f"refused: DEMO_OUT {out} resolves to {target}, which the source stage {source} composes; clearing it would erase the scene")
    for root in PROTECTED_ROOTS:
        if target.is_relative_to(Path(root).resolve()):
            raise SystemExit(f"refused: DEMO_OUT {out} resolves to {target}, inside the protected tree {root} (DEMO_PROTECTED_ROOTS)")
    if target.exists():
        existing = Sdf.Layer.FindOrOpen(str(target))
        if existing is None or existing.customLayerData.get("generator") != GENERATOR:
            raise SystemExit(f"refused: {target} exists and was not written by {GENERATOR}; name a new DEMO_OUT")
    print(f"[DEMO guard] out={target} composed_layers={len(composed)} protected={','.join(PROTECTED_ROOTS)} existing={'own' if target.exists() else 'none'}", flush=True)


def main() -> None:
    started = time.perf_counter()
    end_frame, build_frames = frames()
    print(f"[DEMO start] source={SOURCE_STAGE} out={OUT_STAGE} fps={FPS} build_s={BUILD_SECONDS} spin_deg_per_s={SPIN_DEG_PER_S} final_revolutions={FINAL_REVOLUTIONS} steps={STEPS} axis={AXIS} order={ORDER} granularity={GRANULARITY} metric={SIZE_METRIC} lighting={LIGHTING_VARIANT or 'authored'}", flush=True)
    if not SOURCE_STAGE.exists():
        raise FileNotFoundError(f"source stage absent: {SOURCE_STAGE}")

    # a new layer sublayers the scene, so the copy itself is never edited
    guard_output(OUT_STAGE, SOURCE_STAGE)
    OUT_STAGE.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(OUT_STAGE)) if not OUT_STAGE.exists() else Sdf.Layer.FindOrOpen(str(OUT_STAGE))
    layer.Clear()
    layer.customLayerData = {"generator": GENERATOR}
    layer.subLayerPaths.append(str(SOURCE_STAGE))
    stage = Usd.Stage.Open(layer)
    stage.SetEditTarget(stage.GetRootLayer())
    stage.SetDefaultPrim(stage.GetPrimAtPath(CRAFT_ROOT))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(Usd.Stage.Open(str(SOURCE_STAGE))))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(Usd.Stage.Open(str(SOURCE_STAGE))))
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetFramesPerSecond(FPS)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(end_frame)
    print(f"[DEMO stage] layers={len(stage.GetLayerStack())} up={UsdGeom.GetStageUpAxis(stage)} frames=0..{end_frame} build_frames={build_frames}", flush=True)

    author(stage, end_frame=end_frame, build_frames=build_frames, started=started)

    stage.GetRootLayer().Save()
    print(f"[DEMO done] out={OUT_STAGE} bytes={OUT_STAGE.stat().st_size:,} frames={end_frame} seconds={end_frame / FPS:.3f} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    # inside Isaac Sim the written file replaces the open stage, so running this from the Script Editor shows the result
    try:
        import omni.usd  # present only inside Kit
    except ImportError:
        return
    omni.usd.get_context().open_stage(str(OUT_STAGE))
    print(f"[DEMO kit] opened {OUT_STAGE}; set the viewport camera to /DemoCamera and press Play", flush=True)


if __name__ == "__main__":
    main()

