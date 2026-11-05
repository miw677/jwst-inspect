"""Look-dev: frame a candidate the way a reviewer looks at it and judge what its pixels show.

A candidate can pass every structural check and still render wrong: an optical face hidden behind its own substrate,
a blanket tinted a colour no photograph shows, a frame with nothing in it, two surfaces fighting for the same depth.
These functions author the close-up cameras and the neutral reference plate a look-dev render needs, and turn the
rendered buffers into measured verdicts, so no long run starts on a scene whose pictures nobody has checked.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from scipy import ndimage

from dtlib import glare
from programs import semantics

NOT_SUBJECT = ("BACKGROUND", "UNLABELLED")
REC709_LUMA = np.array([0.2126, 0.7152, 0.0722])


def sun_direction(spec: dict) -> np.ndarray:
    """Unit vector from the scene toward a preset's sun, in the presets file's azimuth and elevation convention."""
    azimuth, elevation = np.radians(float(spec["sun_azimuth_deg"])), np.radians(float(spec["sun_elevation_deg"]))
    return np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])


def direction(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Unit vector at an azimuth from +X toward +Y and an elevation above the XY plane."""
    azimuth, elevation = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])


def class_bounds(stage_path: Path, classes: list[str], *, label_attribute: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """World-space axis-aligned bounds of every active mesh carrying each named class."""
    stage = Usd.Stage.Open(str(stage_path))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    wanted = set(classes)
    boxes: dict[str, list[np.ndarray]] = {name: [] for name in classes}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        label = semantics.read_label(prim, label_attribute=label_attribute)
        if label not in wanted:
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if not box.IsEmpty():
            boxes[label].append(np.array([list(box.GetMin()), list(box.GetMax())], dtype=np.float64))
    missing = [name for name, found in boxes.items() if not found]
    if missing:
        raise ValueError(f"{stage_path.name} carries no active mesh labelled {missing}; a close-up cannot frame an absent component")
    return {name: (np.min([b[0] for b in found], axis=0), np.max([b[1] for b in found], axis=0)) for name, found in boxes.items()}


def closeup_views(bounds: dict[str, tuple[np.ndarray, np.ndarray]], specs: list[dict], *, aperture_mm: float) -> list[dict]:
    """One camera per close-up spec, placed along the spec's direction from its class's bounds centre and aimed at that centre, each optionally shifted by a world offset in metres."""
    views = []
    for spec in specs:
        low, high = bounds[spec["class"]]
        centre = 0.5 * (low + high)
        half_diagonal = 0.5 * float(np.linalg.norm(high - low))
        look = direction(float(spec["azimuth_deg"]), float(spec["elevation_deg"]))
        # an enclosed subject (a mirror at the foot of its barrel) needs the camera and aim moved off the axis its own baffles block
        position = centre + look * half_diagonal * float(spec["distance_factor"]) + np.asarray(spec.get("position_offset_m", [0.0, 0.0, 0.0]), dtype=np.float64)
        target = centre + np.asarray(spec.get("look_offset_m", [0.0, 0.0, 0.0]), dtype=np.float64)
        sight = target - position
        sight = sight / np.linalg.norm(sight)
        up = [0.0, 0.0, 1.0] if abs(sight[2]) < 0.99 else [1.0, 0.0, 0.0]
        view = {
            "name": spec["name"], "position": position.tolist(), "look_at": target.tolist(), "up": up,
            "focal_length_mm": float(spec["focal_length_mm"]), "horizontal_aperture_mm": aperture_mm, "tag": "closeup",
        }
        # a detail view framing one component on purpose declares it; every other close-up keeps the run's class floor
        if "require_semantic_classes" in spec:
            view["require_semantic_classes"] = int(spec["require_semantic_classes"])
        views.append(view)
    return views


def plate_position(sun: np.ndarray, *, centre: np.ndarray, envelope_radius_m: float, standoff_m: float, size_m: float) -> np.ndarray:
    """A point sunward of the target and offset sideways past its envelope, so the plate neither shadows nor is shadowed by it."""
    lateral = np.cross(sun, [0.0, 0.0, 1.0])
    if np.linalg.norm(lateral) < 1e-6:
        lateral = np.cross(sun, [1.0, 0.0, 0.0])
    lateral = lateral / np.linalg.norm(lateral)
    return centre + sun * standoff_m + lateral * (envelope_radius_m + size_m)


def author_plate(path: Path, *, sun: np.ndarray, position: np.ndarray, size_m: float, reflectance: float, label: str, prim_path: str = "/World/LookdevPlate", label_attribute: str = semantics.LABEL_ATTRIBUTE, label_instance: str = semantics.LABEL_INSTANCE, group2_attribute: str = semantics.GROUP2_ATTRIBUTE) -> Path:
    """Write a layer holding one diffuse grey square facing the sun, labelled with its own class so its pixels are found by label."""
    layer = Sdf.Layer.CreateNew(str(path)) if not path.exists() else Sdf.Layer.FindOrOpen(str(path))
    layer.Clear()
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    normal = sun / np.linalg.norm(sun)
    axis_u = np.cross(normal, [0.0, 0.0, 1.0])
    if np.linalg.norm(axis_u) < 1e-6:
        axis_u = np.cross(normal, [1.0, 0.0, 0.0])
    axis_u = axis_u / np.linalg.norm(axis_u)
    axis_v = np.cross(normal, axis_u)
    half = 0.5 * size_m
    corners = [position + half * (su * axis_u + sv * axis_v) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, c)) for c in corners])
    # counter-clockwise seen from the sun, so the face normal points at it
    order = [0, 1, 2, 3] if np.dot(np.cross(corners[1] - corners[0], corners[2] - corners[0]), normal) > 0 else [0, 3, 2, 1]
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr(order)
    mesh.CreateNormalsAttr([Gf.Vec3f(*map(float, normal))] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateDoubleSidedAttr(False)
    material = UsdShade.Material.Define(stage, f"{prim_path}/Looks/NeutralGrey")
    shader = UsdShade.Shader.Define(stage, f"{prim_path}/Looks/NeutralGrey/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(reflectance, reflectance, reflectance))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    semantics.author_labels(mesh.GetPrim(), label, label_attribute=label_attribute, label_instance=label_instance, group2_attribute=group2_attribute)
    layer.Save()
    return path


def plate_view(name: str, *, position: np.ndarray, sun: np.ndarray, distance_m: float, focal_length_mm: float, aperture_mm: float, exposure_time_s: float | None) -> dict:
    """A camera on the sun side of the plate looking straight at it, framed so the plate fills the image, at its own fixed exposure.

    The plate faces the sun in every preset, so its irradiance is the same whatever the preset's metered exposure; a
    backlit preset meters long on a shadowed target and would clip a plate taken at that exposure. A plate that is
    itself the metering view takes no fixed exposure, so it renders at the time its ladder chose.
    """
    eye = position + sun / np.linalg.norm(sun) * distance_m
    up = [0.0, 0.0, 1.0] if abs(sun[2]) < 0.99 else [1.0, 0.0, 0.0]
    view = {"name": name, "position": eye.tolist(), "look_at": position.tolist(), "up": up, "focal_length_mm": focal_length_mm, "horizontal_aperture_mm": aperture_mm, "tag": "plate", "require_semantic_classes": 1}
    if exposure_time_s is not None:
        view["exposure_time_s"] = exposure_time_s
    return view


def load_linear(render_dir: Path, view: str) -> np.ndarray:
    """A render's RGB as linear light in [0, 1]."""
    return glare.srgb_to_linear(np.load(render_dir / f"{view}__rgb.npy")[..., :3].astype(np.float64) / 255.0)


def exposure_time_s(render_dir: Path, view: str) -> float:
    """The exposure a view was taken at, read from its sidecar, so values from views at different exposures compare as radiance."""
    return float(json.loads((render_dir / f"{view}.sidecar.json").read_text(encoding="utf-8"))["exposure"]["exposure_time_s"])


def px_per_metre(render_dir: Path, view: str, mask: np.ndarray) -> float:
    """Pixels one metre spans at the median camera distance of a mask's pixels, from the view's sidecar intrinsics and its distance buffer; NaN without a distance buffer."""
    distances = render_dir / f"{view}__distance_to_camera.npy"
    if not distances.is_file() or not mask.any():
        return float("nan")
    sidecar = json.loads((render_dir / f"{view}.sidecar.json").read_text(encoding="utf-8"))
    depth = np.load(distances).squeeze()[mask]
    depth = depth[np.isfinite(depth) & (depth > 0)]
    if not depth.size:
        return float("nan")
    focal_px = float(sidecar["focal_length_mm"]) / float(sidecar["horizontal_aperture_mm"]) * float(sidecar["width"])
    return focal_px / float(np.median(depth))


def photo_feature_px(path: Path, feature_photo_px: float, *, max_edge_px: int) -> float:
    """The span of a feature measured at a photograph's full size, at the reduced size the colour check samples that photograph."""
    with Image.open(path) as image:
        width, height = image.size
    return float(feature_photo_px) * min(1.0, max_edge_px / width, max_edge_px / height)


def class_name(entry: Any) -> str:
    """The class of one semantic idToLabels entry, which is either the class string or a mapping carrying it."""
    if isinstance(entry, dict):
        if "class" not in entry:
            raise KeyError(f"idToLabels entry {entry!r} carries no 'class'")
        return str(entry["class"])
    return str(entry)


def class_masks(render_dir: Path, view: str) -> dict[str, np.ndarray]:
    """Boolean mask per semantic class of one render, named by class because ids differ between launches."""
    ids = np.load(render_dir / f"{view}__semantic_segmentation.npy")
    table = json.loads((render_dir / f"{view}.labels.json").read_text(encoding="utf-8"))["annotators"]["semantic_segmentation"]["idToLabels"]
    masks: dict[str, np.ndarray] = {}
    for key, entry in table.items():
        name = class_name(entry)
        if name in NOT_SUBJECT:
            continue
        masks[name] = masks.get(name, np.zeros(ids.shape, dtype=bool)) | (ids == int(key))
    return masks


def instance_masks(render_dir: Path, view: str) -> dict[str, np.ndarray]:
    """Boolean mask per prim path of one render, from the instance buffer."""
    ids = np.load(render_dir / f"{view}__instance_segmentation.npy")
    table = json.loads((render_dir / f"{view}.labels.json").read_text(encoding="utf-8"))["annotators"]["instance_segmentation"]["idToLabels"]
    return {str(path): ids == int(key) for key, path in table.items() if str(path) not in NOT_SUBJECT}


def robust_colour(pixels: np.ndarray, *, dark: float, clip: float) -> tuple[np.ndarray, int]:
    """Per-channel median of linear pixels, excluding the near-black and the clipped, with the count that survived."""
    if pixels.size == 0:
        return np.full(3, np.nan), 0
    keep = (pixels.max(axis=1) > dark) & (pixels.max(axis=1) < clip)
    kept = pixels[keep]
    return (np.median(kept, axis=0) if len(kept) else np.full(3, np.nan)), int(len(kept))


def hue_saturation(rgb: np.ndarray) -> tuple[float, float]:
    """Hue in degrees and HSV saturation of a linear colour, measured on its chromaticity so brightness does not enter."""
    rgb = np.asarray(rgb, dtype=np.float64)
    top, bottom = float(rgb.max()), float(rgb.min())
    if not np.isfinite(top) or top <= 0.0:
        return float("nan"), float("nan")
    saturation = (top - bottom) / top
    if top == bottom:
        return 0.0, 0.0
    r, g, b = rgb / top
    span = 1.0 - bottom / top
    if top == rgb[0]:
        hue = ((g - b) / span) % 6.0
    elif top == rgb[1]:
        hue = (b - r) / span + 2.0
    else:
        hue = (r - g) / span + 4.0
    return float(60.0 * hue % 360.0), float(saturation)


def angular(a: float, b: float) -> float:
    """Shortest distance between two hues in degrees."""
    return float(abs((a - b + 180.0) % 360.0 - 180.0))


@dataclass(frozen=True)
class ColourLimits:
    """Pixel filters and the tolerances a rendered component colour must hold against its photograph.

    Colours are compared on a reflectance scale: a render balanced against the plate times the plate's reflectance, a
    photograph balanced against its white crop times the white surface's reflectance. A colour is chromatic only when
    its saturation and its absolute chroma (max minus min channel on that scale) both clear their floors, because the
    saturation of a dark surface under coloured room light is large and meaningless.
    """

    dark: float
    clip: float
    min_pixels: int
    chroma_min: float
    chroma_abs_min: float
    hue_tolerance_deg: float
    saturation_tolerance: float
    white_reflectance: float
    saturation_relative_tolerance: float = 0.0


def chromatic(rgb: np.ndarray, saturation: float, *, limits: ColourLimits) -> bool:
    """Whether a photograph crop's reflectance-scale colour carries a hue worth comparing: saturated and bright enough that room light did not tint it."""
    return bool(np.isfinite(saturation) and saturation >= limits.chroma_min and float(np.max(rgb) - np.min(rgb)) >= limits.chroma_abs_min)


def render_chromatic(saturation: float, *, limits: ColourLimits) -> bool:
    """Whether a plate-balanced render colour carries a hue: the plate divides the light out exactly, so saturation alone decides, however dark a specular surface in space reads."""
    return bool(np.isfinite(saturation) and saturation >= limits.chroma_min)


def plate_colour(render_dir: Path, view: str, *, label: str, limits: ColourLimits) -> dict:
    """The plate's linear colour and how much of it clipped, read from its own labelled pixels."""
    masks = class_masks(render_dir, view)
    if label not in masks or not masks[label].any():
        raise ValueError(f"plate view {view} in {render_dir} shows no {label} pixels; the plate is missing from the frame")
    pixels = load_linear(render_dir, view)[masks[label]]
    clipped = float((pixels.max(axis=1) >= limits.clip).mean())
    colour, kept = robust_colour(pixels, dark=limits.dark, clip=limits.clip)
    if kept < limits.min_pixels:
        raise ValueError(f"plate view {view} in {render_dir} kept {kept} of {len(pixels)} plate pixels between the dark and clip limits, fewer than {limits.min_pixels}; it cannot balance anything")
    exposure = exposure_time_s(render_dir, view)
    # radiance-proportional: linear value per second of exposure, so the plate balances views taken at another exposure
    return {"view": view, "rgb": (colour / exposure).tolist(), "exposure_time_s": exposure, "pixels": int(masks[label].sum()), "kept": kept, "clipped_fraction": clipped, "luma": float(colour @ REC709_LUMA)}


def class_colour_table(render_dir: Path, views: list[str], *, plate_rgb: np.ndarray, plate_reflectance: float, limits: ColourLimits, skip: tuple[str, ...] = ()) -> list[dict]:
    """Per view and class, the median colour per second of exposure balanced against the plate lit by the same sun, with its hue, saturation, chroma and reflectance."""
    rows = []
    plate_rgb = np.asarray(plate_rgb, dtype=np.float64)
    for view in views:
        image = load_linear(render_dir, view)
        exposure = exposure_time_s(render_dir, view)
        for name, mask in class_masks(render_dir, view).items():
            if name in skip:
                continue
            colour, kept = robust_colour(image[mask], dark=limits.dark, clip=limits.clip)
            if kept < limits.min_pixels:
                continue
            balanced = colour / exposure / plate_rgb * plate_reflectance
            hue, saturation = hue_saturation(balanced)
            rows.append({
                "view": view, "class": name, "pixels": int(mask.sum()), "kept": kept, "r": float(balanced[0]), "g": float(balanced[1]), "b": float(balanced[2]),
                "hue_deg": hue, "saturation": saturation, "chroma": float(balanced.max() - balanced.min()), "reflectance": float(balanced @ REC709_LUMA),
            })
    return rows


def prim_families(stage_path: Path) -> dict[str, str]:
    """Each mesh's and face subset's bound material leaf name, the appearance family a colour is specified and checked per; the instance buffer names subsets on their own."""
    stage = Usd.Stage.Open(str(stage_path))
    families = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset):
            material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            if material:
                families[str(prim.GetPath())] = material.GetPath().name
    return families


def family_masks(render_dir: Path, view: str, prim_family: dict[str, str]) -> dict[str, np.ndarray]:
    """Boolean mask per bound material family of one render, through the instance buffer's prim paths."""
    masks: dict[str, np.ndarray] = {}
    for path, mask in instance_masks(render_dir, view).items():
        family = prim_family.get(path)
        if family is not None:
            masks[family] = masks.get(family, np.zeros(mask.shape, dtype=bool)) | mask
    return masks


def family_colour_table(render_dir: Path, views: list[str], *, prim_family: dict[str, str], plate_rgb: np.ndarray, plate_reflectance: float, limits: ColourLimits) -> list[dict]:
    """Per view and material family, the median colour per second of exposure balanced against the plate, with its hue, saturation, chroma and reflectance."""
    rows = []
    plate_rgb = np.asarray(plate_rgb, dtype=np.float64)
    for view in views:
        image = load_linear(render_dir, view)
        exposure = exposure_time_s(render_dir, view)
        for family, mask in family_masks(render_dir, view, prim_family).items():
            colour, kept = robust_colour(image[mask], dark=limits.dark, clip=limits.clip)
            if kept < limits.min_pixels:
                continue
            balanced = colour / exposure / plate_rgb * plate_reflectance
            hue, saturation = hue_saturation(balanced)
            rows.append({
                "view": view, "family": family, "pixels": int(mask.sum()), "kept": kept, "r": float(balanced[0]), "g": float(balanced[1]), "b": float(balanced[2]),
                "hue_deg": hue, "saturation": saturation, "chroma": float(balanced.max() - balanced.min()), "reflectance": float(balanced @ REC709_LUMA),
                "px_per_m": px_per_metre(render_dir, view, mask),
            })
    return rows


def _photo_cropper(path: Path, max_edge_px: int):
    """A function returning the linear pixels of a fractional box of the photograph, reduced to max_edge_px."""
    image = Image.open(path).convert("RGB")
    image.thumbnail((max_edge_px, max_edge_px))
    pixels = glare.srgb_to_linear(np.asarray(image, dtype=np.float64) / 255.0)
    height, width = pixels.shape[:2]

    def crop(fractions: list[float]) -> np.ndarray:
        x0, y0, x1, y1 = fractions
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError(f"crop {fractions} on {path.name} is not a box inside the unit square")
        return pixels[int(y0 * height):int(np.ceil(y1 * height)), int(x0 * width):int(np.ceil(x1 * width))].reshape(-1, 3)

    return crop


def photo_floor(path: Path, boxes: list[list[float]], *, white_box: list[float], percentile: float, max_edge_px: int, limits: ColourLimits) -> dict:
    """The lower percentile of a black surface's white-balanced luminance over its crops, with the median beside it.

    A glossy black face in a lit room mirrors the room in places and darker surroundings in others; where it mirrors
    the dark, only its diffuse reflectance is left, so the lower percentile estimates that and the median carries the
    room's reflection on top. No dark cut is applied, because the dark pixels are the measurement.
    """
    crop = _photo_cropper(path, max_edge_px)
    white, white_kept = robust_colour(crop(white_box), dark=limits.dark, clip=limits.clip)
    if white_kept < limits.min_pixels:
        raise ValueError(f"white crop {white_box} on {path.name} kept {white_kept} pixels, fewer than {limits.min_pixels}")
    pixels = np.concatenate([crop(box) for box in boxes])
    if len(pixels) < limits.min_pixels:
        raise ValueError(f"floor crops {boxes} on {path.name} hold {len(pixels)} pixels, fewer than {limits.min_pixels}")
    luminance = (pixels / white * limits.white_reflectance) @ REC709_LUMA
    return {"floor": float(np.percentile(luminance, percentile)), "median": float(np.median(luminance)), "pixels": int(len(pixels)), "clipped_fraction": float((pixels.max(axis=1) >= limits.clip).mean()), "white_rgb": np.asarray(white).tolist()}


def author_cleanroom(path: Path, *, radiance: float, prim_path: str = "/World/LookdevCleanroom") -> Path:
    """Write a layer holding one uniform white dome: the even, neutral surround of a clean room in place of the sun and black sky."""
    layer = Sdf.Layer.CreateNew(str(path)) if not path.exists() else Sdf.Layer.FindOrOpen(str(path))
    layer.Clear()
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    dome = UsdLux.DomeLight.Define(stage, prim_path)
    dome.CreateIntensityAttr(float(radiance))
    dome.CreateExposureAttr(0.0)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    dome.CreateEnableColorTemperatureAttr(False)
    dome.CreateDiffuseAttr(1.0)
    dome.CreateSpecularAttr(1.0)
    layer.Save()
    return path


def scene_lights(stage: Usd.Stage, root: str) -> list[str]:
    """Every light prim under root, the lights a review scene switches off to replace them."""
    prim = stage.GetPrimAtPath(root)
    if not prim or not prim.IsValid():
        raise ValueError(f"no prim at {root} to collect lights under")
    return [str(p.GetPath()) for p in Usd.PrimRange(prim) if p.HasAPI(UsdLux.LightAPI)]


def srgb_encode(linear: float) -> float:
    """sRGB transfer (IEC 61966-2-1) of one linear value in [0, 1], the display value a linear target reads as."""
    value = float(np.clip(linear, 0.0, 1.0))
    return 12.92 * value if value <= 0.0031308 else 1.055 * value ** (1.0 / 2.4) - 0.055


def photo_colour(path: Path, box: list[float], *, white_box: list[float] | None, max_edge_px: int, limits: ColourLimits) -> dict:
    """A photograph crop's median linear colour, white-balanced against a neutral crop of the same photograph when one is given."""
    crop = _photo_cropper(path, max_edge_px)
    colour, kept = robust_colour(crop(box), dark=limits.dark, clip=limits.clip)
    white = np.ones(3)
    white_kept = 0
    if white_box is not None:
        white, white_kept = robust_colour(crop(white_box), dark=limits.dark, clip=limits.clip)
        if white_kept < limits.min_pixels:
            raise ValueError(f"white crop {white_box} on {path.name} kept {white_kept} pixels, fewer than {limits.min_pixels}")
    if kept < limits.min_pixels:
        raise ValueError(f"crop {box} on {path.name} kept {kept} pixels, fewer than {limits.min_pixels}")
    balanced = colour / white * (limits.white_reflectance if white_box is not None else 1.0)
    hue, saturation = hue_saturation(balanced)
    return {"rgb": balanced.tolist(), "hue_deg": hue, "saturation": saturation, "chroma": float(balanced.max() - balanced.min()), "kept": kept, "white_kept": white_kept, "white_rgb": np.asarray(white).tolist()}


def colour_verdict(render_rgb: np.ndarray, photo_rgb: np.ndarray, *, limits: ColourLimits) -> tuple[str, str]:
    """Whether a rendered reflectance-scale colour agrees with a photograph's: both neutral, or the same hue at a comparable saturation."""
    (render_hue, render_sat), (photo_hue, photo_sat) = hue_saturation(render_rgb), hue_saturation(photo_rgb)
    if not (np.isfinite(render_sat) and np.isfinite(photo_sat)):
        return "unmeasured", "a colour could not be measured"
    render_is, photo_is = render_chromatic(render_sat, limits=limits), chromatic(photo_rgb, photo_sat, limits=limits)
    gap = abs(render_sat - photo_sat)
    # a camera's processing inflates strong saturations, so the allowance grows with the photograph's own
    allowed = max(limits.saturation_tolerance, limits.saturation_relative_tolerance * photo_sat)
    distance = angular(render_hue, photo_hue) if np.isfinite(render_hue) and np.isfinite(photo_hue) else float("inf")
    if not render_is and not photo_is:
        return "consistent", "both neutral"
    if render_is != photo_is and gap <= allowed and distance <= limits.hue_tolerance_deg:
        return "consistent", f"hue within {distance:.0f} deg and saturation within {gap:.3f}, though one side is too dim to count as chromatic alone"
    if render_is and not photo_is:
        return "inconsistent", f"the render carries hue {render_hue:.0f} deg at saturation {render_sat:.3f} where the photograph is neutral"
    if photo_is and not render_is:
        return "inconsistent", f"the render is neutral where the photograph carries hue {photo_hue:.0f} deg at saturation {photo_sat:.3f}"
    if gap > allowed:
        return "inconsistent", f"saturation {render_sat:.3f} against the photograph's {photo_sat:.3f}, beyond the {allowed:.3f} allowed"
    if distance > limits.hue_tolerance_deg:
        return "inconsistent", f"hue {render_hue:.0f} deg against the photograph's {photo_hue:.0f} deg"
    return "consistent", f"hue within {distance:.0f} deg and saturation within {gap:.3f}"


def review_standing(summary_path: Path, gate_interface: Path, *, generated: set[str], approved_run: str) -> dict:
    """Whether a look-dev review stands for a release gate's candidate: every criterion green, every installed upstream layer byte-identical to the gate's copy, and the owner's approval naming this run."""
    import hashlib

    def digest(path: Path) -> str | None:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None

    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    rows = []
    for layer in summary.get("candidate_layers", []):
        source = Path(layer)
        if source.name in generated:
            continue
        reviewed, gated = digest(source), digest(Path(gate_interface) / source.name)
        rows.append({"layer": source.name, "reviewed_sha256": reviewed, "gate_sha256": gated, "identical": reviewed is not None and reviewed == gated})
    failed = [row["id"] for row in summary.get("acceptance", []) if not row.get("passed")]
    green = bool(summary.get("green")) and not failed
    matched = bool(rows) and all(row["identical"] for row in rows)
    approved = bool(approved_run) and approved_run == summary.get("run_id")
    shares = [float(row["share"]) for row in summary.get("optical_visibility", [])]
    return {
        "run_id": summary.get("run_id"), "green": green, "failed_criteria": failed, "layers": rows, "layers_matched": matched, "approved_run": approved_run, "approved": approved,
        "optical_min_share": min(shares) if shares else None, "stands": green and matched and approved,
    }


def aggregate_colour(rows: list[dict]) -> tuple[float, float, np.ndarray]:
    """The kept-pixel-weighted mean of balanced colours across views, with its hue and saturation."""
    weights = np.array([row["kept"] for row in rows], dtype=np.float64)
    colours = np.array([[row["r"], row["g"], row["b"]] for row in rows], dtype=np.float64)
    mean = (colours * weights[:, None]).sum(axis=0) / weights.sum()
    hue, saturation = hue_saturation(mean)
    return hue, saturation, mean


def optical_visibility(render_dir: Path, rules: list[dict]) -> list[dict]:
    """For each declared view, the optical class's share of its own and its rivals' pixels, and whether it is the frame's dominant class."""
    rows = []
    for rule in rules:
        masks = class_masks(render_dir, rule["view"])
        counts = {name: int(mask.sum()) for name, mask in masks.items()}
        optical = counts.get(rule["class"], 0)
        rivals = sum(counts.get(name, 0) for name in rule.get("rivals", []))
        share = optical / (optical + rivals) if optical + rivals else 0.0
        dominant = max(counts, key=counts.get) if counts else "none"
        rows.append({
            "view": rule["view"], "class": rule["class"], "pixels": optical, "rival_pixels": rivals, "share": share, "min_share": float(rule["min_share"]),
            "dominant_class": dominant, "require_dominant": bool(rule.get("dominant", False)),
            "passed": share >= float(rule["min_share"]) and (dominant == rule["class"] or not rule.get("dominant", False)),
        })
    return rows


def blank_frames(render_dir: Path, views: list[str], *, min_subject_fraction: float, min_p99_luma: float) -> list[dict]:
    """Per view, the fraction of pixels on labelled geometry and the 99th-percentile luma, failing a frame with nothing visible in it."""
    rows = []
    for view in views:
        masks = class_masks(render_dir, view)
        subject = np.zeros_like(next(iter(masks.values()))) if masks else None
        for mask in masks.values():
            subject |= mask
        fraction = float(subject.mean()) if subject is not None else 0.0
        luma = load_linear(render_dir, view) @ REC709_LUMA
        p99 = float(np.percentile(luma[subject], 99)) if subject is not None and subject.any() else 0.0
        rows.append({"view": view, "subject_fraction": fraction, "p99_luma": p99, "passed": fraction >= min_subject_fraction and p99 >= min_p99_luma})
    return rows


def zfight(render_dir: Path, view: str, pairs: list[tuple[str, str]], *, island_px: int, min_pixels: int) -> list[dict]:
    """For each coincident prim pair both visible in a view, the fraction of their pixels lying in islands smaller than island_px.

    A recessed or separated pair shows the far member only as continuous slivers at the silhouette; two surfaces at one
    depth trade pixels in speckle, which is many small islands of each inside the other.
    """
    masks = instance_masks(render_dir, view)
    rows = []
    for a, b in pairs:
        mask_a, mask_b = masks.get(a), masks.get(b)
        if mask_a is None or mask_b is None or mask_a.sum() < min_pixels or mask_b.sum() < min_pixels:
            continue
        island = 0
        for mask in (mask_a, mask_b):
            labelled, count = ndimage.label(mask)
            if count:
                sizes = np.bincount(labelled.ravel())[1:]
                island += int(sizes[sizes < island_px].sum())
        union = int((mask_a | mask_b).sum())
        rows.append({"view": view, "a": a, "b": b, "pixels_a": int(mask_a.sum()), "pixels_b": int(mask_b.sum()), "island_fraction": island / union})
    return rows


def crop_proof(photos_dir: Path, crops: list[dict], *, max_edge_px: int) -> list[tuple[str, np.ndarray]]:
    """Each cited photograph reduced for display, with its component and white crops outlined, so the boxes can be seen to hold what they claim."""
    by_photo: dict[str, list[dict]] = {}
    for entry in crops:
        by_photo.setdefault(entry["photo"], []).append(entry)
    tiles = []
    for photo, entries in by_photo.items():
        image = Image.open(photos_dir / photo).convert("RGB")
        image.thumbnail((max_edge_px, max_edge_px))
        canvas = np.asarray(image).copy()
        height, width = canvas.shape[:2]
        for entry in entries:
            for key, colour in (("box", (118, 185, 0)), ("white_box", (255, 255, 255))):
                if not entry.get(key):
                    continue
                x0, y0, x1, y1 = entry[key]
                c0, r0, c1, r1 = int(x0 * width), int(y0 * height), min(int(x1 * width), width - 1), min(int(y1 * height), height - 1)
                for thick in range(3):
                    canvas[max(r0 - thick, 0), c0:c1 + 1] = colour
                    canvas[min(r1 + thick, height - 1), c0:c1 + 1] = colour
                    canvas[r0:r1 + 1, max(c0 - thick, 0)] = colour
                    canvas[r0:r1 + 1, min(c1 + thick, width - 1)] = colour
        tiles.append((f"{photo}: {', '.join(e['id'] for e in entries)}", canvas))
    return tiles


def spec_rows(spec: Any) -> list[dict]:
    """Normalise a look-dev list entry that may be a mapping of name to fields into a list of dicts carrying the name."""
    if isinstance(spec, dict):
        return [{"name": name, **fields} for name, fields in spec.items()]
    return list(spec)
