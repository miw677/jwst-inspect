"""Author a side-by-side comparison stage: any number of telescope scenes in one stage, left to right, each labelled, framed and digested.

Runs on the host with usd-core alone. Each subject is referenced under its own labelled scope, converted to Z-up metres
from whatever frame its stage declares, centred on its own bounds and placed beside the previous one with a clear gap.
A camera frames each subject and one frames them all. The optional calibrated environment is sublayered so the set
renders under measured lighting. The sidecar records every subject by path, root-layer sha256 and the digest of its
whole layer closure, so the authored stage is reproducible from the sidecar alone. Nothing under the input paths is
modified. With --relative, subjects are referenced by paths relative to the output, so a published copy relocates.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom

SCHEMA = "side-by-side-stage-v2"


def sha256_file(path: Path) -> str:
    """sha256 of one file, streamed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def closure_digest(stage: Usd.Stage) -> tuple[str, int]:
    """sha256 over the sorted (layer path, layer sha256) pairs of every file-backed layer the stage uses, and the layer count."""
    rows = []
    for layer in stage.GetUsedLayers():
        if layer.anonymous or not layer.realPath:
            continue
        rows.append(f"{layer.realPath}\t{sha256_file(Path(layer.realPath))}")
    return hashlib.sha256("\n".join(sorted(rows)).encode("utf-8")).hexdigest(), len(rows)


def up_rotation(up_axis: str) -> tuple[float, float, float]:
    """The XYZ Euler rotation in degrees that turns a stage authored with this up axis to Z-up."""
    if up_axis == UsdGeom.Tokens.z:
        return (0.0, 0.0, 0.0)
    if up_axis == UsdGeom.Tokens.y:
        return (90.0, 0.0, 0.0)
    raise ValueError(f"unsupported up axis {up_axis!r}")


def frame_matrix(frame_xyz_deg: tuple[float, float, float]) -> Gf.Matrix4d:
    """The row-vector matrix of a rotateXYZ op with these angles: about X, then Y, then Z."""
    axes = (Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
    matrix = Gf.Matrix4d(1.0)
    for axis, angle in zip(axes, frame_xyz_deg, strict=True):
        matrix = matrix * Gf.Matrix4d().SetRotate(Gf.Rotation(axis, float(angle)))
    return matrix


def measure(stage_path: Path, frame_xyz_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict:
    """Bounds of a subject in Z-up metres, after its own up axis and units are converted and the given frame rotation is applied, with its identity."""
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise ValueError(f"stage failed to open: {stage_path}")
    root = stage.GetDefaultPrim() if stage.GetDefaultPrim() else stage.GetPseudoRoot()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(root).ComputeAlignedRange()
    if box.IsEmpty():
        raise ValueError(f"stage has no renderable bounds: {stage_path}")
    up_axis = UsdGeom.GetStageUpAxis(stage)
    metres = UsdGeom.GetStageMetersPerUnit(stage)
    rotation = up_rotation(up_axis)
    matrix = Gf.Matrix4d().SetScale(Gf.Vec3d(metres, metres, metres)) * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), rotation[0])) * frame_matrix(frame_xyz_deg)
    corners = [matrix.Transform(Gf.Vec3d(x, y, z)) for x in (box.GetMin()[0], box.GetMax()[0]) for y in (box.GetMin()[1], box.GetMax()[1]) for z in (box.GetMin()[2], box.GetMax()[2])]
    low = [min(c[i] for c in corners) for i in range(3)]
    high = [max(c[i] for c in corners) for i in range(3)]
    digest, layers = closure_digest(stage)
    return {
        "path": str(stage_path), "default_prim": root.GetPath().pathString, "up_axis": str(up_axis), "meters_per_unit": metres,
        "rotation_xyz_deg": list(rotation), "frame_xyz_deg": [float(v) for v in frame_xyz_deg], "min_m": low, "max_m": high, "extent_m": [h - lo for h, lo in zip(high, low, strict=True)],
        "sha256": sha256_file(stage_path), "closure_sha256": digest, "closure_layers": layers,
    }


def frame_camera(stage: Usd.Stage, path: str, centre: list[float], extent: list[float], *, fov_deg: float, margin: float) -> dict:
    """A camera on the -X side at the elevation that fits the given bounds in its horizontal field of view with a margin."""
    radius = 0.5 * math.sqrt(sum(e * e for e in extent))
    distance = margin * radius / math.tan(math.radians(fov_deg) / 2)
    eye = Gf.Vec3d(centre[0] - distance * math.cos(math.radians(20)), centre[1], centre[2] + distance * math.sin(math.radians(20)))
    target = Gf.Vec3d(*centre)
    camera = UsdGeom.Camera.Define(stage, path)
    aperture = 20.955
    camera.CreateHorizontalApertureAttr(aperture)
    camera.CreateFocalLengthAttr(aperture / (2 * math.tan(math.radians(fov_deg) / 2)))
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, float(distance + 4 * radius)))
    look = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse()
    camera.AddTransformOp().Set(look)
    return {"prim": path, "eye_m": list(eye), "target_m": list(target), "distance_m": distance, "fov_deg": fov_deg}


def author(subjects: list[tuple[str, str, Path]], out: Path, *, environment: Path | None, gap_m: float, relative: bool, fov_deg: float, margin: float, frames: dict[str, tuple[float, float, float]] | None = None) -> dict:
    """Write the comparison stage and return the record the sidecar carries."""
    frames = frames or {}
    boxes = [measure(path, frames.get(name, (0.0, 0.0, 0.0))) for name, _, path in subjects]
    for (name, _, path), box in zip(subjects, boxes, strict=True):
        print(f"[MEASURE] subject={name} source={path.name} up={box['up_axis']} mpu={box['meters_per_unit']} frame_xyz_deg={box['frame_xyz_deg']} extent_m={[round(v, 2) for v in box['extent_m']]} closure_layers={box['closure_layers']}", flush=True)
    widths = [box["extent_m"][1] for box in boxes]
    total = sum(widths) + gap_m * (len(subjects) - 1)
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    placed = []
    cursor = -total / 2
    for index, ((name, label, source), box) in enumerate(zip(subjects, boxes, strict=True)):
        y = cursor + widths[index] / 2
        cursor += widths[index] + gap_m
        holder = UsdGeom.Xform.Define(stage, f"/World/{name}")
        holder.AddTranslateOp().Set(Gf.Vec3d(0.0, y, 0.0))
        holder.GetPrim().SetDisplayName(label)
        centred = UsdGeom.Xform.Define(stage, f"/World/{name}/Centered")
        centre = [(box["min_m"][i] + box["max_m"][i]) / 2 for i in range(3)]
        centred.AddTranslateOp().Set(Gf.Vec3d(-centre[0], -centre[1], -box["min_m"][2]))
        converted = UsdGeom.Xform.Define(stage, f"/World/{name}/Centered/Converted")
        if any(box["frame_xyz_deg"]):
            # first in the op order, so it turns the subject after its own up axis and units are converted
            converted.AddRotateXYZOp(opSuffix="frame").Set(Gf.Vec3f(*box["frame_xyz_deg"]))
        converted.AddScaleOp().Set(Gf.Vec3f(*(float(box["meters_per_unit"]),) * 3))
        converted.AddRotateXYZOp().Set(Gf.Vec3f(*box["rotation_xyz_deg"]))
        asset = os.path.relpath(source, out.parent) if relative else str(source)
        scene = stage.DefinePrim(f"/World/{name}/Centered/Converted/Scene")
        scene.GetReferences().AddReference(asset)
        prim = holder.GetPrim()
        for key, value in (("comparison:label", label), ("comparison:sourcePath", asset), ("comparison:sourceSha256", box["sha256"]), ("comparison:closureSha256", box["closure_sha256"])):
            prim.CreateAttribute(key, Sdf.ValueTypeNames.String).Set(value)
        prim.CreateAttribute("comparison:order", Sdf.ValueTypeNames.Int).Set(index)
        camera = frame_camera(stage, f"/World/Cameras/{name}", [0.0, y, box["extent_m"][2] / 2], box["extent_m"], fov_deg=fov_deg, margin=margin)
        placed.append({"scope": name, "label": label, "order": index, "reference": asset, "y_offset_m": y, "camera": camera, **box})
        print(f"[AUTHOR] scope={name} label={label!r} reference={asset} y_offset_m={y:+.2f} camera={camera['prim']}", flush=True)

    height = max(box["extent_m"][2] for box in boxes)
    depth = max(box["extent_m"][0] for box in boxes)
    overview = frame_camera(stage, "/World/Cameras/Overview", [0.0, 0.0, height / 2], [depth, total, height], fov_deg=fov_deg, margin=margin)
    if environment is not None:
        stage.GetRootLayer().subLayerPaths.append(os.path.relpath(environment, out.parent) if relative else str(environment))
        print(f"[AUTHOR] environment_sublayer={environment}", flush=True)
    stage.GetRootLayer().Save()

    opened = Usd.Stage.Open(str(out))
    prims = sum(1 for _ in opened.Traverse())
    # every opened stage carries its own anonymous session layer; only an anonymous layer the saved composition pulls in is a defect
    session = opened.GetSessionLayer()
    anonymous = [layer.identifier for layer in opened.GetUsedLayers() if layer.anonymous and layer != session]
    print(f"[VERIFY] stage={out} subjects={len(placed)} prims={prims} used_layers={len(opened.GetUsedLayers())} anonymous={len(anonymous)}", flush=True)
    return {
        "schema": SCHEMA, "out": str(out), "authored_by": getpass.getuser(), "authored_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gap_m": gap_m, "span_m": total, "relative_references": relative, "subjects": placed, "overview_camera": overview,
        "environment": str(environment) if environment else "none", "composed_prims": prims, "anonymous_layers": anonymous,
    }


def parse_subject(text: str) -> tuple[str, str, Path]:
    """NAME=PATH or NAME:LABEL=PATH, where NAME becomes the prim name and LABEL the display name."""
    head, sep, path = text.partition("=")
    if not sep or not path:
        raise argparse.ArgumentTypeError(f"subject {text!r} is not NAME=PATH or NAME:LABEL=PATH")
    name, _, label = head.partition(":")
    if not Sdf.Path.IsValidIdentifier(name):
        raise argparse.ArgumentTypeError(f"subject name {name!r} is not a valid prim name")
    return name, label or name, Path(path)


def parse_frame(text: str) -> tuple[str, tuple[float, float, float]]:
    """NAME=RX,RY,RZ in degrees, a rotateXYZ applied to that subject after its up-axis conversion."""
    name, sep, angles = text.partition("=")
    values = angles.split(",")
    if not sep or len(values) != 3:
        raise argparse.ArgumentTypeError(f"frame {text!r} is not NAME=RX,RY,RZ")
    try:
        return name, (float(values[0]), float(values[1]), float(values[2]))
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"frame {text!r} has a non-numeric angle") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", type=parse_subject, action="append", default=[], help="NAME=PATH or NAME:LABEL=PATH, repeated, placed left to right")
    parser.add_argument("--frame", type=parse_frame, action="append", default=[], help="NAME=RX,RY,RZ degrees turning that subject into the frame the others share, repeated")
    parser.add_argument("--left", type=Path, default=None, help="two-subject form: the delivered NASA reference stage")
    parser.add_argument("--right", type=Path, default=None, help="two-subject form: the rebuilt scene root layer")
    parser.add_argument("--left-name", default="NasaDelivered")
    parser.add_argument("--right-name", default="RebuiltFromRaw")
    parser.add_argument("--out", type=Path, required=True, help="output usda path")
    parser.add_argument("--environment", type=Path, default=None, help="calibrated environment layer to sublayer, so the set renders under measured lighting")
    parser.add_argument("--gap-m", type=float, default=10.0, help="clear space between neighbouring envelopes")
    parser.add_argument("--camera-fov-deg", type=float, default=40.0, help="horizontal field of view of every framing camera")
    parser.add_argument("--camera-margin", type=float, default=1.15, help="how much wider than the bounding sphere a camera frames")
    parser.add_argument("--relative", action="store_true", help="reference subjects and the environment by paths relative to the output")
    args = parser.parse_args(argv)

    subjects = list(args.subject)
    if args.left or args.right:
        if not (args.left and args.right) or subjects:
            parser.error("give --left and --right together, or --subject entries, not both")
        subjects = [(args.left_name, args.left_name, args.left), (args.right_name, args.right_name, args.right)]
    if len(subjects) < 2:
        parser.error("a comparison needs at least two subjects")
    if len({name for name, _, _ in subjects}) != len(subjects):
        parser.error("subject names must be unique")
    frames = dict(args.frame)
    unknown = sorted(set(frames) - {name for name, _, _ in subjects})
    if unknown or len(frames) != len(args.frame):
        parser.error(f"every --frame names one subject once; unknown or repeated: {unknown or [n for n, _ in args.frame]}")
    started = time.perf_counter()
    for _, _, path in subjects:
        if not path.exists():
            print(f"[FAIL] input absent: {path}", flush=True)
            return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    record = author(subjects, args.out.resolve(), environment=args.environment, gap_m=args.gap_m, relative=args.relative, fov_deg=args.camera_fov_deg, margin=args.camera_margin, frames=frames)
    sidecar = args.out.with_suffix(".sidecar.json")
    sidecar.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] stage={args.out} sidecar={sidecar} subjects={len(subjects)} span_m={record['span_m']:.2f} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
