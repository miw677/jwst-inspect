"""A render-only camera following the true PhysX body, with clean sensor views."""

from contextlib import contextmanager
import uuid

import numpy as np

from autonomous.simulator.isaac_visualization import VISUALIZATION_SCOPE


def camera_world_matrix(body_pose_xyzw, camera_in_body):
    """Compose USD row-vector transforms: camera-in-body @ body-in-world."""
    from pxr import Gf

    pose = np.asarray(body_pose_xyzw, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("Expected one finite PhysX world pose [x,y,z,qx,qy,qz,qw]")
    norm = np.linalg.norm(pose[3:])
    if not np.isclose(norm, 1.0, atol=1e-4):
        raise ValueError("PhysX body quaternion must be normalized")
    x, y, z, w = (pose[3:] / norm).tolist()
    body_world = Gf.Matrix4d(1.0)
    body_world.SetRotate(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    body_world.SetTranslateOnly(Gf.Vec3d(*pose[:3].tolist()))
    return camera_in_body * body_world


class CaptureCamera:
    """Clone intrinsics/extrinsics, never the body's stale authored world pose."""

    def __init__(self, stage, scene):
        from pxr import Usd, UsdGeom

        self.stage = stage
        self.source_path = scene["inspection_camera_prim"]
        source = UsdGeom.Camera(stage.GetPrimAtPath(self.source_path))
        body = stage.GetPrimAtPath(scene["inspector_prim"])
        if not source or not body or not source.GetPath().HasPrefix(body.GetPath()):
            raise ValueError("Inspection camera must be mounted under the Inspector body")
        self.camera_in_body, reset_stack = UsdGeom.XformCache().ComputeRelativeTransform(source.GetPrim(), body)
        if reset_stack:
            raise ValueError("Inspection camera must inherit its fixed body mount")
        # A root-level, reset-stack camera is unaffected by USD/Fabric body updates.
        self.path = f"/Group2CaptureCamera_{uuid.uuid4().hex}"
        self.layer = stage.GetSessionLayer()
        # Author into the same session layer through a separate stage handle.
        # The live UI's edit target stays unchanged during sensor operations.
        author_stage = Usd.Stage.Open(self.layer)
        camera = UsdGeom.Camera.Define(author_stage, self.path)
        for name in UsdGeom.Camera.GetSchemaAttributeNames(includeInherited=False):
            value = source.GetPrim().GetAttribute(name).Get()
            if value is not None:
                camera.GetPrim().GetAttribute(name).Set(value)
        camera.AddTransformOp()
        camera.SetResetXformStack(True)
        self.camera = UsdGeom.Camera(stage.GetPrimAtPath(self.path))
        self.transform = self.camera.GetOrderedXformOps()[0]

    def sync(self, body_pose_xyzw):
        from pxr import UsdGeom

        expected = camera_world_matrix(body_pose_xyzw, self.camera_in_body)
        self.layer.GetAttributeAtPath(self.transform.GetAttr().GetPath()).default = expected
        actual = UsdGeom.XformCache().GetLocalToWorldTransform(self.camera.GetPrim())
        if not np.allclose(np.asarray(actual), np.asarray(expected), atol=1e-9, rtol=0):
            raise RuntimeError("Capture camera failed to follow the true PhysX pose")
        return [list(row) for row in actual]

    def validate_rendered_view(self, viewport):
        """Reject a stale GPU camera, even if the authored USD matrix is right."""
        expected = np.asarray(self.transform.Get())
        if str(viewport.camera_path) != self.path or not np.allclose(
                np.asarray(viewport.transform), expected, atol=1e-4, rtol=0):
            raise RuntimeError("Rendered sensor view does not match the current PhysX camera pose")

    def close(self):
        name = self.path.rsplit("/", 1)[-1]
        if name in self.layer.rootPrims:
            del self.layer.rootPrims[name]


@contextmanager
def clean_sensor_view(stage):
    """Exclude only G3 flight guides from the RGB pair; restore on every exit."""
    from pxr import Sdf, UsdGeom

    prim = stage.GetPrimAtPath(VISUALIZATION_SCOPE)
    if not prim:
        yield
        return
    layer = stage.GetSessionLayer()
    attr = UsdGeom.Imageable(prim).GetVisibilityAttr()
    authored = layer.GetAttributeAtPath(attr.GetPath())
    had_opinion = authored is not None
    previous = authored.default if had_opinion else None
    if authored is None:
        spec = Sdf.CreatePrimInLayer(layer, prim.GetPath())
        authored = Sdf.AttributeSpec(spec, "visibility", Sdf.ValueTypeNames.Token)
    authored.default = UsdGeom.Tokens.invisible
    try:
        yield
    finally:
        if not had_opinion:
            authored.owner.RemoveProperty(authored)
        elif previous is None:
            authored.ClearDefaultValue()
        else:
            authored.default = previous
