"""Session-only controls for mounted inspector lights and the six authored JWST inspection fills."""
from __future__ import annotations

import math


class InspectionLighting:
    """Scale existing light intensities without changing the Sun, stars, assets on disk or camera exposure."""

    def __init__(self, stage, inspector_path):
        from pxr import UsdGeom, UsdLux

        self.stage = stage
        self.inspector_path = inspector_path
        self._pose_bindings = []
        self._imageable = UsdGeom.Imageable
        self._visibility = {}
        self.groups = {"lamp": [], "fill": []}
        self.levels = {"lamp": None, "fill": None}
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            group = ("lamp" if path.startswith(inspector_path + "/") else
                     "fill" if prim.GetName().startswith("InspectionFill") else None)
            if group is None or not prim.HasAPI(UsdLux.LightAPI):
                continue
            # RTX photometric lamps author their brightness in lumens; intensity alone is not
            # the lamp's calibrated power. Scale exactly one input, preserving the other defaults.
            power = prim.GetAttribute("photometric:power")
            intensity = (power if power and power.HasAuthoredValueOpinion()
                         else UsdLux.LightAPI(prim).GetIntensityAttr())
            original = float(intensity.Get() or 0)
            # Zero-intensity authored lamps cannot be calibrated by a generic multiplier. Keep them out
            # of this control until their asset supplies a nonzero on-state, instead of inventing wattage.
            if original <= 0:
                continue
            self.groups[group].append((intensity, original, prim))
            if group == "lamp":
                ancestor = prim
                while ancestor and str(ancestor.GetPath()).startswith(inspector_path + "/"):
                    attr = UsdGeom.Imageable(ancestor).GetVisibilityAttr()
                    if attr:
                        self._visibility[str(ancestor.GetPath())] = (attr, attr.Get())
                    ancestor = ancestor.GetParent()
        for group, lights in self.groups.items():
            if lights:
                self.levels[group] = 1.0 if any(self._imageable(p).ComputeVisibility() != "invisible"
                                               for _, _, p in lights) else 0.0
        self.defaults = dict(self.levels)

    def bind_pose(self):
        """Cache lamp mounts and author world-space light transforms, independent of Fabric's stale USD pose."""
        if self._pose_bindings:
            return
        from pxr import UsdGeom

        body = self.stage.GetPrimAtPath(self.inspector_path)
        cache = UsdGeom.XformCache()
        for _, _, prim in self.groups['lamp']:
            mount, _ = cache.ComputeRelativeTransform(prim, body)
            transform = UsdGeom.Xformable(prim)
            old_ops, old_reset = transform.GetOrderedXformOps(), transform.GetResetXformStack()
            transform.ClearXformOpOrder()
            op = transform.AddTransformOp(opSuffix='g3FlightPose')
            transform.SetResetXformStack(True)
            self._pose_bindings.append((transform, op, mount, old_ops, old_reset))

    def sync_pose(self, body_pose_xyzw):
        """Move only renderer lights to the actual body pose; never write a rigid-body state."""
        from interface.isaac.isaac_camera_display import build_usd_attachment_world_matrix

        for _, op, mount, _, _ in self._pose_bindings:
            op.Set(build_usd_attachment_world_matrix(body_pose_xyzw, mount))

    def close(self):
        """Restore local lamp transforms so a recreated flight can bind the same stage cleanly."""
        for transform, op, _, old_ops, old_reset in self._pose_bindings:
            transform.SetXformOpOrder(old_ops, resetXformStack=old_reset)
            transform.GetPrim().RemoveProperty(op.GetOpName())
        self._pose_bindings.clear()

    def apply(self, command, parameters):
        """Apply only explicitly requested groups; reset restores the composed startup appearance."""
        if command == "reset_lighting":
            for lights in self.groups.values():
                for attr, original, _ in lights:
                    attr.Set(original)
            for attr, value in self._visibility.values():
                attr.Set(value)
            self.levels = dict(self.defaults)
            return
        selected = {name.removesuffix("_brightness"): value for name, value in parameters.items()}
        for group, value in selected.items():
            if group not in self.groups or not self.groups[group]:
                raise ValueError(f"No adjustable {group} lights are authored in this scene")
            maximum = 4 if group == "lamp" else 2
            if not math.isfinite(value) or not 0 <= value <= maximum:
                raise ValueError("Lighting brightness is outside the allowed range")
        for group, value in selected.items():
            for attr, original, prim in self.groups[group]:
                attr.Set(original * float(value))
                if group == "lamp" and value > 0:
                    self._imageable(prim).MakeVisible()
            self.levels[group] = float(value)

    def status(self):
        """Report availability and brightness factors relative to the scene's authored light intensities."""
        return {group: {"available": bool(self.groups[group]), "brightness": self.levels[group],
                        "default": self.defaults[group]} for group in self.groups}
