"""Session-only controls for mounted inspector lights and the six authored JWST inspection fills."""
from __future__ import annotations

import math

from interface.flight_control import FILL_LIGHT_PARAMETERS, validate_operator_parameters


# Reduce the strongest reflective-side fill and retain brighter shadow-side support.
FILL_LIGHT_DEFAULTS = {
    "positive_x": 1.75, "negative_x": 1.0, "positive_y": 2.0,
    "negative_y": 1.75, "positive_z": 1.75, "negative_z": 2.0,
}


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
        self._fill_lights = {}
        fill_names = {"InspectionFill" + "".join(part.title() for part in direction.split("_")): parameter
                      for parameter, direction in FILL_LIGHT_PARAMETERS.items()}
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
            light = (intensity, original, prim)
            self.groups[group].append(light)
            if group == "fill" and prim.GetName() in fill_names:
                self._fill_lights[fill_names[prim.GetName()]] = light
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
        preset = {parameter: FILL_LIGHT_DEFAULTS[direction]
                  for parameter, direction in FILL_LIGHT_PARAMETERS.items() if parameter in self._fill_lights}
        if preset:
            self.apply("lighting", preset)
        self._fill_defaults = {str(prim.GetPath()): float(attr.Get()) / original
                               for attr, original, prim in self.groups["fill"]}
        if self._fill_defaults:
            self.levels["fill"] = sum(self._fill_defaults.values()) / len(self._fill_defaults)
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
        """Restore lamp mounts and authored fills so a recreated session cannot compound its directional preset."""
        for transform, op, _, old_ops, old_reset in self._pose_bindings:
            transform.SetXformOpOrder(old_ops, resetXformStack=old_reset)
            transform.GetPrim().RemoveProperty(op.GetOpName())
        self._pose_bindings.clear()
        for attr, original, _ in self.groups["fill"]:
            attr.Set(original)

    def apply(self, command, parameters):
        """Apply group settings first, then directional overrides; reset restores the startup appearance."""
        parameters = validate_operator_parameters(command, parameters, {})
        if command == "reset_lighting":
            for group, lights in self.groups.items():
                for attr, original, prim in lights:
                    factor = self._fill_defaults[str(prim.GetPath())] if group == "fill" else 1.0
                    attr.Set(original * factor)
            for attr, value in self._visibility.values():
                attr.Set(value)
            self.levels = dict(self.defaults)
            return
        selected = {}
        for name in ("lamp_brightness", "fill_brightness", *FILL_LIGHT_PARAMETERS):
            if name not in parameters:
                continue
            group = name.removesuffix("_brightness")
            light = self._fill_lights.get(name)
            lights = ([light] if light else []) if name in FILL_LIGHT_PARAMETERS else self.groups[group]
            if not lights:
                raise ValueError(f"No adjustable {group} lights are authored in this scene")
            selected[name] = lights
        # Validate every requested light before writing any of them. Ordered group settings allow
        # one command to set a common baseline and then override selected directions, regardless of flag order.
        for name, lights in selected.items():
            value = float(parameters[name])
            for attr, original, prim in lights:
                attr.Set(original * value)
                if name == "lamp_brightness" and value > 0:
                    self._imageable(prim).MakeVisible()
            if name in {"lamp_brightness", "fill_brightness"}:
                self.levels[name.removesuffix("_brightness")] = value

    def status(self):
        """Report directional factors and their mean for the single group slider; mark unequal fills as mixed."""
        result = {group: {"available": bool(self.groups[group]), "brightness": self.levels[group],
                          "default": self.defaults[group]} for group in self.groups}
        ratios = {str(prim.GetPath()): float(attr.Get()) / original for attr, original, prim in self.groups["fill"]}
        if ratios:
            first = next(iter(ratios.values()))
            result["fill"].update(
                brightness=sum(ratios.values()) / len(ratios),
                mixed=not all(math.isclose(value, first, rel_tol=1e-6, abs_tol=1e-6) for value in ratios.values()),
                individual={FILL_LIGHT_PARAMETERS[name]: ratios[str(prim.GetPath())]
                            for name, (_, _, prim) in self._fill_lights.items()},
                individual_defaults={FILL_LIGHT_PARAMETERS[name]: self._fill_defaults[str(prim.GetPath())]
                                     for name, (_, _, prim) in self._fill_lights.items()},
            )
        return result
