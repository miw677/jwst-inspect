"""Operator actuators of the composed VERITAS H: the four arm-end lamps (on or off, pan, tilt) and the two solar wings (Sun tracking, held angle, closed), posed on the live stage and reported with every state and capture.

Lamp and wing commands are the solver's input whenever a proximity solver owns VERITAS H, so the rendered lamps and wings and the power telemetry follow one command; every lamp starts off, because the four lamps together draw more than the arrays supply at the survey attitude.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from .array_drive import WING_OUT_SIGN, commanded_wing_angle, validated_wing_commands

LAMPS = ("LeftTop", "LeftBottom", "RightTop", "RightBottom")
WINGS = tuple(WING_OUT_SIGN)
EMITTER_ON = "FloodEmitter"
EMITTER_OFF = "FloodPhosphor"
STROBE_PREFIX = "Strobe:"


def lamp_prim_paths(vehicle):
    """Relative prim paths of one lamp's fork, head, light and LED meshes under the vehicle root."""
    rows = {}
    for name in LAMPS:
        side, end = ("Left", name[4:]) if name.startswith("Left") else ("Right", name[5:])
        pan = f"{vehicle}/{side}ArmPivot/Arm/Floodlights/{end}/Pan"
        rows[name] = {"pan": pan, "tilt": f"{pan}/Tilt", "light": f"{pan}/Tilt/Light", "emitters": f"{pan}/Tilt/Emitters"}
    return rows


class Articulation:
    """One driven op on the composed stage, read from the attributes the asset builder authored."""

    def __init__(self, prim):
        from pxr import UsdGeom

        self.prim = prim
        self.path = str(prim.GetPath())
        self.op_name = prim.GetAttribute("inspector:driveOp").Get()
        self.sign = float(prim.GetAttribute("inspector:driveSign").Get())
        self.limits = tuple(float(v) for v in prim.GetAttribute("inspector:driveLimitsRad").Get())
        self.op = next((op for op in UsdGeom.Xformable(prim).GetOrderedXformOps() if op.GetOpName() == self.op_name), None)
        if self.op is None:
            raise ValueError(f"articulated prim {self.path} lacks its driven op {self.op_name}")

    def attribute(self, name):
        attr = self.prim.GetAttribute(f"inspector:{name}")
        return float(attr.Get()) if attr and attr.HasAuthoredValue() else None

    def clamp(self, angle):
        return float(min(self.limits[1], max(self.limits[0], angle)))

    def set(self, angle):
        """Pose the op at a body-convention angle inside the declared travel; returns the angle applied."""
        angle = self.clamp(angle)
        value = self.sign * math.degrees(angle)
        if self.op.Get() != value:
            self.op.Set(value)
        return angle


class VeritasActuators:
    """The operator's commanded lamp and wing states and the composed prims they pose."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.lamps = {name: {"on": False, "pan_rad": 0.0, "tilt_rad": 0.0} for name in LAMPS}
        self.wings = {name: {"mode": "track", "angle_rad": 0.0} for name in WINGS}
        self.selected_lamp = LAMPS[0]
        self.strobe_heads: dict[str, bool] = {}
        self.composed = None
        self.applied = {}

    # composition

    def forget(self):
        """A new composition may carry different prims; the next pose rediscovers them."""
        self.composed = None

    def discover(self, inspector):
        """Find the articulated wings, lamp gimbals, lights and LED meshes of the composed vehicle; an adapter built before articulation has none."""
        from pxr import Usd, UsdGeom, UsdShade

        stage = inspector.GetStage()
        found = {"wings": {}, "lamps": {}, "looks": {}, "legacy_wings": [], "strobes": {}}
        for prim in Usd.PrimRange(inspector):
            if prim.HasAttribute("inspector:driveOp"):
                name = prim.GetName()
                if name == "SolarWing":
                    side = "Left" if "LeftArmPivot" in str(prim.GetPath()) else "Right"
                    found["wings"][side] = Articulation(prim)
            elif prim.HasAttribute("inspector:spot"):
                # a v3 strobe head's light: fixed in the body, switched with its siblings, pulsed with the telephoto exposure
                found["strobes"][prim.GetParent().GetName()] = UsdGeom.Imageable(prim)
            elif prim.GetName() == "SolarWing" and prim.HasAttribute("inspector:driveLimitRad"):
                # the v4 wings carry a drive op on a typeless prim, which composes no transform
                found["legacy_wings"].append(str(prim.GetPath()))
        root = next((p for p in Usd.PrimRange(inspector) if p.GetName() == "VeritasH"), None)
        if root is not None:
            vehicle = str(root.GetPath())
            for name, rel in lamp_prim_paths(vehicle).items():
                pan, tilt = stage.GetPrimAtPath(rel["pan"]), stage.GetPrimAtPath(rel["tilt"])
                if not (pan and tilt and pan.HasAttribute("inspector:driveOp") and tilt.HasAttribute("inspector:driveOp")):
                    continue
                light, emitters = stage.GetPrimAtPath(rel["light"]), stage.GetPrimAtPath(rel["emitters"])
                if not light or not emitters:
                    raise ValueError(f"articulated lamp {name} lacks its light or LED meshes")
                found["lamps"][name] = {"pan": Articulation(pan), "tilt": Articulation(tilt), "light": UsdGeom.Imageable(light), "emitters": emitters}
            looks = stage.GetPrimAtPath(f"{vehicle}/Looks")
            for family in (EMITTER_ON, EMITTER_OFF):
                material = stage.GetPrimAtPath(f"{looks.GetPath()}/{family}") if looks else None
                if found["lamps"] and not material:
                    raise ValueError(f"composed vehicle lacks the {family} material its lamps switch between")
                if material:
                    found["looks"][family] = UsdShade.Material(material)
        self.composed = found
        self.applied = {}
        self.runtime.activity.emit(
            "inspector.actuators",
            wings={side: {"path": a.path, "limits_rad": list(a.limits)} for side, a in found["wings"].items()},
            lamps={name: {"pan_limits_rad": list(row["pan"].limits), "tilt_limits_rad": list(row["tilt"].limits)} for name, row in found["lamps"].items()},
            legacy_wings=found["legacy_wings"],
            strobes=sorted(found["strobes"]),
        )
        return found

    def available(self):
        return bool(self.composed and (self.composed["lamps"] or self.composed["wings"]))

    # commands

    def lamp_names(self, lamp):
        if lamp == "all":
            return list(LAMPS)
        if lamp == "selected":
            return [self.selected_lamp]
        if lamp not in LAMPS:
            raise ValueError(f"unknown lamp {lamp!r}; the lamps are {list(LAMPS)}, all or selected")
        return [lamp]

    def command_lamps(self, lamp, *, on=None, pan_deg=None, tilt_deg=None, pan_step_deg=None, tilt_step_deg=None, center=False, select=False):
        """Change one lamp, the selected lamp or all four; angles are clamped to the authored travel and reported as applied."""
        if not self.composed or not self.composed["lamps"]:
            raise RuntimeError("the composed VERITAS H has no articulated lamps; compose the v5 adapter (inspector_design_v2 with floodlight gimbals)")
        names = self.lamp_names(lamp)
        if select:
            if len(names) != 1:
                raise ValueError("select one lamp at a time")
            self.selected_lamp = names[0]
        for name in names:
            row = self.lamps[name]
            prims = self.composed["lamps"][name]
            if on is not None:
                row["on"] = (not row["on"]) if on == "toggle" else bool(on)
            if center:
                row["pan_rad"] = row["tilt_rad"] = 0.0
            for key, absolute, step, articulation in (("pan_rad", pan_deg, pan_step_deg, prims["pan"]), ("tilt_rad", tilt_deg, tilt_step_deg, prims["tilt"])):
                if absolute is not None:
                    row[key] = articulation.clamp(math.radians(float(absolute)))
                if step is not None:
                    row[key] = articulation.clamp(row[key] + math.radians(float(step)))
        return {name: self.lamp_state(name) for name in names}

    @property
    def strobes_on(self) -> bool:
        return any(self.strobe_heads.values())

    def command_strobes(self, on, heads=None):
        """Switch the v3 strobe heads, all of them or the named ones; they are fixed in the body and aimed with the telephoto, so on or off is their only command."""
        if not self.composed or not self.composed["strobes"]:
            raise RuntimeError("the composed VERITAS H carries no strobe heads; compose the v7 adapter (the v3 payload)")
        names = sorted(self.composed["strobes"]) if heads is None else list(heads)
        unknown = [name for name in names if name not in self.composed["strobes"]]
        if unknown:
            raise ValueError(f"unknown strobe heads {unknown}; the heads are {sorted(self.composed['strobes'])}")
        for name in names:
            self.strobe_heads[name] = (not self.strobe_heads.get(name, False)) if on == "toggle" else bool(on)
        return {"on": self.strobes_on, "heads": sorted(self.composed["strobes"]), "lit": sorted(name for name, lit in self.strobe_heads.items() if lit)}

    def command_wings(self, wing, *, mode=None, angle_deg=None, step_deg=None, limit_rad):
        """Open (Sun tracking), close or hold one wing or both; a step holds the wing at its present angle plus the step."""
        names = list(WINGS) if wing == "both" else [wing]
        if any(name not in WINGS for name in names):
            raise ValueError(f"unknown solar wing {wing!r}; use Left, Right or both")
        proposed = copy.deepcopy(self.wings)
        for name in names:
            row = proposed[name]
            if mode is not None:
                row["mode"] = {"open": "track", "track": "track", "close": "closed", "closed": "closed", "hold": "hold"}.get(mode)
                if row["mode"] is None:
                    raise ValueError(f"wing mode must be open, close or hold; found {mode!r}")
            if angle_deg is not None:
                row.update(mode="hold", angle_rad=math.radians(float(angle_deg)))
            if step_deg is not None:
                present = self.applied.get(("wing", name), row["angle_rad"])
                row.update(mode="hold", angle_rad=present + math.radians(float(step_deg)))
            if row["mode"] == "hold" and self.composed and name in self.composed["wings"]:
                row["angle_rad"] = self.composed["wings"][name].clamp(row["angle_rad"])
        validated = validated_wing_commands({name: proposed[name] for name in names}, limit_rad)
        for name in names:
            self.wings[name] = {"mode": validated[name]["mode"], "angle_rad": validated[name]["angle_rad"]}
        return {name: dict(self.wings[name]) for name in names}

    def reset_pose(self):
        """Return every lamp to its rest aim and every wing to Sun tracking, keeping lamp power as commanded (after a geometry restore)."""
        for row in self.lamps.values():
            row["pan_rad"] = row["tilt_rad"] = 0.0
        for row in self.wings.values():
            row.update(mode="track", angle_rad=0.0)

    # posing

    def pose(self, inspector, sun_body, limit_rad):
        """Pose the composed lamps and wings from the commanded state at this epoch's Sun direction; returns the applied angles."""
        from pxr import UsdGeom, UsdShade

        if self.composed is None:
            self.discover(inspector)
        for side, articulation in self.composed["wings"].items():
            limit = articulation.attribute("trackLimitRad") or limit_rad
            angle = commanded_wing_angle(side, self.wings[side], np.asarray(sun_body, dtype=float), limit)
            self.applied[("wing", side)] = articulation.set(angle)
        for name, prims in self.composed["lamps"].items():
            row = self.lamps[name]
            self.applied[("pan", name)] = prims["pan"].set(row["pan_rad"])
            self.applied[("tilt", name)] = prims["tilt"].set(row["tilt_rad"])
            visibility = UsdGeom.Tokens.inherited if row["on"] else UsdGeom.Tokens.invisible
            if prims["light"].GetVisibilityAttr().Get() != visibility:
                prims["light"].GetVisibilityAttr().Set(visibility)
            family = EMITTER_ON if row["on"] else EMITTER_OFF
            if self.applied.get(("emitter", name)) != family:
                UsdShade.MaterialBindingAPI.Apply(prims["emitters"]).Bind(self.composed["looks"][family])
                self.applied[("emitter", name)] = family
        for name, light in self.composed["strobes"].items():
            visibility = UsdGeom.Tokens.inherited if self.strobe_heads.get(name) else UsdGeom.Tokens.invisible
            if light.GetVisibilityAttr().Get() != visibility:
                light.GetVisibilityAttr().Set(visibility)
        return self.state()

    # reporting

    def lamp_state(self, name):
        row = self.lamps[name]
        return {
            "on": bool(row["on"]),
            "pan_deg": math.degrees(self.applied.get(("pan", name), row["pan_rad"])),
            "tilt_deg": math.degrees(self.applied.get(("tilt", name), row["tilt_rad"])),
            "selected": name == self.selected_lamp,
        }

    def state(self):
        owner = getattr(getattr(self.runtime, "encounter", None), "actuator_owner", lambda: "none")()
        return {
            "schema": "observatory-veritas-actuators-v1",
            "articulated": self.available(),
            "legacy_wings": list(self.composed["legacy_wings"]) if self.composed else [],
            "lamps": {name: self.lamp_state(name) for name in LAMPS},
            "strobes": {"heads": sorted(self.composed["strobes"]) if self.composed else [], "on": bool(self.strobes_on), "lit": sorted(name for name, lit in self.strobe_heads.items() if lit)},
            "wings": {
                name: {
                    "mode": row["mode"],
                    "held_deg": math.degrees(row["angle_rad"]) if row["mode"] == "hold" else None,
                    "applied_deg": math.degrees(self.applied[("wing", name)]) if ("wing", name) in self.applied else None,
                }
                for name, row in self.wings.items()
            },
            "wing_power_model": owner,
            "lamp_power_model": owner,
        }

    def lamp_solver_commands(self):
        """Every light the solver charges to the battery: the floodlights by name and, on a v3 vehicle, each strobe head under the strobe prefix."""
        commands = {name: bool(row["on"]) for name, row in self.lamps.items()}
        for head in (self.composed or {}).get("strobes", {}):
            commands[STROBE_PREFIX + head] = bool(self.strobe_heads.get(head))
        return commands

    def lamp_solver_angles(self):
        """The floodlight gimbal angles as posed, so the interval receipt can reproduce where each beam pointed."""
        return {name: {key: float(value) for key, value in self.lamp_state(name).items() if key in ("pan_deg", "tilt_deg")} for name in self.lamps}

    def solver_commands(self):
        return {name: dict(row) for name, row in self.wings.items()}
