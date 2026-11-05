from pxr import UsdGeom, UsdLux, Gf
import omni.usd
import random


class LightingManager:

    _nominal_state_cache = {}

    def __init__(self, config):

        self.config = config
        self.light = None

    # ==================================================
    # LEGACY LIGHT CREATION
    # ==================================================

    def build(self):

        print("\n========================================")
        print("Lighting Manager")
        print("========================================")

        stage = omni.usd.get_context().get_stage()

        if stage is None:
            raise RuntimeError(
                "No USD stage available"
            )

        light_path = "/World/Light"

        light = UsdLux.DistantLight.Define(
            stage,
            light_path
        )

        light.CreateIntensityAttr(
            self.config.get("intensity", 500)
        )

        color_cfg = self.config.get(
            "color",
            {}
        )

        light.CreateColorAttr(
            Gf.Vec3f(
                color_cfg.get("r", 1.0),
                color_cfg.get("g", 1.0),
                color_cfg.get("b", 1.0)
            )
        )

        self.light = light

        print("✓ Light created")
        print(f"✓ Path: {light_path}")
        print(
            f"✓ Intensity: "
            f"{self.config.get('intensity')}"
        )

        return light

    # ==================================================
    # JSON / SERIALIZATION HELPERS
    # ==================================================

    def _to_json_value(
        self,
        value
    ):

        if value is None:
            return None

        if isinstance(value, (bool, int, float, str)):
            return value

        if hasattr(value, "path"):
            return str(value.path)

        if hasattr(value, "__len__") and hasattr(value, "__getitem__"):
            try:
                return [
                    self._to_json_value(value[i])
                    for i in range(len(value))
                ]
            except Exception:
                pass

        try:
            return float(value)
        except Exception:
            pass

        return str(value)

    # ==================================================
    # NOMINAL STATE HELPERS
    # ==================================================

    def _get_nominal_cache_key(
        self,
        stage,
        light_prim
    ):

        return (
            id(stage),
            str(light_prim.GetPath())
        )

    def _read_xform_state(
        self,
        prim
    ):

        if not prim or not prim.IsValid():
            return None

        xformable = UsdGeom.Xformable(
            prim
        )

        state = {
            "ops": []
        }

        for op in xformable.GetOrderedXformOps():

            state["ops"].append(
                {
                    "name": op.GetOpName(),
                    "type": op.GetOpType(),
                    "precision": op.GetPrecision(),
                    "value": op.Get(),
                }
            )

        return state

    def _serialize_xform_state(
        self,
        state
    ):

        if state is None:
            return {"ops": []}

        serialized = {
            "ops": []
        }

        for op in state.get(
            "ops",
            []
        ):
            serialized["ops"].append(
                {
                    "name": op["name"],
                    "value": self._to_json_value(
                        op["value"]
                    )
                }
            )

        return serialized

    def _restore_xform_state(
        self,
        prim,
        state
    ):

        if (
            not prim
            or
            not prim.IsValid()
            or
            not state
        ):
            return

        xformable = UsdGeom.Xformable(
            prim
        )

        xformable.ClearXformOpOrder()

        for cached_op in state.get(
            "ops",
            []
        ):

            op = xformable.AddXformOp(
                cached_op["type"],
                cached_op["precision"]
            )

            op.Set(
                cached_op["value"]
            )

    def _find_xform_op(
        self,
        prim,
        op_name
    ):

        if not prim or not prim.IsValid():
            return None

        xformable = UsdGeom.Xformable(
            prim
        )

        for op in xformable.GetOrderedXformOps():
            if op.GetOpName() == op_name:
                return op

        return None

    def _set_vec3_op(
        self,
        op,
        values
    ):

        current = op.Get()

        if current is not None:
            op.Set(
                type(current)(
                    float(values[0]),
                    float(values[1]),
                    float(values[2])
                )
            )
        else:
            op.Set(
                Gf.Vec3f(
                    float(values[0]),
                    float(values[1]),
                    float(values[2])
                )
            )

    def _extract_cached_vec3(
        self,
        xform_state,
        op_name
    ):

        if not xform_state:
            return None

        for op in xform_state.get(
            "ops",
            []
        ):
            if op.get("name") == op_name:
                value = op.get("value")
                if value is None:
                    return None
                return [
                    float(value[0]),
                    float(value[1]),
                    float(value[2])
                ]

        return None

    def _read_light_state(
        self,
        light_prim
    ):

        light_api = UsdLux.LightAPI(
            light_prim
        )

        state = {
            "path": str(
                light_prim.GetPath()
            ),
            "type": light_prim.GetTypeName(),
            "intensity": (
                light_api
                .GetIntensityAttr()
                .Get()
            ),
            "exposure": (
                light_api
                .GetExposureAttr()
                .Get()
            ),
            "color": (
                light_api
                .GetColorAttr()
                .Get()
            ),
            "enable_color_temperature": (
                light_api
                .GetEnableColorTemperatureAttr()
                .Get()
            ),
            "color_temperature": (
                light_api
                .GetColorTemperatureAttr()
                .Get()
            ),
        }

        prim_type = light_prim.GetTypeName()

        if prim_type == "SphereLight":

            light = UsdLux.SphereLight(
                light_prim
            )

            state["radius"] = (
                light.GetRadiusAttr().Get()
            )

            state["treat_as_point"] = (
                light
                .GetTreatAsPointAttr()
                .Get()
            )

        elif prim_type == "DistantLight":

            light = UsdLux.DistantLight(
                light_prim
            )

            state["angle"] = (
                light.GetAngleAttr().Get()
            )

        elif prim_type == "DomeLight":

            light = UsdLux.DomeLight(
                light_prim
            )

            state["texture_file"] = (
                light
                .GetTextureFileAttr()
                .Get()
            )

            state["texture_format"] = (
                light
                .GetTextureFormatAttr()
                .Get()
            )

        return state

    def _serialize_light_state(
        self,
        state
    ):

        serialized = {}

        for key, value in state.items():
            serialized[key] = self._to_json_value(
                value
            )

        return serialized

    # ==================================================
    # CAPTURE NOMINAL STATE
    # ==================================================

    def capture_nominal_state(
        self,
        stage,
        light_paths
    ):

        print("\n========================================")
        print("CAPTURE NOMINAL LIGHTING STATE")
        print("========================================")

        report = {}

        for light_path in light_paths:

            light_prim = stage.GetPrimAtPath(
                light_path
            )

            if (
                not light_prim
                or
                not light_prim.IsValid()
            ):

                print(
                    f"SKIP invalid light: "
                    f"{light_path}"
                )

                continue

            cache_key = (
                self._get_nominal_cache_key(
                    stage,
                    light_prim
                )
            )

            cached = (
                LightingManager
                ._nominal_state_cache
                .get(cache_key)
            )

            if cached is None:

                parent_prim = (
                    light_prim.GetParent()
                )

                cached = {
                    "light": (
                        self._read_light_state(
                            light_prim
                        )
                    ),
                    "light_xform": (
                        self._read_xform_state(
                            light_prim
                        )
                    ),
                    "parent_path": str(
                        parent_prim.GetPath()
                    ),
                    "parent_xform": (
                        self._read_xform_state(
                            parent_prim
                        )
                    ),
                }

                LightingManager._nominal_state_cache[
                    cache_key
                ] = cached

                print(
                    f"✓ Captured: {light_path}"
                )

            else:

                print(
                    f"✓ Already cached: "
                    f"{light_path}"
                )

            report[light_path] = cached

        return report

    # ==================================================
    # RESTORE NOMINAL STATE
    # ==================================================

    def restore_nominal_state(
        self,
        stage,
        light_paths
    ):

        print("\n========================================")
        print("RESTORE NOMINAL LIGHTING STATE")
        print("========================================")

        restored = {}

        for light_path in light_paths:

            light_prim = stage.GetPrimAtPath(
                light_path
            )

            if (
                not light_prim
                or
                not light_prim.IsValid()
            ):

                print(
                    f"SKIP invalid light: "
                    f"{light_path}"
                )

                continue

            cache_key = (
                self._get_nominal_cache_key(
                    stage,
                    light_prim
                )
            )

            cached = (
                LightingManager
                ._nominal_state_cache
                .get(cache_key)
            )

            if cached is None:

                print(
                    f"SKIP no nominal cache: "
                    f"{light_path}"
                )

                continue

            state = cached["light"]

            light_api = UsdLux.LightAPI(
                light_prim
            )

            if state.get("intensity") is not None:
                light_api.GetIntensityAttr().Set(
                    state["intensity"]
                )

            if state.get("exposure") is not None:
                light_api.GetExposureAttr().Set(
                    state["exposure"]
                )

            if state.get("color") is not None:
                light_api.GetColorAttr().Set(
                    Gf.Vec3f(
                        float(state["color"][0]),
                        float(state["color"][1]),
                        float(state["color"][2])
                    )
                )

            if (
                state.get(
                    "enable_color_temperature"
                )
                is not None
            ):
                light_api \
                    .GetEnableColorTemperatureAttr() \
                    .Set(
                        state[
                            "enable_color_temperature"
                        ]
                    )

            if (
                state.get(
                    "color_temperature"
                )
                is not None
            ):
                light_api \
                    .GetColorTemperatureAttr() \
                    .Set(
                        state[
                            "color_temperature"
                        ]
                    )

            prim_type = state["type"]

            if prim_type == "SphereLight":

                light = UsdLux.SphereLight(
                    light_prim
                )

                if state.get("radius") is not None:
                    light.GetRadiusAttr().Set(
                        state["radius"]
                    )

                if (
                    state.get(
                        "treat_as_point"
                    )
                    is not None
                ):
                    light \
                        .GetTreatAsPointAttr() \
                        .Set(
                            state[
                                "treat_as_point"
                            ]
                        )

            elif prim_type == "DistantLight":

                light = UsdLux.DistantLight(
                    light_prim
                )

                if state.get("angle") is not None:
                    light.GetAngleAttr().Set(
                        state["angle"]
                    )

            elif prim_type == "DomeLight":

                light = UsdLux.DomeLight(
                    light_prim
                )

                if (
                    state.get(
                        "texture_file"
                    )
                    is not None
                ):
                    light \
                        .GetTextureFileAttr() \
                        .Set(
                            state[
                                "texture_file"
                            ]
                        )

                if (
                    state.get(
                        "texture_format"
                    )
                    is not None
                ):
                    light \
                        .GetTextureFormatAttr() \
                        .Set(
                            state[
                                "texture_format"
                            ]
                        )

            self._restore_xform_state(
                light_prim,
                cached.get(
                    "light_xform"
                )
            )

            parent_path = cached.get(
                "parent_path"
            )

            if parent_path:

                parent_prim = (
                    stage.GetPrimAtPath(
                        parent_path
                    )
                )

                self._restore_xform_state(
                    parent_prim,
                    cached.get(
                        "parent_xform"
                    )
                )

            restored[light_path] = True

            print(
                f"✓ Restored nominal state: "
                f"{light_path}"
            )

        return restored

    # ==================================================
    # LIGHT INVENTORY / INSPECTION
    # ==================================================

    def inspect_existing_lights(
        self,
        stage,
        light_paths,
        randomization_overrides=None
    ):

        print("\n========================================")
        print("EXISTING LIGHT INVENTORY")
        print("========================================")

        report = {}

        if randomization_overrides is None:
            randomization_overrides = {}

        for light_path in light_paths:

            light_prim = stage.GetPrimAtPath(
                light_path
            )

            if (
                not light_prim
                or
                not light_prim.IsValid()
            ):

                print(
                    f"INVALID: {light_path}"
                )

                continue

            state = self._serialize_light_state(
                self._read_light_state(
                    light_prim
                )
            )

            parent = light_prim.GetParent()

            state["light_xform"] = (
                self._serialize_xform_state(
                    self._read_xform_state(
                        light_prim
                    )
                )
            )

            state["parent_path"] = str(
                parent.GetPath()
            )

            state["parent_xform"] = (
                self._serialize_xform_state(
                    self._read_xform_state(
                        parent
                    )
                )
            )

            state["randomization"] = (
                randomization_overrides.get(
                    light_path,
                    {}
                )
            )

            report[light_path] = state

            print(
                f"✓ {light_path} "
                f"TYPE={state['type']}"
            )

        print(
            f"\nLights inspected: "
            f"{len(report)}"
        )

        return report

    # ==================================================
    # ENGINEERING-CONSTRAINED LIGHT RANDOMIZATION
    # ==================================================

    def randomize_existing_lights(
        self,
        stage,
        light_paths,
        rng=None
    ):

        random_cfg = self.config.get(
            "randomization",
            {}
        )

        light_cfg = random_cfg.get(
            "lights",
            {}
        )

        seed = random_cfg.get(
            "seed",
            42
        )

        if rng is None:
            rng = random.Random(
                seed + 1000
            )

        print("\n========================================")
        print("ENGINEERING-CONSTRAINED LIGHTING")
        print("========================================")

        self.capture_nominal_state(
            stage,
            light_paths
        )

        self.restore_nominal_state(
            stage,
            light_paths
        )

        randomization_report = {}

        distant_cfg = light_cfg.get(
            "distant",
            {}
        )

        if distant_cfg.get(
            "enabled",
            False
        ):

            distant_path = distant_cfg.get(
                "path"
            )

            if distant_path:

                result = (
                    self._randomize_distant_light(
                        stage,
                        distant_path,
                        distant_cfg,
                        rng
                    )
                )

                if result is not None:
                    randomization_report[
                        distant_path
                    ] = result

        sphere_cfg = light_cfg.get(
            "sphere",
            {}
        )

        if sphere_cfg.get(
            "enabled",
            False
        ):

            sphere_path = sphere_cfg.get(
                "path"
            )

            if sphere_path:

                result = (
                    self._randomize_sphere_light(
                        stage,
                        sphere_path,
                        sphere_cfg,
                        rng
                    )
                )

                if result is not None:
                    randomization_report[
                        sphere_path
                    ] = result

        return self.inspect_existing_lights(
            stage,
            light_paths,
            randomization_overrides=randomization_report
        )

    def _randomize_distant_light(
        self,
        stage,
        light_path,
        cfg,
        rng
    ):

        print("\n----------------------------------------")
        print("DistantLight randomization")
        print("----------------------------------------")

        light_prim = stage.GetPrimAtPath(
            light_path
        )

        if (
            not light_prim
            or
            not light_prim.IsValid()
        ):

            print(
                f"SKIP invalid DistantLight: "
                f"{light_path}"
            )

            return None

        cache_key = self._get_nominal_cache_key(
            stage,
            light_prim
        )

        cached = (
            LightingManager
            ._nominal_state_cache
            .get(cache_key)
        )

        if cached is None:
            print(
                f"SKIP no nominal cache: "
                f"{light_path}"
            )
            return None

        light_api = UsdLux.LightAPI(
            light_prim
        )

        parent_path = cached.get(
            "parent_path"
        )

        parent_prim = stage.GetPrimAtPath(
            parent_path
        )

        randomization = {
            "strategy": "engineering_constrained"
        }

        nominal_intensity = cached["light"].get(
            "intensity"
        )

        if (
            nominal_intensity is not None
            and
            "intensity_scale" in cfg
        ):

            scale_cfg = cfg["intensity_scale"]

            intensity_scale = rng.uniform(
                float(scale_cfg["min"]),
                float(scale_cfg["max"])
            )

            sampled_intensity = (
                float(nominal_intensity)
                * intensity_scale
            )

            light_api.GetIntensityAttr().Set(
                float(sampled_intensity)
            )

            randomization["nominal_intensity"] = float(
                nominal_intensity
            )
            randomization["intensity_scale"] = float(
                intensity_scale
            )
            randomization["sampled_intensity"] = float(
                sampled_intensity
            )

            print(
                f"Intensity scale: "
                f"{intensity_scale:.4f}"
            )

        nominal_ct = cached["light"].get(
            "color_temperature"
        )

        if "color_temperature" in cfg:

            ct_cfg = cfg["color_temperature"]

            sampled_ct = rng.uniform(
                float(ct_cfg["min"]),
                float(ct_cfg["max"])
            )

            enable_attr = (
                light_api
                .GetEnableColorTemperatureAttr()
            )

            if enable_attr and enable_attr.IsValid():
                enable_attr.Set(True)

            light_api \
                .GetColorTemperatureAttr() \
                .Set(
                    float(sampled_ct)
                )

            randomization["nominal_color_temperature"] = (
                float(nominal_ct)
                if nominal_ct is not None
                else None
            )
            randomization["sampled_color_temperature"] = float(
                sampled_ct
            )

            print(
                f"Color temperature: "
                f"{sampled_ct:.2f}"
            )

        nominal_rotation = self._extract_cached_vec3(
            cached.get("parent_xform"),
            "xformOp:rotateXYZ"
        )

        if (
            nominal_rotation is not None
            and
            "rotation_offset_deg" in cfg
            and
            parent_prim
            and
            parent_prim.IsValid()
        ):

            rot_cfg = cfg["rotation_offset_deg"]

            offset_x = rng.uniform(
                float(rot_cfg["x"]["min"]),
                float(rot_cfg["x"]["max"])
            )

            offset_y = rng.uniform(
                float(rot_cfg["y"]["min"]),
                float(rot_cfg["y"]["max"])
            )

            offset_z = rng.uniform(
                float(rot_cfg["z"]["min"]),
                float(rot_cfg["z"]["max"])
            )

            sampled_rotation = [
                nominal_rotation[0] + offset_x,
                nominal_rotation[1] + offset_y,
                nominal_rotation[2] + offset_z
            ]

            rotate_op = self._find_xform_op(
                parent_prim,
                "xformOp:rotateXYZ"
            )

            if rotate_op is not None:
                self._set_vec3_op(
                    rotate_op,
                    sampled_rotation
                )

            randomization["nominal_rotation_deg"] = [
                float(v)
                for v in nominal_rotation
            ]
            randomization["rotation_offset_deg"] = [
                float(offset_x),
                float(offset_y),
                float(offset_z)
            ]
            randomization["sampled_rotation_deg"] = [
                float(v)
                for v in sampled_rotation
            ]

            print(
                f"Rotation sampled: "
                f"{sampled_rotation}"
            )

        return randomization

    def _randomize_sphere_light(
        self,
        stage,
        light_path,
        cfg,
        rng
    ):

        print("\n----------------------------------------")
        print("SphereLight randomization")
        print("----------------------------------------")

        light_prim = stage.GetPrimAtPath(
            light_path
        )

        if (
            not light_prim
            or
            not light_prim.IsValid()
        ):

            print(
                f"SKIP invalid SphereLight: "
                f"{light_path}"
            )

            return None

        cache_key = self._get_nominal_cache_key(
            stage,
            light_prim
        )

        cached = (
            LightingManager
            ._nominal_state_cache
            .get(cache_key)
        )

        if cached is None:
            print(
                f"SKIP no nominal cache: "
                f"{light_path}"
            )
            return None

        light_api = UsdLux.LightAPI(
            light_prim
        )

        parent_path = cached.get(
            "parent_path"
        )

        parent_prim = stage.GetPrimAtPath(
            parent_path
        )

        randomization = {
            "strategy": "engineering_constrained"
        }

        nominal_intensity = cached["light"].get(
            "intensity"
        )

        if (
            nominal_intensity is not None
            and
            "intensity_scale" in cfg
        ):

            scale_cfg = cfg["intensity_scale"]

            intensity_scale = rng.uniform(
                float(scale_cfg["min"]),
                float(scale_cfg["max"])
            )

            sampled_intensity = (
                float(nominal_intensity)
                * intensity_scale
            )

            light_api.GetIntensityAttr().Set(
                float(sampled_intensity)
            )

            randomization["nominal_intensity"] = float(
                nominal_intensity
            )
            randomization["intensity_scale"] = float(
                intensity_scale
            )
            randomization["sampled_intensity"] = float(
                sampled_intensity
            )

            print(
                f"Intensity scale: "
                f"{intensity_scale:.4f}"
            )

        nominal_ct = cached["light"].get(
            "color_temperature"
        )

        if "color_temperature" in cfg:

            ct_cfg = cfg["color_temperature"]

            sampled_ct = rng.uniform(
                float(ct_cfg["min"]),
                float(ct_cfg["max"])
            )

            enable_attr = (
                light_api
                .GetEnableColorTemperatureAttr()
            )

            if enable_attr and enable_attr.IsValid():
                enable_attr.Set(True)

            light_api \
                .GetColorTemperatureAttr() \
                .Set(
                    float(sampled_ct)
                )

            randomization["nominal_color_temperature"] = (
                float(nominal_ct)
                if nominal_ct is not None
                else None
            )
            randomization["sampled_color_temperature"] = float(
                sampled_ct
            )

            print(
                f"Color temperature: "
                f"{sampled_ct:.2f}"
            )

        nominal_position = self._extract_cached_vec3(
            cached.get("parent_xform"),
            "xformOp:translate"
        )

        if (
            nominal_position is not None
            and
            "position_offset" in cfg
            and
            parent_prim
            and
            parent_prim.IsValid()
        ):

            pos_cfg = cfg["position_offset"]

            offset_x = rng.uniform(
                float(pos_cfg["x"]["min"]),
                float(pos_cfg["x"]["max"])
            )

            offset_y = rng.uniform(
                float(pos_cfg["y"]["min"]),
                float(pos_cfg["y"]["max"])
            )

            offset_z = rng.uniform(
                float(pos_cfg["z"]["min"]),
                float(pos_cfg["z"]["max"])
            )

            sampled_position = [
                nominal_position[0] + offset_x,
                nominal_position[1] + offset_y,
                nominal_position[2] + offset_z
            ]

            translate_op = self._find_xform_op(
                parent_prim,
                "xformOp:translate"
            )

            if translate_op is not None:
                self._set_vec3_op(
                    translate_op,
                    sampled_position
                )

            randomization["nominal_position"] = [
                float(v)
                for v in nominal_position
            ]
            randomization["position_offset"] = [
                float(offset_x),
                float(offset_y),
                float(offset_z)
            ]
            randomization["sampled_position"] = [
                float(v)
                for v in sampled_position
            ]

            print(
                f"Position sampled: "
                f"{sampled_position}"
            )

        return randomization
