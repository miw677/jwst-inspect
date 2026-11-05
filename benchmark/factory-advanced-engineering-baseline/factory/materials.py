import random

import omni.usd

from pxr import UsdShade, Sdf, Gf


class MaterialsManager:

    # ==================================================
    # NOMINAL MATERIAL STATE CACHE
    #
    # RandomizationManager currently creates a new
    # MaterialsManager for every frame.
    #
    # Therefore nominal source state must survive across
    # MaterialsManager instances during the lifetime of
    # the loaded USD stage.
    #
    # Key:
    #   (id(stage), material_path)
    #
    # Value:
    #   original nominal shader state
    # ==================================================

    _nominal_state_cache = {}


    def __init__(self, config):

        self.config = config
        self.materials = {}


    # ==================================================
    # LEGACY MATERIAL CREATION
    # ==================================================

    def create_material(
        self,
        stage,
        name,
        color,
        metallic=0.0,
        roughness=0.5
    ):

        material_path = f"/World/Looks/{name}"

        material = UsdShade.Material.Define(
            stage,
            material_path
        )


        shader = UsdShade.Shader.Define(
            stage,
            f"{material_path}/Shader"
        )


        shader.CreateIdAttr(
            "UsdPreviewSurface"
        )


        shader.CreateInput(
            "diffuseColor",
            Sdf.ValueTypeNames.Color3f
        ).Set(
            Gf.Vec3f(*color)
        )


        shader.CreateInput(
            "metallic",
            Sdf.ValueTypeNames.Float
        ).Set(
            metallic
        )


        shader.CreateInput(
            "roughness",
            Sdf.ValueTypeNames.Float
        ).Set(
            roughness
        )


        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(),
            "surface"
        )


        print(
            f"✓ Created material: {material_path}"
        )


        return material


    def assign_material(
        self,
        stage,
        prim_path,
        material
    ):

        prim = stage.GetPrimAtPath(
            prim_path
        )

        if not prim:

            raise RuntimeError(
                f"Prim not found: {prim_path}"
            )


        binding = UsdShade.MaterialBindingAPI(
            prim
        )

        binding.Bind(
            material
        )


        print(
            f"✓ Assigned {material.GetPath()} → {prim_path}"
        )


    # ==================================================
    # ADVANCED MATERIAL HELPERS
    # ==================================================

    @staticmethod
    def _clamp(
        value,
        minimum=0.0,
        maximum=1.0
    ):

        return max(
            minimum,
            min(
                maximum,
                value
            )
        )


    @staticmethod
    def _within(
        value,
        minimum,
        maximum,
        tolerance=1e-6
    ):

        return (
            value >= minimum - tolerance
            and
            value <= maximum + tolerance
        )


    @staticmethod
    def _get_shader(
        material_prim
    ):

        material = UsdShade.Material(
            material_prim
        )

        surface_output = (
            material.GetSurfaceOutput()
        )

        if not surface_output:

            return None


        connected_source = (
            surface_output.GetConnectedSource()
        )

        if not connected_source:

            return None


        return UsdShade.Shader(
            connected_source[0].GetPrim()
        )


    def _discover_material_prims(
        self,
        stage
    ):

        material_prims = {}


        for prim in stage.Traverse():

            if prim.GetTypeName() != "Material":

                continue


            material_prims[
                prim.GetPath().name
            ] = prim


        return material_prims


    def _discover_active_materials(
        self,
        stage
    ):

        active_materials = set()


        for prim in stage.Traverse():

            if prim.GetTypeName() != "Mesh":

                continue


            binding_api = (
                UsdShade.MaterialBindingAPI(
                    prim
                )
            )


            bound_material, _ = (
                binding_api.ComputeBoundMaterial()
            )


            if not bound_material:

                continue


            active_materials.add(
                bound_material.GetPath().name
            )


        return sorted(
            active_materials
        )


    # ==================================================
    # NOMINAL STATE MANAGEMENT
    # ==================================================

    def _get_nominal_cache_key(
        self,
        stage,
        material_prim
    ):

        return (
            id(stage),
            str(
                material_prim.GetPath()
            )
        )


    def _restore_or_capture_nominal_state(
        self,
        stage,
        material_prim,
        color_input,
        roughness_input,
        metallic_input
    ):

        cache_key = (
            self._get_nominal_cache_key(
                stage,
                material_prim
            )
        )


        cached = (
            MaterialsManager
            ._nominal_state_cache
            .get(
                cache_key
            )
        )


        # ==============================================
        # FIRST VISIT:
        # Capture untouched nominal source state.
        # ==============================================

        if cached is None:

            source_color = (
                color_input.Get()
                if color_input
                else None
            )


            source_roughness = (
                roughness_input.Get()
                if roughness_input
                else None
            )


            source_metallic = (
                metallic_input.Get()
                if metallic_input
                else None
            )


            cached = {

                "color": (
                    [
                        float(
                            source_color[0]
                        ),
                        float(
                            source_color[1]
                        ),
                        float(
                            source_color[2]
                        ),
                    ]
                    if source_color
                    is not None
                    else None
                ),

                "roughness": (
                    float(
                        source_roughness
                    )
                    if source_roughness
                    is not None
                    else None
                ),

                "metallic": (
                    float(
                        source_metallic
                    )
                    if source_metallic
                    is not None
                    else None
                ),
            }


            MaterialsManager._nominal_state_cache[
                cache_key
            ] = cached


            return cached


        # ==============================================
        # SUBSEQUENT VISIT:
        # Restore original nominal state before applying
        # this frame's mutation.
        # ==============================================

        if (
            color_input
            and
            cached["color"] is not None
        ):

            color_input.Set(
                Gf.Vec3f(
                    *cached["color"]
                )
            )


        if (
            roughness_input
            and
            cached["roughness"] is not None
        ):

            roughness_input.Set(
                cached[
                    "roughness"
                ]
            )


        if (
            metallic_input
            and
            cached["metallic"] is not None
        ):

            metallic_input.Set(
                cached[
                    "metallic"
                ]
            )


        return cached


    # ==================================================
    # ENGINEERING-CONSTRAINED MATERIAL RANDOMIZATION
    # ==================================================

    def randomize_existing_materials(
        self,
        stage,
        rng=None
    ):

        random_cfg = self.config.get(
            "randomization",
            {}
        )


        material_cfg = random_cfg.get(
            "materials",
            {}
        )


        material_map = material_cfg.get(
            "mappings",
            {}
        )


        family_map = material_cfg.get(
            "families",
            {}
        )


        seed = random_cfg.get(
            "seed",
            42
        )


        # IMPORTANT:
        # RNG behavior intentionally remains unchanged
        # for this checkpoint.
        #
        # Every call still begins from the same seed.
        # We will fix frame-to-frame RNG advancement
        # separately after nominal-state restoration
        # is proven.
        if rng is None:

            rng = random.Random(
                seed
            )


        material_prims = (
            self._discover_material_prims(
                stage
            )
        )


        active_materials = (
            self._discover_active_materials(
                stage
            )
        )


        mutated_count = 0
        excluded_count = 0
        review_count = 0
        failed_count = 0


        mutation_report = {

            "seed": seed,

            "active_material_count": (
                len(active_materials)
            ),

            "materials": {}
        }


        print(
            "\n========================================"
        )

        print(
            "ENGINEERING-CONSTRAINED "
            "MATERIAL RANDOMIZATION"
        )

        print(
            "========================================"
        )

        print(
            f"Seed                    : {seed}"
        )

        print(
            f"Active materials        : "
            f"{len(active_materials)}"
        )

        print(
            "Material rebinding      : DISABLED"
        )

        print(
            "New material creation   : DISABLED"
        )

        print(
            "Metallic mutation       : DISABLED"
        )

        print(
            "Nominal state restore   : ENABLED"
        )


        # sorted(): set iteration order depends on PYTHONHASHSEED,
        # which is random per process -- breaks byte-identical reruns.
        for material_name in sorted(active_materials):

            print(
                "\n----------------------------------------"
            )

            print(
                f"Material: {material_name}"
            )


            # ==========================================
            # MATERIAL CONFIG
            # ==========================================

            mapping_cfg = material_map.get(
                material_name
            )


            if mapping_cfg is None:

                print(
                    "FAIL: material missing "
                    "from mappings"
                )

                failed_count += 1


                mutation_report[
                    "materials"
                ][
                    material_name
                ] = {

                    "status": "fail",

                    "reason": (
                        "material_missing_from_yaml"
                    )
                }

                continue


            family_name = mapping_cfg.get(
                "family"
            )


            family_cfg = family_map.get(
                family_name
            )


            if family_cfg is None:

                print(
                    "FAIL: family definition "
                    f"missing: {family_name}"
                )

                failed_count += 1


                mutation_report[
                    "materials"
                ][
                    material_name
                ] = {

                    "family": family_name,

                    "status": "fail",

                    "reason": (
                        "family_definition_missing"
                    )
                }

                continue


            action = mapping_cfg.get(
                "action",
                "unknown"
            )


            randomize = family_cfg.get(
                "randomize",
                False
            )


            regime = family_cfg.get(
                "regime",
                "undefined"
            )


            print(
                f"Family   : {family_name}"
            )

            print(
                f"Action   : {action}"
            )

            print(
                f"Regime   : {regime}"
            )


            # ==========================================
            # SKIP NON-RANDOMIZED
            # ==========================================

            if not randomize:

                if regime == "review_required":

                    review_count += 1

                    status = (
                        "review_required"
                    )

                    print(
                        "Status   : "
                        "REVIEW REQUIRED — SKIPPED"
                    )

                else:

                    excluded_count += 1

                    status = (
                        "excluded"
                    )

                    print(
                        "Status   : "
                        "EXCLUDED — SKIPPED"
                    )


                mutation_report[
                    "materials"
                ][
                    material_name
                ] = {

                    "family": family_name,

                    "action": action,

                    "regime": regime,

                    "status": status,

                    "randomized": False
                }

                continue


            # ==========================================
            # MATERIAL / SHADER
            # ==========================================

            material_prim = material_prims.get(
                material_name
            )


            if material_prim is None:

                print(
                    "FAIL: material prim "
                    "not found"
                )

                failed_count += 1


                mutation_report[
                    "materials"
                ][
                    material_name
                ] = {

                    "family": family_name,

                    "status": "fail",

                    "reason": (
                        "material_prim_not_found"
                    )
                }

                continue


            shader = self._get_shader(
                material_prim
            )


            if shader is None:

                print(
                    "FAIL: shader not found"
                )

                failed_count += 1


                mutation_report[
                    "materials"
                ][
                    material_name
                ] = {

                    "family": family_name,

                    "status": "fail",

                    "reason": (
                        "shader_not_found"
                    )
                }

                continue


            # ==========================================
            # SHADER INPUTS
            # ==========================================

            color_input = shader.GetInput(
                "diffuseColor"
            )


            roughness_input = shader.GetInput(
                "roughness"
            )


            metallic_input = shader.GetInput(
                "metallic"
            )


            # ==========================================
            # FIX:
            # Restore nominal material values before
            # applying this frame's mutation.
            # ==========================================

            self._restore_or_capture_nominal_state(
                stage,
                material_prim,
                color_input,
                roughness_input,
                metallic_input
            )


            source_color = (
                color_input.Get()
                if color_input
                else None
            )


            source_roughness = (
                roughness_input.Get()
                if roughness_input
                else None
            )


            source_metallic = (
                metallic_input.Get()
                if metallic_input
                else None
            )


            print(
                f"BEFORE color     : "
                f"{source_color}"
            )

            print(
                f"BEFORE roughness : "
                f"{source_roughness}"
            )

            print(
                f"BEFORE metallic  : "
                f"{source_metallic}"
            )


            # ==========================================
            # COLOR MUTATION
            # ==========================================

            color_pass = True

            color_scale = None

            color_low = None

            color_high = None

            after_color = (
                source_color
            )


            if (
                source_color is not None
                and
                "color_scale" in family_cfg
            ):

                scale_cfg = family_cfg[
                    "color_scale"
                ]


                scale_min = float(
                    scale_cfg["min"]
                )


                scale_max = float(
                    scale_cfg["max"]
                )


                color_scale = rng.uniform(
                    scale_min,
                    scale_max
                )


                new_color = Gf.Vec3f(

                    self._clamp(
                        float(
                            source_color[0]
                        )
                        *
                        color_scale
                    ),

                    self._clamp(
                        float(
                            source_color[1]
                        )
                        *
                        color_scale
                    ),

                    self._clamp(
                        float(
                            source_color[2]
                        )
                        *
                        color_scale
                    ),
                )


                color_low = [

                    self._clamp(
                        float(component)
                        *
                        scale_min
                    )

                    for component
                    in source_color
                ]


                color_high = [

                    self._clamp(
                        float(component)
                        *
                        scale_max
                    )

                    for component
                    in source_color
                ]


                color_input.Set(
                    new_color
                )


                after_color = (
                    color_input.Get()
                )


                color_pass = all(

                    self._within(
                        float(
                            after_color[i]
                        ),
                        color_low[i],
                        color_high[i]
                    )

                    for i in range(3)
                )


                print(
                    f"Color scale      : "
                    f"{color_scale}"
                )

                print(
                    f"AFTER color      : "
                    f"{after_color}"
                )

                print(
                    f"Color range PASS : "
                    f"{color_pass}"
                )


            # ==========================================
            # ROUGHNESS MUTATION
            # ==========================================

            roughness_pass = True

            roughness_delta = None

            roughness_low = None

            roughness_high = None

            after_roughness = (
                source_roughness
            )


            if (
                source_roughness is not None
                and
                "roughness_delta"
                in family_cfg
            ):

                delta_cfg = family_cfg[
                    "roughness_delta"
                ]


                delta_min = float(
                    delta_cfg["min"]
                )


                delta_max = float(
                    delta_cfg["max"]
                )


                roughness_delta = rng.uniform(
                    delta_min,
                    delta_max
                )


                roughness_low = (
                    self._clamp(
                        float(
                            source_roughness
                        )
                        +
                        delta_min
                    )
                )


                roughness_high = (
                    self._clamp(
                        float(
                            source_roughness
                        )
                        +
                        delta_max
                    )
                )


                new_roughness = (
                    self._clamp(
                        float(
                            source_roughness
                        )
                        +
                        roughness_delta
                    )
                )


                roughness_input.Set(
                    new_roughness
                )


                after_roughness = (
                    roughness_input.Get()
                )


                roughness_pass = (
                    self._within(
                        float(
                            after_roughness
                        ),
                        roughness_low,
                        roughness_high
                    )
                )


                print(
                    f"Roughness delta  : "
                    f"{roughness_delta}"
                )

                print(
                    f"AFTER roughness  : "
                    f"{after_roughness}"
                )

                print(
                    "Allowed roughness: "
                    f"({roughness_low}, "
                    f"{roughness_high})"
                )

                print(
                    f"Roughness PASS   : "
                    f"{roughness_pass}"
                )


            # ==========================================
            # METALLIC — FROZEN
            # ==========================================

            after_metallic = (
                metallic_input.Get()
                if metallic_input
                else None
            )


            metallic_pass = (
                after_metallic
                ==
                source_metallic
            )


            print(
                f"AFTER metallic   : "
                f"{after_metallic}"
            )

            print(
                f"Metallic PASS    : "
                f"{metallic_pass}"
            )


            # ==========================================
            # RESULT
            # ==========================================

            material_pass = (

                color_pass
                and
                roughness_pass
                and
                metallic_pass
            )


            if material_pass:

                mutated_count += 1

                status = "pass"

                print(
                    "RESULT           : PASS"
                )

            else:

                failed_count += 1

                status = "fail"

                print(
                    "RESULT           : FAIL"
                )


            # ==========================================
            # REPRODUCIBILITY RECORD
            # ==========================================

            mutation_report[
                "materials"
            ][
                material_name
            ] = {

                "family": family_name,

                "action": action,

                "regime": regime,

                "status": status,

                "randomized": True,


                "source": {

                    "color": (
                        [
                            float(
                                source_color[0]
                            ),
                            float(
                                source_color[1]
                            ),
                            float(
                                source_color[2]
                            ),
                        ]
                        if source_color
                        is not None
                        else None
                    ),

                    "roughness": (
                        float(
                            source_roughness
                        )
                        if source_roughness
                        is not None
                        else None
                    ),

                    "metallic": (
                        float(
                            source_metallic
                        )
                        if source_metallic
                        is not None
                        else None
                    ),
                },


                "sampled": {

                    "color_scale": (
                        float(
                            color_scale
                        )
                        if color_scale
                        is not None
                        else None
                    ),

                    "roughness_delta": (
                        float(
                            roughness_delta
                        )
                        if roughness_delta
                        is not None
                        else None
                    ),
                },


                "allowed": {

                    "color_low": (
                        [
                            float(value)
                            for value
                            in color_low
                        ]
                        if color_low
                        is not None
                        else None
                    ),

                    "color_high": (
                        [
                            float(value)
                            for value
                            in color_high
                        ]
                        if color_high
                        is not None
                        else None
                    ),

                    "roughness_low": (
                        float(
                            roughness_low
                        )
                        if roughness_low
                        is not None
                        else None
                    ),

                    "roughness_high": (
                        float(
                            roughness_high
                        )
                        if roughness_high
                        is not None
                        else None
                    ),
                },


                "result": {

                    "color": (
                        [
                            float(
                                after_color[0]
                            ),
                            float(
                                after_color[1]
                            ),
                            float(
                                after_color[2]
                            ),
                        ]
                        if after_color
                        is not None
                        else None
                    ),

                    "roughness": (
                        float(
                            after_roughness
                        )
                        if after_roughness
                        is not None
                        else None
                    ),

                    "metallic": (
                        float(
                            after_metallic
                        )
                        if after_metallic
                        is not None
                        else None
                    ),
                },


                "validation": {

                    "color_pass": (
                        color_pass
                    ),

                    "roughness_pass": (
                        roughness_pass
                    ),

                    "metallic_pass": (
                        metallic_pass
                    ),

                    "overall_pass": (
                        material_pass
                    ),
                },
            }


        # ==============================================
        # SUMMARY
        # ==============================================

        expected_total = (

            mutated_count
            +
            excluded_count
            +
            review_count
            +
            failed_count
        )


        overall_test_pass = (

            failed_count == 0
            and
            expected_total
            ==
            len(active_materials)
        )


        mutation_report[
            "summary"
        ] = {

            "active_materials": (
                len(active_materials)
            ),

            "mutated_pass": (
                mutated_count
            ),

            "excluded": (
                excluded_count
            ),

            "review_required": (
                review_count
            ),

            "failures": (
                failed_count
            ),

            "policy_accounting": (
                expected_total
            ),

            "overall_pass": (
                overall_test_pass
            ),

            "stage_modified_in_memory": True,

            "stage_saved": False,

            "original_usd_modified": False,
        }


        print(
            "\n========================================"
        )

        print(
            "ADVANCED MATERIAL SUMMARY"
        )

        print(
            "========================================"
        )

        print(
            f"Active materials        : "
            f"{len(active_materials)}"
        )

        print(
            f"Mutated + PASS          : "
            f"{mutated_count}"
        )

        print(
            f"Excluded                : "
            f"{excluded_count}"
        )

        print(
            f"Review-required         : "
            f"{review_count}"
        )

        print(
            f"Failures                : "
            f"{failed_count}"
        )

        print(
            f"Policy accounting       : "
            f"{expected_total} / "
            f"{len(active_materials)}"
        )


        if overall_test_pass:

            print(
                "PASS — ENGINEERING-CONSTRAINED "
                "MATERIAL RANDOMIZATION"
            )

        else:

            print(
                "FAIL — ENGINEERING-CONSTRAINED "
                "MATERIAL RANDOMIZATION"
            )


        print(
            "========================================"
        )


        return mutation_report
