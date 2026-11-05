import random

from factory.materials import MaterialsManager
from factory.lighting import LightingManager
from factory.camera import CameraManager


class RandomizationManager:


    def __init__(self, config):

        self.config = config

        random_cfg = self.config.get(
            "randomization"
        )

        seed = random_cfg.get(
            "seed"
        )

        self.seed = seed

        # Opt-in per-frame reseed; off by default. See randomize().
        self.frame_indexed_reseed = random_cfg.get(
            "frame_indexed_reseed",
            False
        )

        if seed is not None:

            random.seed(seed)

            print(
                f"Random seed initialized: {seed}"
            )

            # ------------------------------------------
            # Dedicated persistent RNG for advanced
            # material randomization.
            # ------------------------------------------
            self.material_rng = random.Random(
                seed
            )

            # ------------------------------------------
            # Dedicated persistent RNG for advanced
            # lighting randomization.
            #
            # Offset from material RNG so changes in
            # material sampling do not alter lighting
            # samples.
            # ------------------------------------------
            self.light_rng = random.Random(
                seed + 1000
            )

            # ------------------------------------------
            # Dedicated persistent RNG for advanced
            # camera randomization.
            #
            # Offset from materials and lighting so
            # changes in either subsystem do not alter
            # the deterministic camera sequence.
            # ------------------------------------------
            self.camera_rng = random.Random(
                seed + 2000
            )

        else:

            self.material_rng = random.Random()

            self.light_rng = random.Random()

            self.camera_rng = random.Random()


        self.randomization_record = {}


    def get_record(self):

        return self.randomization_record


    def randomize(
        self,
        stage,
        manifest,
        frame_index=None
    ):


        #
        # Reset record for this frame
        #
        self.randomization_record = {

            "materials": {},

            "cameras": {},

            "lights": {}

        }


        # Opt-in: reseed everything from (seed, frame_index) so each
        # frame's randomness doesn't depend on render order/history.
        # Needed for FACTORY_SKIP_EXISTING_FRAMES to be safe. Reseeds both
        # the global `random` module and the three dedicated RNGs below,
        # since this file uses both.
        if (
            self.frame_indexed_reseed
            and frame_index is not None
            and self.seed is not None
        ):

            frame_seed_base = self.seed + frame_index * 10_000

            random.seed(
                frame_seed_base
            )

            self.material_rng = random.Random(
                frame_seed_base
            )

            self.light_rng = random.Random(
                frame_seed_base + 1000
            )

            self.camera_rng = random.Random(
                frame_seed_base + 2000
            )

            self.randomization_record["frame_indexed_reseed"] = {

                "strategy": "frame_indexed_v1",

                "frame_index": frame_index,

                "frame_seed_base": frame_seed_base

            }


        random_cfg = self.config.get(
            "randomization"
        )


        #
        # Materials
        #
        if (
            "materials" in random_cfg
            and
            random_cfg["materials"]["enabled"]
        ):

            self.randomize_materials(
                stage,
                manifest["objects"]
            )


        #
        # Cameras
        #
        if (
            "cameras" in random_cfg
            and
            random_cfg["cameras"]["enabled"]
        ):

            self.randomize_cameras(
                stage,
                manifest["cameras"]
            )


        #
        # Lights
        #
        if (
            "lights" in random_cfg
            and
            random_cfg["lights"]["enabled"]
        ):

            light_cfg = random_cfg["lights"]

            strategy = light_cfg.get(
                "strategy",
                "legacy"
            )

            if strategy == "engineering_constrained":

                lighting_manager = LightingManager(
                    self.config
                )

                mutation_report = (
                    lighting_manager.randomize_existing_lights(
                        stage,
                        manifest["lights"],
                        rng=self.light_rng
                    )
                )

                self.randomization_record["lights"] = (
                    mutation_report
                )

                print(
                    "\n✓ Engineering-constrained "
                    "lighting randomization complete\n"
                )

            else:

                self.randomize_lights(
                    stage,
                    manifest["lights"]
                )


        return self.randomization_record


    def randomize_materials(
        self,
        stage,
        objects
    ):

        print("\n========================================")
        print("Randomization Manager")
        print("========================================")

        print("\nRandomizing materials...\n")

        materials_manager = MaterialsManager(
            self.config
        )

        material_cfg = self.config.get(
            "randomization"
        )["materials"]

        strategy = material_cfg.get(
            "strategy",
            "legacy"
        )

        # ==========================================
        # ENGINEERING-CONSTRAINED PATH
        # ==========================================

        if strategy == "engineering_constrained":

            mutation_report = (
                materials_manager.randomize_existing_materials(
                    stage,
                    rng=self.material_rng
                )
            )

            self.randomization_record["materials"] = (
                mutation_report
            )

            print(
                "\n✓ Engineering-constrained material "
                "randomization complete\n"
            )

            return

        # ==========================================
        # LEGACY PATH
        # ==========================================

        colors = material_cfg["colors"]

        metallic_cfg = material_cfg["metallic"]

        roughness_cfg = material_cfg["roughness"]

        for obj in objects:

            path = obj["path"]

            color = random.choice(
                colors
            )

            metallic = random.uniform(
                metallic_cfg["min"],
                metallic_cfg["max"]
            )

            roughness = random.uniform(
                roughness_cfg["min"],
                roughness_cfg["max"]
            )

            print(
                f"DEBUG {path} selected color {color}"
            )

            name = (
                path.split("/")[-1]
                +
                "_RandomMaterial"
            )

            material = materials_manager.create_material(
                stage,
                name,
                tuple(color),
                metallic=metallic,
                roughness=roughness
            )

            materials_manager.assign_material(
                stage,
                path,
                material
            )

            self.randomization_record["materials"][path] = {

                "color": color,

                "metallic": metallic,

                "roughness": roughness

            }

        print(
            "\n✓ Legacy material randomization complete\n"
        )


    def randomize_cameras(
        self,
        stage,
        cameras
    ):

        print(
            "\n========================================"
        )

        print(
            "Randomizing Cameras"
        )

        print(
            "========================================\n"
        )

        camera_cfg = self.config.get(
            "randomization"
        )["cameras"]

        strategy = camera_cfg.get(
            "strategy",
            "legacy"
        )


        # ==========================================
        # ENGINEERING-CONSTRAINED PATH
        # ==========================================

        if strategy == "engineering_constrained":

            print(
                "Strategy: engineering_constrained"
            )

            # --------------------------------------
            # Production camera selection
            #
            # Prefer a camera explicitly specified
            # inside randomization.cameras.camera.
            #
            # Otherwise use the production camera
            # already configured at top-level:
            #
            # camera:
            #   path: /root/Camera/Camera
            # --------------------------------------

            production_camera_cfg = (
                self.config.get(
                    "camera",
                    {}
                )
            )

            advanced_camera_cfg = (
                camera_cfg.get(
                    "camera",
                    {}
                )
            )

            camera_path = (
                advanced_camera_cfg.get(
                    "path"
                )
            )

            if not camera_path:

                camera_path = (
                    production_camera_cfg.get(
                        "path"
                    )
                )

            if not camera_path:

                raise RuntimeError(
                    "Engineering-constrained camera "
                    "randomization requires a camera path "
                    "either at camera.path or "
                    "randomization.cameras.camera.path"
                )


            # --------------------------------------
            # Target
            # --------------------------------------

            target_cfg = camera_cfg.get(
                "target",
                {}
            )

            target_path = target_cfg.get(
                "prim"
            )

            if not target_path:

                raise RuntimeError(
                    "Engineering-constrained camera "
                    "randomization requires "
                    "randomization.cameras.target.prim"
                )


            # --------------------------------------
            # Validate production camera exists
            # --------------------------------------

            camera_prim = stage.GetPrimAtPath(
                camera_path
            )

            if (
                not camera_prim
                or
                not camera_prim.IsValid()
            ):

                raise RuntimeError(
                    f"Camera prim not found: "
                    f"{camera_path}"
                )

            if (
                camera_prim.GetTypeName()
                !=
                "Camera"
            ):

                raise RuntimeError(
                    f"Configured camera prim is not "
                    f"a Camera: {camera_path}"
                )


            # --------------------------------------
            # Advanced scene-relative camera
            # --------------------------------------

            camera_manager = CameraManager(
                self.config
            )

            mutation_report = (
                camera_manager.randomize_existing_camera(
                    stage=stage,
                    camera_path=camera_path,
                    target_path=target_path,
                    camera_cfg=camera_cfg,
                    rng=self.camera_rng
                )
            )


            self.randomization_record[
                "cameras"
            ] = {

                camera_path:
                    mutation_report

            }


            print(
                "\n✓ Engineering-constrained "
                "camera randomization complete"
            )

            print(
                f"  Camera         : "
                f"{camera_path}"
            )

            print(
                f"  Target         : "
                f"{target_path}"
            )

            print(
                f"  Distance scale : "
                f"{mutation_report['distance_scale']:.6f}"
            )

            print(
                f"  Distance       : "
                f"{mutation_report['distance']:.6f}"
            )

            print(
                f"  Azimuth        : "
                f"{mutation_report['azimuth_deg']:.6f} deg"
            )

            print(
                f"  Elevation      : "
                f"{mutation_report['elevation_deg']:.6f} deg"
            )

            print(
                f"  Position       : "
                f"{mutation_report['position']}"
            )

            print(
                f"  Look-at        : "
                f"{mutation_report['look_at']}"
            )

            print()

            return


        # ==========================================
        # LEGACY CARTESIAN PATH
        # ==========================================

        from pxr import UsdGeom, Gf

        print(
            "Strategy: legacy"
        )

        target_path = (
            camera_cfg[
                "target"
            ][
                "prim"
            ]
        )

        target_prim = stage.GetPrimAtPath(
            target_path
        )

        if (
            not target_prim
            or
            not target_prim.IsValid()
        ):

            raise RuntimeError(
                f"Target prim not found: "
                f"{target_path}"
            )

        target_xform = UsdGeom.Xformable(
            target_prim
        )

        target_matrix = (
            target_xform
            .ComputeLocalToWorldTransform(
                0
            )
        )

        target_position = (
            target_matrix
            .ExtractTranslation()
        )

        print(
            f"Camera target: {target_path}"
        )

        print(
            f"Target position: {target_position}"
        )

        x = random.uniform(
            camera_cfg["position"]["x"]["min"],
            camera_cfg["position"]["x"]["max"]
        )

        y = random.uniform(
            camera_cfg["position"]["y"]["min"],
            camera_cfg["position"]["y"]["max"]
        )

        z = random.uniform(
            camera_cfg["position"]["z"]["min"],
            camera_cfg["position"]["z"]["max"]
        )

        camera_position = Gf.Vec3d(
            x,
            y,
            z
        )

        print(
            f"Camera position: {camera_position}"
        )

        for camera_path in cameras:

            prim = stage.GetPrimAtPath(
                camera_path
            )

            if (
                not prim
                or
                not prim.IsValid()
            ):

                continue

            xform = UsdGeom.Xformable(
                prim
            )

            xform.ClearXformOpOrder()

            xform.AddTranslateOp().Set(
                camera_position
            )

            direction = (
                target_position
                -
                camera_position
            )

            rotation = Gf.Rotation(
                Gf.Vec3d(
                    0,
                    0,
                    -1
                ),
                direction
            )

            xform.AddOrientOp().Set(
                Gf.Quatf(
                    rotation.GetQuat()
                )
            )

            self.randomization_record[
                "cameras"
            ][
                camera_path
            ] = {

                "strategy":
                    "legacy",

                "position": [

                    float(
                        camera_position[0]
                    ),

                    float(
                        camera_position[1]
                    ),

                    float(
                        camera_position[2]
                    )

                ],

                "target":
                    target_path

            }

            print(
                "✓ Camera moved and oriented"
            )

        print(
            "\n✓ Legacy camera randomization complete\n"
        )


    # ==================================================
    # LEGACY LIGHT RANDOMIZATION
    # ==================================================

    def randomize_lights(
        self,
        stage,
        lights
    ):

        from pxr import UsdGeom, UsdLux, Gf

        print(
            "\nRandomizing lights...\n"
        )

        light_cfg = self.config.get(
            "randomization"
        )["lights"]

        for light_path in lights:

            print(
                f"Light: {light_path}"
            )

            prim = stage.GetPrimAtPath(
                light_path
            )

            if not prim:

                continue

            x = random.uniform(
                light_cfg["position"]["x"]["min"],
                light_cfg["position"]["x"]["max"]
            )

            y = random.uniform(
                light_cfg["position"]["y"]["min"],
                light_cfg["position"]["y"]["max"]
            )

            z = random.uniform(
                light_cfg["position"]["z"]["min"],
                light_cfg["position"]["z"]["max"]
            )

            position = Gf.Vec3d(
                x,
                y,
                z
            )

            xform = UsdGeom.Xformable(
                prim
            )

            xform.ClearXformOpOrder()

            xform.AddTranslateOp().Set(
                position
            )

            intensity = random.uniform(
                light_cfg["intensity"]["min"],
                light_cfg["intensity"]["max"]
            )

            color = random.choice(
                light_cfg["colors"]
            )

            light = UsdLux.LightAPI(
                prim
            )

            light.GetIntensityAttr().Set(
                intensity
            )

            light.GetColorAttr().Set(
                Gf.Vec3f(*color)
            )

            self.randomization_record["lights"][
                light_path
            ] = {

                "position": [

                    float(position[0]),

                    float(position[1]),

                    float(position[2])

                ],

                "intensity": intensity,

                "color": color

            }

            print(
                f"Position : {position}"
            )

            print(
                f"Intensity: {intensity:.1f}"
            )

            print(
                f"Color    : {color}"
            )

        print(
            "\n✓ Legacy light randomization complete\n"
        )
