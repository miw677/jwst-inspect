import math

import omni.replicator.core as rep

from pxr import Gf, Usd, UsdGeom


class CameraManager:

    # Nominal state cached independently for every
    # stage + camera path.
    _nominal_state_cache = {}


    def __init__(self, config):

        self.config = config

        self.cameras = {}


    # ==================================================
    # CONFIG HELPERS
    # ==================================================

    def _camera_config(self):

        if not isinstance(
            self.config,
            dict
        ):
            return {}

        if "camera" in self.config:

            return self.config.get(
                "camera",
                {}
            )

        return self.config


    # ==================================================
    # LEGACY CAMERA DISCOVERY
    # ==================================================

    def build(self):

        print("\n========================================")
        print("Camera Manager")
        print("========================================")

        camera_cfg = (
            self._camera_config()
        )

        camera_path = camera_cfg.get(
            "path",
            "/World/Camera"
        )

        camera_name = (
            camera_path
            .rstrip("/")
            .split("/")[-1]
        )

        camera = rep.get.prims(
            path_pattern=camera_path
        )

        self.cameras[
            camera_name
        ] = camera

        print(
            f"✓ Found camera: "
            f"{camera_path}"
        )

        print(
            f"\nTotal cameras: "
            f"{len(self.cameras)}"
        )

        return self.cameras


    def get(
        self,
        name
    ):

        return self.cameras.get(
            name
        )


    def get_all(self):

        return self.cameras


    # ==================================================
    # JSON-SAFE REPORTING
    # ==================================================

    def _to_json_safe(
        self,
        value
    ):

        if value is None:
            return None

        if isinstance(
            value,
            (
                bool,
                int,
                float,
                str
            )
        ):
            return value

        if isinstance(
            value,
            dict
        ):

            return {
                key:
                    self._to_json_safe(
                        val
                    )
                for key, val
                in value.items()
            }

        if isinstance(
            value,
            (
                list,
                tuple
            )
        ):

            return [
                self._to_json_safe(
                    item
                )
                for item
                in value
            ]

        if hasattr(
            value,
            "path"
        ):

            try:
                return value.path

            except Exception:
                pass

        try:

            return [
                self._to_json_safe(
                    item
                )
                for item
                in value
            ]

        except TypeError:
            pass

        return str(
            value
        )


    # ==================================================
    # XFORM HELPERS
    # ==================================================

    def _read_xform_state(
        self,
        prim
    ):

        if (
            not prim
            or
            not prim.IsValid()
        ):
            return None

        xformable = UsdGeom.Xformable(
            prim
        )

        state = {

            "reset_xform_stack":
                bool(
                    xformable
                    .GetResetXformStack()
                ),

            "ops": []
        }

        for op in (
            xformable
            .GetOrderedXformOps()
        ):

            state[
                "ops"
            ].append(
                {
                    "name":
                        op.GetOpName(),

                    "type":
                        op.GetOpType(),

                    "precision":
                        op.GetPrecision(),

                    "value":
                        op.Get(),
                }
            )

        return state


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

        restored_ops = []

        for cached_op in state.get(
            "ops",
            []
        ):

            op_name = cached_op[
                "name"
            ]

            attr = prim.GetAttribute(
                op_name
            )

            if (
                attr
                and
                attr.IsValid()
            ):

                op = UsdGeom.XformOp(
                    attr
                )

            else:

                op = xformable.AddXformOp(
                    cached_op["type"],
                    cached_op["precision"]
                )

            op.Set(
                cached_op[
                    "value"
                ]
            )

            restored_ops.append(
                op
            )

        xformable.SetXformOpOrder(
            restored_ops,
            resetXformStack=state.get(
                "reset_xform_stack",
                False
            )
        )


    def _set_single_transform(
        self,
        prim,
        matrix
    ):

        if (
            not prim
            or
            not prim.IsValid()
        ):

            raise RuntimeError(
                "Invalid camera pose prim."
            )

        xformable = UsdGeom.Xformable(
            prim
        )

        xformable.ClearXformOpOrder()

        transform_attr = (
            prim.GetAttribute(
                "xformOp:transform"
            )
        )

        if (
            transform_attr
            and
            transform_attr.IsValid()
        ):

            transform_op = (
                UsdGeom.XformOp(
                    transform_attr
                )
            )

        else:

            transform_op = (
                xformable
                .AddTransformOp(
                    precision=
                        UsdGeom
                        .XformOp
                        .PrecisionDouble
                )
            )

        transform_op.Set(
            matrix
        )

        xformable.SetXformOpOrder(
            [
                transform_op
            ]
        )


    # ==================================================
    # CAMERA INTRINSICS
    # ==================================================

    def _read_camera_intrinsics(
        self,
        camera_prim
    ):

        camera = UsdGeom.Camera(
            camera_prim
        )

        return {
            "projection":
                camera
                .GetProjectionAttr()
                .Get(),

            "focal_length":
                camera
                .GetFocalLengthAttr()
                .Get(),

            "horizontal_aperture":
                camera
                .GetHorizontalApertureAttr()
                .Get(),

            "vertical_aperture":
                camera
                .GetVerticalApertureAttr()
                .Get(),

            "horizontal_aperture_offset":
                camera
                .GetHorizontalApertureOffsetAttr()
                .Get(),

            "vertical_aperture_offset":
                camera
                .GetVerticalApertureOffsetAttr()
                .Get(),

            "clipping_range":
                camera
                .GetClippingRangeAttr()
                .Get(),

            "clipping_planes":
                camera
                .GetClippingPlanesAttr()
                .Get(),

            "f_stop":
                camera
                .GetFStopAttr()
                .Get(),

            "focus_distance":
                camera
                .GetFocusDistanceAttr()
                .Get(),
        }


    def _restore_camera_intrinsics(
        self,
        camera_prim,
        state
    ):

        if (
            not camera_prim
            or
            not camera_prim.IsValid()
            or
            not state
        ):
            return

        camera = UsdGeom.Camera(
            camera_prim
        )

        if state.get(
            "projection"
        ) is not None:

            camera \
                .GetProjectionAttr() \
                .Set(
                    state[
                        "projection"
                    ]
                )

        if state.get(
            "focal_length"
        ) is not None:

            camera \
                .GetFocalLengthAttr() \
                .Set(
                    state[
                        "focal_length"
                    ]
                )

        if state.get(
            "horizontal_aperture"
        ) is not None:

            camera \
                .GetHorizontalApertureAttr() \
                .Set(
                    state[
                        "horizontal_aperture"
                    ]
                )

        if state.get(
            "vertical_aperture"
        ) is not None:

            camera \
                .GetVerticalApertureAttr() \
                .Set(
                    state[
                        "vertical_aperture"
                    ]
                )

        if state.get(
            "horizontal_aperture_offset"
        ) is not None:

            camera \
                .GetHorizontalApertureOffsetAttr() \
                .Set(
                    state[
                        "horizontal_aperture_offset"
                    ]
                )

        if state.get(
            "vertical_aperture_offset"
        ) is not None:

            camera \
                .GetVerticalApertureOffsetAttr() \
                .Set(
                    state[
                        "vertical_aperture_offset"
                    ]
                )

        if state.get(
            "clipping_range"
        ) is not None:

            camera \
                .GetClippingRangeAttr() \
                .Set(
                    state[
                        "clipping_range"
                    ]
                )

        if state.get(
            "clipping_planes"
        ) is not None:

            camera \
                .GetClippingPlanesAttr() \
                .Set(
                    state[
                        "clipping_planes"
                    ]
                )

        if state.get(
            "f_stop"
        ) is not None:

            camera \
                .GetFStopAttr() \
                .Set(
                    state[
                        "f_stop"
                    ]
                )

        if state.get(
            "focus_distance"
        ) is not None:

            camera \
                .GetFocusDistanceAttr() \
                .Set(
                    state[
                        "focus_distance"
                    ]
                )


    # ==================================================
    # DYNAMIC TARGET BOUNDS
    # ==================================================

    def compute_target_bounds(
        self,
        stage,
        target_path
    ):

        target_prim = (
            stage.GetPrimAtPath(
                target_path
            )
        )

        if (
            not target_prim
            or
            not target_prim.IsValid()
        ):

            raise RuntimeError(
                f"Camera target not found: "
                f"{target_path}"
            )

        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [
                UsdGeom.Tokens.default_,
                UsdGeom.Tokens.render,
                UsdGeom.Tokens.proxy,
            ],
            useExtentsHint=True
        )

        world_bound = (
            bbox_cache
            .ComputeWorldBound(
                target_prim
            )
        )

        aligned_box = (
            world_bound
            .ComputeAlignedBox()
        )

        minimum = (
            aligned_box.GetMin()
        )

        maximum = (
            aligned_box.GetMax()
        )

        center = (
            minimum + maximum
        ) * 0.5

        size = (
            maximum - minimum
        )

        largest_dimension = max(
            float(size[0]),
            float(size[1]),
            float(size[2])
        )

        if (
            not math.isfinite(
                largest_dimension
            )
            or
            largest_dimension <= 0.0
        ):

            raise RuntimeError(
                "Invalid target bounding box for "
                f"{target_path}: "
                f"largest_dimension="
                f"{largest_dimension}"
            )

        return {
            "path":
                target_path,

            "minimum":
                self._to_json_safe(
                    minimum
                ),

            "maximum":
                self._to_json_safe(
                    maximum
                ),

            "center":
                self._to_json_safe(
                    center
                ),

            "size":
                self._to_json_safe(
                    size
                ),

            "largest_dimension":
                float(
                    largest_dimension
                ),
        }


    # ==================================================
    # TARGET BOUNDING-BOX CORNERS
    # ==================================================

    def _target_bbox_corners(
        self,
        target_bounds
    ):

        minimum = target_bounds[
            "minimum"
        ]

        maximum = target_bounds[
            "maximum"
        ]

        corners = []

        for x in (
            minimum[0],
            maximum[0]
        ):

            for y in (
                minimum[1],
                maximum[1]
            ):

                for z in (
                    minimum[2],
                    maximum[2]
                ):

                    corners.append(
                        Gf.Vec3d(
                            float(x),
                            float(y),
                            float(z)
                        )
                    )

        return corners


    # ==================================================
    # NOMINAL STATE CACHE
    # ==================================================

    def _get_nominal_cache_key(
        self,
        stage,
        camera_prim
    ):

        return (
            id(stage),
            str(
                camera_prim.GetPath()
            )
        )


    def capture_nominal_state(
        self,
        stage,
        camera_path
    ):

        print("\n========================================")
        print("CAPTURE NOMINAL CAMERA STATE")
        print("========================================")

        camera_prim = (
            stage.GetPrimAtPath(
                camera_path
            )
        )

        if (
            not camera_prim
            or
            not camera_prim.IsValid()
        ):

            raise RuntimeError(
                f"Camera not found: "
                f"{camera_path}"
            )

        if (
            camera_prim.GetTypeName()
            !=
            "Camera"
        ):

            raise RuntimeError(
                "Configured prim is not "
                f"a Camera: {camera_path}"
            )

        cache_key = (
            self._get_nominal_cache_key(
                stage,
                camera_prim
            )
        )

        cached = (
            CameraManager
            ._nominal_state_cache
            .get(
                cache_key
            )
        )

        if cached is None:

            parent_prim = (
                camera_prim.GetParent()
            )

            camera_xform = (
                UsdGeom.Xformable(
                    camera_prim
                )
            )

            world_matrix = (
                camera_xform
                .ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
            )

            cached = {
                "camera_path":
                    str(
                        camera_prim
                        .GetPath()
                    ),

                "camera_xform":
                    self._read_xform_state(
                        camera_prim
                    ),

                "parent_path":
                    str(
                        parent_prim
                        .GetPath()
                    ),

                "parent_xform":
                    self._read_xform_state(
                        parent_prim
                    ),

                "world_position":
                    world_matrix
                    .ExtractTranslation(),

                "intrinsics":
                    self._read_camera_intrinsics(
                        camera_prim
                    ),
            }

            CameraManager \
                ._nominal_state_cache[
                    cache_key
                ] = cached

            print(
                f"✓ Captured: "
                f"{camera_path}"
            )

        else:

            print(
                f"✓ Already cached: "
                f"{camera_path}"
            )

        return cached


    # ==================================================
    # RESTORE NOMINAL CAMERA STATE
    # ==================================================

    def restore_nominal_state(
        self,
        stage,
        camera_path
    ):

        print("\n========================================")
        print("RESTORE NOMINAL CAMERA STATE")
        print("========================================")

        camera_prim = (
            stage.GetPrimAtPath(
                camera_path
            )
        )

        if (
            not camera_prim
            or
            not camera_prim.IsValid()
        ):

            raise RuntimeError(
                f"Camera not found: "
                f"{camera_path}"
            )

        cache_key = (
            self._get_nominal_cache_key(
                stage,
                camera_prim
            )
        )

        cached = (
            CameraManager
            ._nominal_state_cache
            .get(
                cache_key
            )
        )

        if cached is None:

            raise RuntimeError(
                "No nominal camera cache for: "
                f"{camera_path}"
            )

        self._restore_camera_intrinsics(
            camera_prim,
            cached.get(
                "intrinsics"
            )
        )

        self._restore_xform_state(
            camera_prim,
            cached.get(
                "camera_xform"
            )
        )

        parent_path = (
            cached.get(
                "parent_path"
            )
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

        print(
            "✓ Restored nominal state: "
            f"{camera_path}"
        )

        return True


    # ==================================================
    # SPHERICAL CAMERA POSITION
    # ==================================================

    def _spherical_position(
        self,
        center,
        distance,
        azimuth_deg,
        elevation_deg
    ):

        azimuth = math.radians(
            azimuth_deg
        )

        elevation = math.radians(
            elevation_deg
        )

        cos_elevation = math.cos(
            elevation
        )

        x = (
            float(center[0])
            +
            distance
            *
            cos_elevation
            *
            math.cos(
                azimuth
            )
        )

        y = (
            float(center[1])
            +
            distance
            *
            cos_elevation
            *
            math.sin(
                azimuth
            )
        )

        z = (
            float(center[2])
            +
            distance
            *
            math.sin(
                elevation
            )
        )

        return Gf.Vec3d(
            x,
            y,
            z
        )


    # ==================================================
    # CAMERA LOOK-AT
    # ==================================================

    def _choose_up_vector(
        self,
        stage,
        eye,
        target
    ):

        stage_up_axis = (
            UsdGeom.GetStageUpAxis(
                stage
            )
        )

        if (
            stage_up_axis
            ==
            UsdGeom.Tokens.z
        ):

            up = Gf.Vec3d(
                0.0,
                0.0,
                1.0
            )

            alternate_up = Gf.Vec3d(
                0.0,
                1.0,
                0.0
            )

        else:

            up = Gf.Vec3d(
                0.0,
                1.0,
                0.0
            )

            alternate_up = Gf.Vec3d(
                0.0,
                0.0,
                1.0
            )

        direction = (
            target - eye
        )

        direction_length = (
            direction.GetLength()
        )

        if direction_length <= 1e-9:

            raise RuntimeError(
                "Camera eye and target center "
                "are at the same location."
            )

        direction = (
            direction
            /
            direction_length
        )

        alignment = abs(
            Gf.Dot(
                direction,
                up
            )
        )

        if alignment > 0.98:

            up = alternate_up

        return up


    def _build_camera_world_matrix(
        self,
        stage,
        eye,
        target
    ):

        up = (
            self._choose_up_vector(
                stage,
                eye,
                target
            )
        )

        view_matrix = (
            Gf.Matrix4d(
                1.0
            )
        )

        view_matrix.SetLookAt(
            eye,
            target,
            up
        )

        camera_world_matrix = (
            view_matrix.GetInverse()
        )

        return camera_world_matrix


    # ==================================================
    # WORLD → LOCAL PARENT TRANSFORM
    # ==================================================

    def _world_to_parent_local(
        self,
        parent_prim,
        desired_world_matrix
    ):

        ancestor_prim = (
            parent_prim.GetParent()
        )

        if (
            not ancestor_prim
            or
            not ancestor_prim.IsValid()
            or
            ancestor_prim.IsPseudoRoot()
        ):

            return desired_world_matrix

        ancestor_xform = (
            UsdGeom.Xformable(
                ancestor_prim
            )
        )

        ancestor_world = (
            ancestor_xform
            .ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
        )

        local_matrix = (
            desired_world_matrix
            *
            ancestor_world.GetInverse()
        )

        return local_matrix


    # ==================================================
    # CLIPPING VALIDATION
    # ==================================================

    def _validate_clipping(
        self,
        camera_prim,
        eye,
        target_center,
        target_bounds,
        clipping_cfg
    ):

        camera = UsdGeom.Camera(
            camera_prim
        )

        clipping_range = (
            camera
            .GetClippingRangeAttr()
            .Get()
        )

        near_clip = float(
            clipping_range[0]
        )

        far_clip = float(
            clipping_range[1]
        )

        near_margin = float(
            clipping_cfg.get(
                "near_margin",
                0.0
            )
        )

        far_margin = float(
            clipping_cfg.get(
                "far_margin",
                0.0
            )
        )

        effective_near = (
            near_clip
            +
            near_margin
        )

        effective_far = (
            far_clip
            -
            far_margin
        )

        if effective_far <= effective_near:

            raise RuntimeError(
                "Invalid clipping validation policy: "
                "effective far plane must be greater "
                "than effective near plane."
            )


        forward = (
            target_center
            -
            eye
        )

        forward_length = (
            forward.GetLength()
        )

        if forward_length <= 1e-9:

            raise RuntimeError(
                "Cannot validate clipping because "
                "camera and target center coincide."
            )

        forward = (
            forward
            /
            forward_length
        )


        corners = (
            self._target_bbox_corners(
                target_bounds
            )
        )

        depths = []

        for corner in corners:

            relative = (
                corner
                -
                eye
            )

            depth = float(
                Gf.Dot(
                    relative,
                    forward
                )
            )

            depths.append(
                depth
            )


        min_target_depth = min(
            depths
        )

        max_target_depth = max(
            depths
        )


        near_pass = (
            min_target_depth
            >
            effective_near
        )

        far_pass = (
            max_target_depth
            <
            effective_far
        )

        overall_pass = (
            near_pass
            and
            far_pass
        )


        return {
            "enabled":
                True,

            "near_clip":
                near_clip,

            "far_clip":
                far_clip,

            "near_margin":
                near_margin,

            "far_margin":
                far_margin,

            "effective_near":
                effective_near,

            "effective_far":
                effective_far,

            "min_target_depth":
                float(
                    min_target_depth
                ),

            "max_target_depth":
                float(
                    max_target_depth
                ),

            "near_pass":
                bool(
                    near_pass
                ),

            "far_pass":
                bool(
                    far_pass
                ),

            "overall_pass":
                bool(
                    overall_pass
                ),
        }


    # ==================================================
    # IMAGE-SPACE FRAMING VALIDATION
    # ==================================================

    def _validate_framing(
        self,
        camera_prim,
        camera_world_matrix,
        target_bounds,
        framing_cfg
    ):
        """
        Project all 8 corners of the dynamic world-space
        target bounding box through the candidate camera.

        USD perspective cameras look down local -Z.

        Image coordinates returned here are normalized:

            u = 0 → left
            u = 1 → right

            v = 0 → top
            v = 1 → bottom
        """

        camera = UsdGeom.Camera(
            camera_prim
        )

        projection = (
            camera
            .GetProjectionAttr()
            .Get()
        )

        if projection != "perspective":

            raise RuntimeError(
                "Framing validation currently supports "
                "perspective cameras only."
            )


        focal_length = float(
            camera
            .GetFocalLengthAttr()
            .Get()
        )

        horizontal_aperture = float(
            camera
            .GetHorizontalApertureAttr()
            .Get()
        )

        vertical_aperture = float(
            camera
            .GetVerticalApertureAttr()
            .Get()
        )

        horizontal_offset = float(
            camera
            .GetHorizontalApertureOffsetAttr()
            .Get()
        )

        vertical_offset = float(
            camera
            .GetVerticalApertureOffsetAttr()
            .Get()
        )


        if focal_length <= 0.0:

            raise RuntimeError(
                "Camera focal length must be "
                "greater than zero."
            )

        if (
            horizontal_aperture <= 0.0
            or
            vertical_aperture <= 0.0
        ):

            raise RuntimeError(
                "Camera apertures must be "
                "greater than zero."
            )


        tan_half_horizontal = (
            horizontal_aperture
            /
            (
                2.0
                *
                focal_length
            )
        )

        tan_half_vertical = (
            vertical_aperture
            /
            (
                2.0
                *
                focal_length
            )
        )


        # Aperture offsets shift the optical center.
        horizontal_offset_ndc = (
            2.0
            *
            horizontal_offset
            /
            horizontal_aperture
        )

        vertical_offset_ndc = (
            2.0
            *
            vertical_offset
            /
            vertical_aperture
        )


        world_to_camera = (
            camera_world_matrix
            .GetInverse()
        )


        corners = (
            self._target_bbox_corners(
                target_bounds
            )
        )

        projected_points = []

        all_in_front = True


        for corner in corners:

            camera_point = (
                world_to_camera
                .Transform(
                    corner
                )
            )

            camera_x = float(
                camera_point[0]
            )

            camera_y = float(
                camera_point[1]
            )

            camera_z = float(
                camera_point[2]
            )


            # USD camera forward direction is -Z.
            depth = (
                -camera_z
            )


            if depth <= 1e-9:

                all_in_front = False

                projected_points.append(
                    {
                        "world":
                            self._to_json_safe(
                                corner
                            ),

                        "camera":
                            self._to_json_safe(
                                camera_point
                            ),

                        "depth":
                            float(
                                depth
                            ),

                        "u":
                            None,

                        "v":
                            None,
                    }
                )

                continue


            x_ndc = (
                camera_x
                /
                (
                    depth
                    *
                    tan_half_horizontal
                )
            )

            y_ndc = (
                camera_y
                /
                (
                    depth
                    *
                    tan_half_vertical
                )
            )


            # Account for aperture offsets.
            x_ndc -= (
                horizontal_offset_ndc
            )

            y_ndc -= (
                vertical_offset_ndc
            )


            u = (
                x_ndc + 1.0
            ) * 0.5

            # Convert camera-up coordinates to
            # conventional image coordinates:
            # v = 0 at top.
            v = (
                1.0 - y_ndc
            ) * 0.5


            projected_points.append(
                {
                    "world":
                        self._to_json_safe(
                            corner
                        ),

                    "camera":
                        self._to_json_safe(
                            camera_point
                        ),

                    "depth":
                        float(
                            depth
                        ),

                    "u":
                        float(
                            u
                        ),

                    "v":
                        float(
                            v
                        ),
                }
            )


        valid_points = [
            point
            for point
            in projected_points
            if (
                point["u"] is not None
                and
                point["v"] is not None
            )
        ]


        if (
            not all_in_front
            or
            len(valid_points) != 8
        ):

            return {
                "enabled":
                    True,

                "all_in_front":
                    False,

                "fully_visible":
                    False,

                "raw_rectangle":
                    None,

                "visible_rectangle":
                    None,

                "raw_occupancy":
                    None,

                "occupancy":
                    0.0,

                "min_occupancy":
                    float(
                        framing_cfg.get(
                            "min_occupancy",
                            0.0
                        )
                    ),

                "max_occupancy":
                    float(
                        framing_cfg.get(
                            "max_occupancy",
                            1.0
                        )
                    ),

                "require_fully_visible":
                    bool(
                        framing_cfg.get(
                            "require_fully_visible",
                            True
                        )
                    ),

                "visibility_pass":
                    False,

                "occupancy_pass":
                    False,

                "overall_pass":
                    False,

                "projected_corners":
                    projected_points,
            }


        u_values = [
            point["u"]
            for point
            in valid_points
        ]

        v_values = [
            point["v"]
            for point
            in valid_points
        ]


        min_u = min(
            u_values
        )

        max_u = max(
            u_values
        )

        min_v = min(
            v_values
        )

        max_v = max(
            v_values
        )


        raw_width = max(
            0.0,
            max_u - min_u
        )

        raw_height = max(
            0.0,
            max_v - min_v
        )

        raw_occupancy = (
            raw_width
            *
            raw_height
        )


        # Visible rectangle after clipping against
        # normalized image boundaries.
        visible_min_u = max(
            0.0,
            min_u
        )

        visible_max_u = min(
            1.0,
            max_u
        )

        visible_min_v = max(
            0.0,
            min_v
        )

        visible_max_v = min(
            1.0,
            max_v
        )


        visible_width = max(
            0.0,
            visible_max_u
            -
            visible_min_u
        )

        visible_height = max(
            0.0,
            visible_max_v
            -
            visible_min_v
        )

        visible_occupancy = (
            visible_width
            *
            visible_height
        )


        fully_visible = (
            min_u >= 0.0
            and
            max_u <= 1.0
            and
            min_v >= 0.0
            and
            max_v <= 1.0
        )


        require_fully_visible = bool(
            framing_cfg.get(
                "require_fully_visible",
                True
            )
        )

        min_occupancy = float(
            framing_cfg.get(
                "min_occupancy",
                0.0
            )
        )

        max_occupancy = float(
            framing_cfg.get(
                "max_occupancy",
                1.0
            )
        )


        if (
            min_occupancy < 0.0
            or
            min_occupancy > 1.0
        ):

            raise RuntimeError(
                "framing.min_occupancy must "
                "be between 0 and 1."
            )

        if (
            max_occupancy < 0.0
            or
            max_occupancy > 1.0
        ):

            raise RuntimeError(
                "framing.max_occupancy must "
                "be between 0 and 1."
            )

        if (
            max_occupancy
            <
            min_occupancy
        ):

            raise RuntimeError(
                "framing.max_occupancy must "
                "be >= framing.min_occupancy."
            )


        if require_fully_visible:

            visibility_pass = (
                fully_visible
            )

        else:

            visibility_pass = (
                visible_occupancy
                >
                0.0
            )


        occupancy_pass = (
            visible_occupancy
            >=
            min_occupancy
            and
            visible_occupancy
            <=
            max_occupancy
        )


        overall_pass = (
            all_in_front
            and
            visibility_pass
            and
            occupancy_pass
        )


        return {
            "enabled":
                True,

            "all_in_front":
                bool(
                    all_in_front
                ),

            "fully_visible":
                bool(
                    fully_visible
                ),

            "require_fully_visible":
                bool(
                    require_fully_visible
                ),

            "raw_rectangle": {
                "min_u":
                    float(
                        min_u
                    ),

                "max_u":
                    float(
                        max_u
                    ),

                "min_v":
                    float(
                        min_v
                    ),

                "max_v":
                    float(
                        max_v
                    ),

                "width":
                    float(
                        raw_width
                    ),

                "height":
                    float(
                        raw_height
                    ),
            },

            "visible_rectangle": {
                "min_u":
                    float(
                        visible_min_u
                    ),

                "max_u":
                    float(
                        visible_max_u
                    ),

                "min_v":
                    float(
                        visible_min_v
                    ),

                "max_v":
                    float(
                        visible_max_v
                    ),

                "width":
                    float(
                        visible_width
                    ),

                "height":
                    float(
                        visible_height
                    ),
            },

            "raw_occupancy":
                float(
                    raw_occupancy
                ),

            "occupancy":
                float(
                    visible_occupancy
                ),

            "min_occupancy":
                float(
                    min_occupancy
                ),

            "max_occupancy":
                float(
                    max_occupancy
                ),

            "visibility_pass":
                bool(
                    visibility_pass
                ),

            "occupancy_pass":
                bool(
                    occupancy_pass
                ),

            "overall_pass":
                bool(
                    overall_pass
                ),

            "projected_corners":
                projected_points,
        }


    # ==================================================
    # ADVANCED CAMERA RANDOMIZATION
    # ==================================================

    def randomize_existing_camera(
        self,
        stage,
        camera_path,
        target_path,
        camera_cfg,
        rng
    ):

        if rng is None:

            raise RuntimeError(
                "Camera randomization requires "
                "a dedicated RNG."
            )


        camera_prim = (
            stage.GetPrimAtPath(
                camera_path
            )
        )

        if (
            not camera_prim
            or
            not camera_prim.IsValid()
        ):

            raise RuntimeError(
                f"Camera not found: "
                f"{camera_path}"
            )

        if (
            camera_prim.GetTypeName()
            !=
            "Camera"
        ):

            raise RuntimeError(
                f"Prim is not a Camera: "
                f"{camera_path}"
            )


        # This implementation authors poses on the camera's parent.
        # Reject a shared scene ancestor before restoring or writing transforms.
        camera_parent = camera_prim.GetParent()
        target_prim = stage.GetPrimAtPath(target_path)
        if (
            not camera_parent
            or camera_parent.IsPseudoRoot()
            or (target_prim and target_prim.GetPath().HasPrefix(camera_parent.GetPath()))
        ):
            raise RuntimeError(
                f"Camera {camera_path} requires a dedicated parent rig; "
                f"moving parent {camera_parent.GetPath()} would also move "
                f"target {target_path}, or the parent is the stage root. "
                "Use a hierarchy such as /World/CameraRig/Camera."
            )

        self.capture_nominal_state(
            stage,
            camera_path
        )


        self.restore_nominal_state(
            stage,
            camera_path
        )


        # ==================================================
        # DYNAMIC TARGET GEOMETRY
        # ==================================================

        target_bounds = (
            self.compute_target_bounds(
                stage,
                target_path
            )
        )

        center_values = (
            target_bounds[
                "center"
            ]
        )

        center = Gf.Vec3d(
            float(
                center_values[0]
            ),
            float(
                center_values[1]
            ),
            float(
                center_values[2]
            )
        )

        target_size = float(
            target_bounds[
                "largest_dimension"
            ]
        )


        # ==================================================
        # DISTANCE POLICY
        # ==================================================

        distance_cfg = (
            camera_cfg.get(
                "distance",
                {}
            )
        )

        distance_mode = (
            distance_cfg.get(
                "mode",
                "relative_to_target"
            )
        )

        if distance_mode == "absolute_m":
            min_m, max_m = distance_cfg.get("min"), distance_cfg.get("max")
            if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (min_m, max_m)) or max_m < min_m:
                raise RuntimeError("Absolute camera distance requires finite positive min <= max metres")
            if not math.isfinite(target_size) or target_size <= 0:
                raise RuntimeError("Absolute camera distance requires positive finite target bounds")
            min_scale, max_scale = min_m / target_size, max_m / target_size
        elif distance_mode == "relative_to_target":
            min_scale = float(distance_cfg.get("min_scale", 1.5))
            max_scale = float(distance_cfg.get("max_scale", 4.0))
            if not math.isfinite(min_scale) or not math.isfinite(max_scale) or min_scale <= 0 or max_scale < min_scale:
                raise RuntimeError("Camera distance requires finite positive min_scale <= max_scale")
        else:
            raise RuntimeError(f"Unsupported camera distance mode: {distance_mode}")


        # ==================================================
        # AZIMUTH POLICY
        # ==================================================

        azimuth_cfg = (
            camera_cfg.get(
                "azimuth_deg",
                {}
            )
        )

        azimuth_min = float(
            azimuth_cfg.get(
                "min",
                -180.0
            )
        )

        azimuth_max = float(
            azimuth_cfg.get(
                "max",
                180.0
            )
        )

        if (
            azimuth_max
            <
            azimuth_min
        ):

            raise RuntimeError(
                "azimuth_deg.max must "
                "be >= azimuth_deg.min."
            )


        # ==================================================
        # ELEVATION POLICY
        # ==================================================

        elevation_cfg = (
            camera_cfg.get(
                "elevation_deg",
                {}
            )
        )

        elevation_min = float(
            elevation_cfg.get(
                "min",
                -35.0
            )
        )

        elevation_max = float(
            elevation_cfg.get(
                "max",
                45.0
            )
        )

        if (
            elevation_max
            <
            elevation_min
        ):

            raise RuntimeError(
                "elevation_deg.max must "
                "be >= elevation_deg.min."
            )


        # ==================================================
        # VALIDATION POLICY
        # ==================================================

        validation_cfg = (
            camera_cfg.get(
                "validation",
                {}
            )
        )

        validation_enabled = bool(
            validation_cfg.get(
                "enabled",
                False
            )
        )

        max_attempts = int(
            validation_cfg.get(
                "max_attempts",
                1
            )
        )

        if max_attempts < 1:

            raise RuntimeError(
                "Camera validation max_attempts "
                "must be at least 1."
            )


        clipping_cfg = (
            validation_cfg.get(
                "clipping",
                {}
            )
        )

        clipping_enabled = (
            validation_enabled
            and
            bool(
                clipping_cfg.get(
                    "enabled",
                    False
                )
            )
        )


        framing_cfg = (
            validation_cfg.get(
                "framing",
                {}
            )
        )

        framing_enabled = (
            validation_enabled
            and
            bool(
                framing_cfg.get(
                    "enabled",
                    False
                )
            )
        )


        # ==================================================
        # SAMPLE → VALIDATE → ACCEPT
        # ==================================================

        accepted = False

        accepted_attempt = None

        accepted_eye = None

        accepted_distance = None

        accepted_distance_scale = None

        accepted_azimuth = None

        accepted_elevation = None

        accepted_clipping_report = None

        accepted_framing_report = None

        accepted_camera_world_matrix = None

        attempt_history = []


        for attempt in range(
            1,
            max_attempts + 1
        ):

            distance_scale = rng.uniform(
                min_scale,
                max_scale
            )

            distance = (
                target_size
                *
                distance_scale
            )

            azimuth_deg = rng.uniform(
                azimuth_min,
                azimuth_max
            )

            elevation_deg = rng.uniform(
                elevation_min,
                elevation_max
            )


            eye = (
                self._spherical_position(
                    center=center,
                    distance=distance,
                    azimuth_deg=
                        azimuth_deg,
                    elevation_deg=
                        elevation_deg
                )
            )


            candidate_world_matrix = (
                self._build_camera_world_matrix(
                    stage,
                    eye,
                    center
                )
            )


            candidate_pass = True

            clipping_report = None

            framing_report = None


            # ------------------------------------------
            # CLIPPING CHECK
            # ------------------------------------------

            if clipping_enabled:

                clipping_report = (
                    self._validate_clipping(
                        camera_prim=
                            camera_prim,

                        eye=
                            eye,

                        target_center=
                            center,

                        target_bounds=
                            target_bounds,

                        clipping_cfg=
                            clipping_cfg
                    )
                )

                candidate_pass = (
                    candidate_pass
                    and
                    clipping_report[
                        "overall_pass"
                    ]
                )


            # ------------------------------------------
            # FRAMING CHECK
            # ------------------------------------------

            if framing_enabled:

                framing_report = (
                    self._validate_framing(
                        camera_prim=
                            camera_prim,

                        camera_world_matrix=
                            candidate_world_matrix,

                        target_bounds=
                            target_bounds,

                        framing_cfg=
                            framing_cfg
                    )
                )

                candidate_pass = (
                    candidate_pass
                    and
                    framing_report[
                        "overall_pass"
                    ]
                )


            attempt_record = {
                "attempt":
                    int(
                        attempt
                    ),

                "distance_scale":
                    float(
                        distance_scale
                    ),

                "distance":
                    float(
                        distance
                    ),

                "azimuth_deg":
                    float(
                        azimuth_deg
                    ),

                "elevation_deg":
                    float(
                        elevation_deg
                    ),

                "position":
                    self._to_json_safe(
                        eye
                    ),

                "clipping":
                    clipping_report,

                "framing":
                    framing_report,

                "accepted":
                    bool(
                        candidate_pass
                    ),
            }

            attempt_history.append(
                attempt_record
            )


            print(
                "\nCamera candidate "
                f"{attempt}/{max_attempts}"
            )

            print(
                "  Distance scale : "
                f"{distance_scale:.6f}"
            )

            print(
                "  Distance       : "
                f"{distance:.6f}"
            )

            print(
                "  Azimuth        : "
                f"{azimuth_deg:.6f} deg"
            )

            print(
                "  Elevation      : "
                f"{elevation_deg:.6f} deg"
            )


            if clipping_enabled:

                print(
                    "  Target depth   : "
                    f"{clipping_report['min_target_depth']:.6f}"
                    " → "
                    f"{clipping_report['max_target_depth']:.6f}"
                )

                print(
                    "  Allowed depth  : "
                    f"{clipping_report['effective_near']:.6f}"
                    " → "
                    f"{clipping_report['effective_far']:.6f}"
                )

                print(
                    "  Clipping PASS  : "
                    f"{clipping_report['overall_pass']}"
                )


            if framing_enabled:

                occupancy = (
                    framing_report[
                        "occupancy"
                    ]
                )

                print(
                    "  Occupancy      : "
                    f"{occupancy:.6f}"
                )

                print(
                    "  Allowed occup. : "
                    f"{framing_report['min_occupancy']:.6f}"
                    " → "
                    f"{framing_report['max_occupancy']:.6f}"
                )

                print(
                    "  Fully visible  : "
                    f"{framing_report['fully_visible']}"
                )

                print(
                    "  Visibility PASS: "
                    f"{framing_report['visibility_pass']}"
                )

                print(
                    "  Occupancy PASS : "
                    f"{framing_report['occupancy_pass']}"
                )

                print(
                    "  Framing PASS   : "
                    f"{framing_report['overall_pass']}"
                )


            if candidate_pass:

                accepted = True

                accepted_attempt = (
                    attempt
                )

                accepted_eye = (
                    eye
                )

                accepted_distance = (
                    distance
                )

                accepted_distance_scale = (
                    distance_scale
                )

                accepted_azimuth = (
                    azimuth_deg
                )

                accepted_elevation = (
                    elevation_deg
                )

                accepted_clipping_report = (
                    clipping_report
                )

                accepted_framing_report = (
                    framing_report
                )

                accepted_camera_world_matrix = (
                    candidate_world_matrix
                )

                break


        if not accepted:

            raise RuntimeError(
                "Unable to generate a valid camera "
                f"viewpoint after {max_attempts} attempts. "
                "Review camera distance, angular ranges, "
                "clipping policy, or framing policy."
            )


        # ==================================================
        # AUTHOR ACCEPTED CAMERA POSE
        # ==================================================

        parent_prim = (
            camera_prim.GetParent()
        )

        if (
            not parent_prim
            or
            not parent_prim.IsValid()
        ):

            raise RuntimeError(
                "Camera has no valid parent "
                f"Xform: {camera_path}"
            )


        parent_local_matrix = (
            self._world_to_parent_local(
                parent_prim,
                accepted_camera_world_matrix
            )
        )


        self._set_single_transform(
            parent_prim,
            parent_local_matrix
        )


        # ==================================================
        # FINAL CAMERA STATE
        # ==================================================

        final_camera_xform = (
            UsdGeom.Xformable(
                camera_prim
            )
        )

        final_world_matrix = (
            final_camera_xform
            .ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
        )

        final_world_position = (
            final_world_matrix
            .ExtractTranslation()
        )


        intrinsics = (
            self._read_camera_intrinsics(
                camera_prim
            )
        )


        # ==================================================
        # METADATA RECORD
        # ==================================================

        validation_record = {

            "enabled":
                validation_enabled,

            "max_attempts":
                max_attempts,

            "attempts_used":
                int(
                    accepted_attempt
                ),

            "accepted":
                True,

            "clipping":
                accepted_clipping_report,

            "framing":
                accepted_framing_report,

            "attempt_history":
                attempt_history,
        }


        record = {
            "strategy":
                "engineering_constrained",

            "camera_path":
                camera_path,

            "pose_prim":
                str(
                    parent_prim
                    .GetPath()
                ),

            "target_path":
                target_path,

            "target":
                target_bounds,

            "distance_mode":
                distance_mode,

            **({"requested_distance": dict(distance_cfg)} if distance_mode == "absolute_m" else {}),

            "distance_scale":
                float(
                    accepted_distance_scale
                ),

            "distance":
                float(
                    accepted_distance
                ),

            "azimuth_deg":
                float(
                    accepted_azimuth
                ),

            "elevation_deg":
                float(
                    accepted_elevation
                ),

            "position":
                self._to_json_safe(
                    final_world_position
                ),

            "look_at":
                self._to_json_safe(
                    center
                ),

            "intrinsics_mode":
                "fixed_nominal",

            "intrinsics":
                self._to_json_safe(
                    intrinsics
                ),

            "validation":
                validation_record,
        }


        return record


    # ==================================================
    # CAMERA INSPECTION
    # ==================================================

    def inspect_camera(
        self,
        stage,
        camera_path,
        target_path=None
    ):

        camera_prim = (
            stage.GetPrimAtPath(
                camera_path
            )
        )

        if (
            not camera_prim
            or
            not camera_prim.IsValid()
        ):

            raise RuntimeError(
                f"Camera not found: "
                f"{camera_path}"
            )


        camera_xform = (
            UsdGeom.Xformable(
                camera_prim
            )
        )

        world_matrix = (
            camera_xform
            .ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
        )


        parent_prim = (
            camera_prim.GetParent()
        )


        report = {
            "camera_path":
                camera_path,

            "world_position":
                self._to_json_safe(
                    world_matrix
                    .ExtractTranslation()
                ),

            "camera_xform":
                self._to_json_safe(
                    self._read_xform_state(
                        camera_prim
                    )
                ),

            "parent_path":
                str(
                    parent_prim
                    .GetPath()
                ),

            "parent_xform":
                self._to_json_safe(
                    self._read_xform_state(
                        parent_prim
                    )
                ),

            "intrinsics":
                self._to_json_safe(
                    self._read_camera_intrinsics(
                        camera_prim
                    )
                ),
        }


        if target_path:

            report[
                "target"
            ] = (
                self.compute_target_bounds(
                    stage,
                    target_path
                )
            )


        return report
