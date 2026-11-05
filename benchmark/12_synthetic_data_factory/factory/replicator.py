import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import carb
import omni.kit.app
import omni.kit.viewport.utility as vp_utils
import omni.replicator.core as rep
import omni.usd

from pxr import UsdRender


class ReplicatorManager:

    def __init__(self, config):

        self.config = config

        self.initialized = False

        self.render_product = None
        self.render_product_path = None

        self.writer = None

        self.bbox_annotator = None
        self.rgb_annotator = None
        self.seg_annotator = None
        self.depth_annotator = None

        self.output_dir = None

        self.width = None
        self.height = None

        # Last resolution set, so _lock_viewport can skip a no-op call
        # (each repeat call leaked an RTX resource descriptor).
        self._last_viewport_resolution = None

        # --------------------------------------------------
        # Renderer configuration
        # --------------------------------------------------

        renderer_cfg = self.config.get(
            "renderer",
            {}
        )

        self.renderer_mode = renderer_cfg.get(
            "mode",
            "realtime"
        )

        realtime_cfg = renderer_cfg.get(
            "realtime",
            {}
        )

        pathtraced_cfg = renderer_cfg.get(
            "pathtraced",
            {}
        )

        self.realtime_renderer = realtime_cfg.get(
            "renderer",
            "RealTimePathTracing"
        )

        self.pathtraced_renderer = pathtraced_cfg.get(
            "renderer",
            "PathTracing"
        )

        self.pathtracing_spp = int(
            pathtraced_cfg.get(
                "samples_per_pixel",
                128
            )
        )

        self.pathtracing_denoiser = bool(
            pathtraced_cfg.get(
                "denoiser",
                False
            )
        )

        self.pathtracing_max_bounces = int(
            pathtraced_cfg.get(
                "max_bounces",
                4
            )
        )

        # --------------------------------------------------
        # Kit interfaces
        # --------------------------------------------------

        self.app = omni.kit.app.get_app()

        self.settings = (
            carb.settings.get_settings()
        )

        # --------------------------------------------------
        # Capture extension classes
        # --------------------------------------------------

        self.capture_extension_class = None
        self.capture_options_class = None
        self.capture_render_preset_class = None


    # ==================================================
    # APP UPDATE
    # ==================================================

    def _update(
        self,
        count=1
    ):

        for _ in range(count):

            self.app.update()


    # ==================================================
    # INITIALIZE
    # ==================================================

    def initialize(
        self,
        camera_path
    ):

        if self.initialized:

            return

        print(
            "\n========================================"
        )

        print(
            "Initializing Replicator"
        )

        print(
            "========================================"
        )

        # --------------------------------------------------
        # Output directory
        # --------------------------------------------------

        project_root = self.config.get(
            "project"
        )["root"]

        output_cfg = self.config.get(
            "output"
        )

        self.output_dir = os.path.join(
            project_root,
            output_cfg["directory"],
            "dataset"
        )

        os.makedirs(
            self.output_dir,
            exist_ok=True
        )

        # --------------------------------------------------
        # Resolution
        # --------------------------------------------------

        self.width = int(
            self.config.get(
                "camera"
            )[
                "resolution"
            ][
                "width"
            ]
        )

        self.height = int(
            self.config.get(
                "camera"
            )[
                "resolution"
            ][
                "height"
            ]
        )

        print(
            f"Resolution: "
            f"{self.width}x{self.height}"
        )

        print(
            f"Output: "
            f"{self.output_dir}"
        )

        # --------------------------------------------------
        # Sensor configuration
        # --------------------------------------------------

        dataset_cfg = self.config.get(
            "dataset",
            {}
        )

        sensors_cfg = dataset_cfg.get(
            "sensors",
            {}
        )

        # --------------------------------------------------
        # ONE shared RenderProduct
        #
        # Counterfactual contract:
        #
        # SAME:
        # scene
        # camera
        # resolution
        # RenderProduct
        #
        # DIFFERENT:
        # renderer only
        # --------------------------------------------------

        render_product_name = (
            "FactoryCounterfactualTwin"
            if self.renderer_mode == "counterfactual"
            else
            "FactoryRenderProduct"
        )

        self.render_product = (
            rep.create.render_product(
                camera_path,
                (
                    self.width,
                    self.height
                ),
                name=render_product_name
            )
        )

        self._update(
            20
        )

        # --------------------------------------------------
        # Resolve exact RenderProduct USD path
        # --------------------------------------------------

        stage = (
            omni.usd.get_context()
            .get_stage()
        )

        if stage is None:

            raise RuntimeError(
                "No USD stage available while "
                "initializing Replicator."
            )

        render_product_matches = []

        for prim in stage.Traverse():

            if (
                prim.GetTypeName()
                ==
                "RenderProduct"
            ):

                if (
                    prim.GetName()
                    ==
                    render_product_name
                ):

                    render_product_matches.append(
                        str(
                            prim.GetPath()
                        )
                    )

        if len(
            render_product_matches
        ) != 1:

            raise RuntimeError(
                "Expected exactly one factory "
                f"RenderProduct named "
                f"{render_product_name}, "
                f"found: "
                f"{render_product_matches}"
            )

        self.render_product_path = (
            render_product_matches[0]
        )

        print(
            "✓ Render product created"
        )

        print(
            "  "
            f"{self.render_product_path}"
        )

        # --------------------------------------------------
        # Validate shared RenderProduct
        # --------------------------------------------------

        self._validate_render_product(
            camera_path
        )

        # --------------------------------------------------
        # RGB Writer
        #
        # Single-renderer modes retain BasicWriter.
        #
        # Counterfactual mode does NOT attach BasicWriter.
        # Kit Capture explicitly generates RT and PT images.
        # --------------------------------------------------

        if (
            self.renderer_mode
            !=
            "counterfactual"
        ):

            self.writer = (
                rep.WriterRegistry.get(
                    "BasicWriter"
                )
            )

            self.writer.initialize(
                output_dir=self.output_dir,
                rgb=True
            )

            self.writer.attach(
                [
                    self.render_product
                ]
            )

            print(
                "✓ RGB writer initialized"
            )

        else:

            self.writer = None

            print(
                "✓ BasicWriter disabled "
                "in counterfactual mode"
            )

            print(
                "  RT/PT RGB will be "
                "captured explicitly"
            )

        # --------------------------------------------------
        # Bounding-box annotator
        # --------------------------------------------------

        if sensors_cfg.get(
            "bounding_box_2d",
            False
        ):

            self.bbox_annotator = (
                rep.AnnotatorRegistry
                .get_annotator(
                    "bounding_box_2d_tight"
                )
            )

            self.bbox_annotator.attach(
                [
                    self.render_product
                ]
            )

            print(
                "✓ BoundingBox2DTight "
                "annotator attached"
            )

        else:

            print(
                "BoundingBox2DTight "
                "annotator disabled"
            )

        # --------------------------------------------------
        # RGB annotator
        #
        # Used for QA previews such as bbox preview.
        # --------------------------------------------------

        if sensors_cfg.get(
            "rgb",
            False
        ):

            self.rgb_annotator = (
                rep.AnnotatorRegistry
                .get_annotator(
                    "rgb"
                )
            )

            self.rgb_annotator.attach(
                [
                    self.render_product
                ]
            )

            print(
                "✓ RGB annotator attached"
            )

        else:

            print(
                "RGB annotator disabled"
            )

        # --------------------------------------------------
        # Semantic segmentation
        # --------------------------------------------------

        if sensors_cfg.get(
            "semantic_segmentation",
            False
        ):

            self.seg_annotator = (
                rep.AnnotatorRegistry
                .get_annotator(
                    "semantic_segmentation",
                    init_params={
                        "colorize": True
                    }
                )
            )

            self.seg_annotator.attach(
                [
                    self.render_product
                ]
            )

            print(
                "✓ Semantic segmentation "
                "annotator attached"
            )

        else:

            print(
                "Semantic segmentation "
                "annotator disabled"
            )

        # --------------------------------------------------
        # Depth
        # --------------------------------------------------

        if sensors_cfg.get(
            "depth",
            False
        ):

            self.depth_annotator = (
                rep.AnnotatorRegistry
                .get_annotator(
                    "distance_to_camera"
                )
            )

            self.depth_annotator.attach(
                [
                    self.render_product
                ]
            )

            print(
                "✓ Depth annotator attached"
            )

        else:

            print(
                "Depth annotator disabled"
            )

        # --------------------------------------------------
        # Counterfactual capture support
        # --------------------------------------------------

        if (
            self.renderer_mode
            ==
            "counterfactual"
        ):

            self._initialize_capture_extension()

        self.initialized = True


    # ==================================================
    # VALIDATE SHARED RENDER PRODUCT
    # ==================================================

    def _validate_render_product(
        self,
        expected_camera_path
    ):

        stage = (
            omni.usd.get_context()
            .get_stage()
        )

        if stage is None:

            raise RuntimeError(
                "No USD stage available."
            )

        prim = stage.GetPrimAtPath(
            self.render_product_path
        )

        if not prim.IsValid():

            raise RuntimeError(
                "Invalid RenderProduct: "
                f"{self.render_product_path}"
            )

        product = UsdRender.Product(
            prim
        )

        camera_targets = [
            str(
                target
            )
            for target
            in (
                product
                .GetCameraRel()
                .GetTargets()
            )
        ]

        resolution = (
            product
            .GetResolutionAttr()
            .Get()
        )

        if (
            expected_camera_path
            not in camera_targets
        ):

            raise RuntimeError(
                "RenderProduct camera mismatch. "
                f"Expected {expected_camera_path}, "
                f"got {camera_targets}"
            )

        if resolution is None:

            raise RuntimeError(
                "RenderProduct has no resolution."
            )

        actual_resolution = [
            int(
                resolution[0]
            ),
            int(
                resolution[1]
            )
        ]

        expected_resolution = [
            self.width,
            self.height
        ]

        if (
            actual_resolution
            !=
            expected_resolution
        ):

            raise RuntimeError(
                "RenderProduct resolution mismatch. "
                f"Expected {expected_resolution}, "
                f"got {actual_resolution}"
            )

        print(
            "✓ RenderProduct validation passed"
        )

        print(
            "  Camera:"
        )

        print(
            f"    {camera_targets}"
        )

        print(
            "  Resolution:"
        )

        print(
            f"    {actual_resolution}"
        )


    # ==================================================
    # INITIALIZE KIT CAPTURE
    # ==================================================

    def _initialize_capture_extension(
        self
    ):

        print(
            "\n========================================"
        )

        print(
            "Initializing Counterfactual Capture"
        )

        print(
            "========================================"
        )

        extension_manager = (
            self.app
            .get_extension_manager()
        )

        extension_manager.set_extension_enabled_immediate(
            "omni.kit.capture.viewport",
            True
        )

        self._update(
            20
        )

        from omni.kit.capture.viewport import (
            CaptureExtension,
            CaptureOptions,
            CaptureRenderPreset,
        )

        self.capture_extension_class = (
            CaptureExtension
        )

        self.capture_options_class = (
            CaptureOptions
        )

        self.capture_render_preset_class = (
            CaptureRenderPreset
        )

        print(
            "✓ omni.kit.capture.viewport enabled"
        )

        print(
            "Counterfactual pair:"
        )

        print(
            f"  Side A: "
            f"{self.realtime_renderer}"
        )

        print(
            f"  Side B: "
            f"{self.pathtraced_renderer}"
        )

        print(
            f"  PT SPP : "
            f"{self.pathtracing_spp}"
        )

        print(
            f"  PT denoiser: "
            f"{self.pathtracing_denoiser}"
        )

        print(
            f"  PT max bounces: "
            f"{self.pathtracing_max_bounces}"
        )


    # ==================================================
    # LOCK COMMON VIEWPORT STATE
    # ==================================================

    def _lock_viewport(
        self,
        camera_path
    ):

        self.settings.set(
            "/app/renderer/resolution/width",
            self.width
        )

        self.settings.set(
            "/app/renderer/resolution/height",
            self.height
        )

        viewport = (
            vp_utils.get_active_viewport()
        )

        if viewport is None:

            raise RuntimeError(
                "No active viewport available "
                "for counterfactual capture."
            )

        target_resolution = (
            self.width,
            self.height
        )

        if (
            target_resolution
            != self._last_viewport_resolution
        ):

            viewport.set_texture_resolution(
                target_resolution
            )

            self._last_viewport_resolution = (
                target_resolution
            )

        viewport.camera_path = (
            camera_path
        )

        self._update(
            20
        )

        return viewport


    # ==================================================
    # WAIT FOR CAPTURE
    # ==================================================

    def _wait_for_capture_done(
        self,
        capture,
        maximum_updates=1000
    ):

        for update_number in range(
            maximum_updates
        ):

            self._update()

            if capture.done:

                return (
                    update_number
                    +
                    1
                )

        raise RuntimeError(
            "Capture did not reach "
            "done state."
        )


    # ==================================================
    # WAIT FOR NEW PNG
    # ==================================================

    def _wait_for_png(
        self,
        directory,
        previous_files,
        maximum_updates=300
    ):

        directory = Path(
            directory
        )

        for update_number in range(
            maximum_updates
        ):

            self._update()

            current_files = set(
                directory.glob(
                    "*.png"
                )
            )

            new_files = (
                current_files
                -
                previous_files
            )

            if new_files:

                ordered = sorted(
                    new_files,
                    key=lambda item:
                        item.stat().st_mtime
                )

                return (
                    ordered[-1],
                    update_number + 1
                )

            time.sleep(
                0.01
            )

        return (
            None,
            maximum_updates
        )


    # ==================================================
    # NORMALIZE KIT CAPTURE FILE
    # ==================================================

    @staticmethod
    def _normalize_capture_file(
        source,
        destination
    ):

        source = os.path.abspath(
            str(source)
        )

        destination = os.path.abspath(
            str(destination)
        )

        # Kit may theoretically already produce
        # our desired filename.

        if source == destination:

            return destination

        if os.path.exists(
            destination
        ):

            os.remove(
                destination
            )

        # Kit writes the source at 0600, unlike everything else here.
        #
        # MOVE, do not copy.
        #
        # Example:
        #
        # rgb_rt_00001_LdrColor.png
        #
        # becomes:
        #
        # rgb_rt_0000.png

        shutil.move(
            source,
            destination
        )

        # match everything else in the dataset dir
        os.chmod(
            destination,
            0o660
        )

        return destination


    # ==================================================
    # CAPTURE ONE RENDERER SIDE
    # ==================================================

    def _capture_renderer_side(
        self,
        frame_id,
        camera_path,
        label,
        renderer_mode,
        capture_preset,
        output_name,
        path_trace_spp=None
    ):

        print(
            "\n----------------------------------------"
        )

        print(
            label
        )

        print(
            "----------------------------------------"
        )

        # --------------------------------------------------
        # Select renderer
        # --------------------------------------------------

        self.settings.set(
            "/rtx/rendermode",
            renderer_mode
        )

        self.settings.set(
            "/renderer/multiGpu/enabled",
            False
        )

        # --------------------------------------------------
        # PathTracing quality
        # --------------------------------------------------

        if (
            renderer_mode
            ==
            self.pathtraced_renderer
        ):

            self.settings.set(
                "/rtx/pathtracing/"
                "optixDenoiser/enabled",
                self.pathtracing_denoiser
            )

            self.settings.set(
                "/rtx/pathtracing/spp",
                self.pathtracing_spp
            )

            self.settings.set(
                "/rtx/pathtracing/totalSpp",
                self.pathtracing_spp
            )

            self.settings.set(
                "/rtx/pathtracing/maxBounces",
                self.pathtracing_max_bounces
            )

        # --------------------------------------------------
        # Lock camera and resolution
        # --------------------------------------------------

        viewport = (
            self._lock_viewport(
                camera_path
            )
        )

        print(
            "Renderer:"
        )

        print(
            "  "
            f"{self.settings.get('/rtx/rendermode')}"
        )

        print(
            "Viewport camera:"
        )

        print(
            "  "
            f"{viewport.camera_path}"
        )

        print(
            "RenderProduct:"
        )

        print(
            "  "
            f"{self.render_product_path}"
        )

        # --------------------------------------------------
        # Validate before capture
        # --------------------------------------------------

        self._validate_render_product(
            camera_path
        )

        # --------------------------------------------------
        # Capture configuration
        # --------------------------------------------------

        capture = (
            self.capture_extension_class
            .get_instance()
        )

        options = (
            self.capture_options_class()
        )

        options.camera = (
            camera_path
        )

        # Flat dataset directory.

        options.output_folder = (
            self.output_dir
        )

        # Example:
        # rgb_rt_0000
        # rgb_pt_0000

        options.file_name = (
            output_name
        )

        options.file_type = (
            ".png"
        )

        options.render_preset = (
            capture_preset
        )

        options.render_product = (
            self.render_product_path
        )

        options.res_width = (
            self.width
        )

        options.res_height = (
            self.height
        )

        options.overwrite_existing_frames = (
            True
        )

        if (
            path_trace_spp
            is not None
        ):

            options.path_trace_spp = (
                path_trace_spp
            )

        capture.options = (
            options
        )

        # --------------------------------------------------
        # Snapshot PNG files that already exist
        # --------------------------------------------------

        output_path = Path(
            self.output_dir
        )

        previous_files = set(
            output_path.glob(
                "*.png"
            )
        )

        # --------------------------------------------------
        # Start capture
        # --------------------------------------------------

        started = (
            capture.start()
        )

        print(
            "capture.start():",
            started
        )

        if not started:

            raise RuntimeError(
                f"{label}: "
                "capture.start() failed."
            )

        # --------------------------------------------------
        # Wait for capture completion
        # --------------------------------------------------

        done_updates = (
            self._wait_for_capture_done(
                capture
            )
        )

        print(
            "capture.done after:",
            done_updates
        )

        # --------------------------------------------------
        # Wait for native Kit PNG
        # --------------------------------------------------

        generated_path, flush_updates = (
            self._wait_for_png(
                self.output_dir,
                previous_files
            )
        )

        if generated_path is None:

            raise RuntimeError(
                f"{label}: "
                "PNG never appeared."
            )

        print(
            "PNG flush updates:",
            flush_updates
        )

        # --------------------------------------------------
        # Normalize filename
        #
        # Native Kit example:
        #
        # rgb_rt_00001_LdrColor.png
        #
        # Canonical dataset name:
        #
        # rgb_rt_0000.png
        # --------------------------------------------------

        normalized_path = (
            output_path
            /
            f"{output_name}.png"
        )

        normalized_path = (
            self._normalize_capture_file(
                generated_path,
                normalized_path
            )
        )

        self._update(
            10
        )

        # --------------------------------------------------
        # Validate AFTER capture
        # --------------------------------------------------

        self._validate_render_product(
            camera_path
        )

        if not os.path.exists(
            normalized_path
        ):

            raise RuntimeError(
                "Expected capture file missing: "
                f"{normalized_path}"
            )

        print(
            "✓ Saved:"
        )

        print(
            "  "
            f"{normalized_path}"
        )

        return (
            normalized_path
        )


    # ==================================================
    # CAPTURE COUNTERFACTUAL PAIR
    # ==================================================

    def _capture_counterfactual_pair(
        self,
        frame_id,
        camera_path
    ):

        print(
            "\n========================================"
        )

        print(
            f"COUNTERFACTUAL PAIR — FRAME {frame_id}"
        )

        print(
            "========================================"
        )

        print(
            "Scene state is frozen."
        )

        print(
            "No randomization occurs inside "
            "the renderer pair."
        )

        # --------------------------------------------------
        # SIDE A
        # RTX REAL-TIME 2.0
        # --------------------------------------------------

        realtime_path = (
            self._capture_renderer_side(
                frame_id=frame_id,

                camera_path=camera_path,

                label=(
                    "SIDE A — "
                    "RTX REAL-TIME 2.0"
                ),

                renderer_mode=(
                    self.realtime_renderer
                ),

                capture_preset=(
                    self.capture_render_preset_class
                    .REAL_TIME_PATHTRACING
                ),

                output_name=(
                    f"rgb_rt_{frame_id:04d}"
                ),

                path_trace_spp=None
            )
        )

        # --------------------------------------------------
        # COUNTERFACTUAL LOCK
        # --------------------------------------------------

        print(
            "\nCOUNTERFACTUAL LOCK"
        )

        print(
            "Only renderer changes below this point."
        )

        # --------------------------------------------------
        # SIDE B
        # RTX INTERACTIVE PATHTRACING
        # --------------------------------------------------

        pathtraced_path = (
            self._capture_renderer_side(
                frame_id=frame_id,

                camera_path=camera_path,

                label=(
                    "SIDE B — "
                    "RTX INTERACTIVE PATHTRACING"
                ),

                renderer_mode=(
                    self.pathtraced_renderer
                ),

                capture_preset=(
                    self.capture_render_preset_class
                    .PATH_TRACE
                ),

                output_name=(
                    f"rgb_pt_{frame_id:04d}"
                ),

                path_trace_spp=(
                    self.pathtracing_spp
                )
            )
        )

        # --------------------------------------------------
        # Restore Real-Time for next frame
        # --------------------------------------------------

        self.settings.set(
            "/rtx/rendermode",
            self.realtime_renderer
        )

        self._update(
            10
        )

        restored_renderer = (
            self.settings.get(
                "/rtx/rendermode"
            )
        )

        print(
            "\nRenderer restored:"
        )

        print(
            "  "
            f"{restored_renderer}"
        )

        if (
            restored_renderer
            !=
            self.realtime_renderer
        ):

            raise RuntimeError(
                "Failed to restore "
                "Real-Time renderer."
            )

        # --------------------------------------------------
        # Pair manifest
        # --------------------------------------------------

        pair_manifest = {

            "frame_id":
                frame_id,

            "counterfactual":
                True,

            "render_product":
                self.render_product_path,

            "camera":
                camera_path,

            "resolution": [
                self.width,
                self.height
            ],

            "realtime": {

                "renderer":
                    self.realtime_renderer,

                "rgb":
                    str(
                        realtime_path
                    ),
            },

            "pathtraced": {

                "renderer":
                    self.pathtraced_renderer,

                "samples_per_pixel":
                    self.pathtracing_spp,

                "denoiser":
                    self.pathtracing_denoiser,

                "max_bounces":
                    self.pathtracing_max_bounces,

                "rgb":
                    str(
                        pathtraced_path
                    ),
            },

            "controls": {

                "same_randomized_state":
                    True,

                "same_camera":
                    True,

                "same_render_product":
                    True,

                "same_resolution":
                    True,

                "renderer_only_difference":
                    True,
            },
        }

        pair_manifest_path = os.path.join(
            self.output_dir,
            f"counterfactual_pair_"
            f"{frame_id:04d}.json"
        )

        with open(
            pair_manifest_path,
            "w"
        ) as file:

            json.dump(
                pair_manifest,
                file,
                indent=4
            )

        print(
            "✓ Counterfactual pair manifest saved:"
        )

        print(
            "  "
            f"{pair_manifest_path}"
        )

        print(
            "✓ Counterfactual pair complete"
        )


    # ==================================================
    # GENERATE FRAME
    # ==================================================

    def generate_frame(
        self,
        camera_path,
        frame_id,
        metadata
    ):

        # --------------------------------------------------
        # Initialize once
        # --------------------------------------------------

        self.initialize(
            camera_path
        )

        print(
            f"Rendering frame {frame_id}"
        )

        # --------------------------------------------------
        # STRUCTURAL DIAGNOSTIC
        #
        # Cross-checks the stage's actual composed camera
        # transform and optics against what randomization
        # intended, right before the render call that has been
        # producing empty depth/bbox/segmentation against
        # Group 1's scene. Read-only, cheap, safe to leave in.
        # --------------------------------------------------

        from pxr import UsdGeom

        diagnostic_stage = (
            omni.usd.get_context()
            .get_stage()
        )

        diagnostic_camera_prim = (
            diagnostic_stage.GetPrimAtPath(
                camera_path
            )
        )

        diagnostic_xformable = UsdGeom.Xformable(
            diagnostic_camera_prim
        )

        diagnostic_world_translate = (
            UsdGeom.XformCache()
            .GetLocalToWorldTransform(
                diagnostic_camera_prim
            )
            .ExtractTranslation()
        )

        print(
            f"[diagnostic] live camera world position: "
            f"{diagnostic_world_translate}"
        )

        print(
            f"[diagnostic] live camera xformOpOrder: "
            f"{diagnostic_xformable.GetXformOpOrderAttr().Get()}"
        )

        diagnostic_camera_schema = UsdGeom.Camera(
            diagnostic_camera_prim
        )

        print(
            f"[diagnostic] live camera focalLength="
            f"{diagnostic_camera_schema.GetFocalLengthAttr().Get()} "
            f"horizontalAperture="
            f"{diagnostic_camera_schema.GetHorizontalApertureAttr().Get()} "
            f"verticalAperture="
            f"{diagnostic_camera_schema.GetVerticalApertureAttr().Get()} "
            f"clippingRange="
            f"{diagnostic_camera_schema.GetClippingRangeAttr().Get()}"
        )

        print(
            f"[diagnostic] render_product path: "
            f"{self.render_product}"
        )

        # --------------------------------------------------
        # ANNOTATION PASS
        #
        # Happens exactly once on the randomized state.
        #
        # Counterfactual mode begins/restores each frame
        # in RealTimePathTracing.
        # --------------------------------------------------

        annotation_rt_subframes = int(
            os.environ.get(
                "FACTORY_ANNOTATION_RT_SUBFRAMES",
                "4"
            )
        )

        print(
            f"Annotation pass rendermode={self.settings.get('/rtx/rendermode')} "
            f"rt_subframes={annotation_rt_subframes}"
        )

        rep.orchestrator.step(
            rt_subframes=annotation_rt_subframes
        )

        # --------------------------------------------------
        # RGB annotator data
        #
        # Used only for annotation QA preview.
        # --------------------------------------------------

        rgb_data = None

        if self.rgb_annotator is not None:

            rgb_data = (
                self.rgb_annotator
                .get_data()
            )

            if rgb_data is None:

                raise RuntimeError(
                    "RGB annotator returned no data."
                )

        # ==================================================
        # BOUNDING BOX
        # ==================================================

        if self.bbox_annotator is not None:

            bbox_data = (
                self.bbox_annotator
                .get_data()
            )

            if bbox_data is None:

                raise RuntimeError(
                    "Bounding-box annotator "
                    "returned no data."
                )

            bbox_path = os.path.join(
                self.output_dir,
                f"bbox_{frame_id:04d}.json"
            )

            with open(
                bbox_path,
                "w"
            ) as file:

                json.dump(
                    self._convert_to_json_serializable(
                        bbox_data
                    ),
                    file,
                    indent=4
                )

            print(
                f"✓ Bounding boxes saved: "
                f"bbox_{frame_id:04d}.json"
            )

            # --------------------------------------------------
            # Bounding-box QA preview
            # --------------------------------------------------

            if rgb_data is not None:

                rgb_array = np.asarray(
                    rgb_data
                )

                if rgb_array.ndim != 3:

                    raise RuntimeError(
                        "Unexpected RGB array shape."
                    )

                if (
                    rgb_array.shape[2]
                    ==
                    4
                ):

                    rgb_array = (
                        rgb_array[
                            :,
                            :,
                            :3
                        ]
                    )

                rgb_array = (
                    rgb_array.astype(
                        np.uint8
                    )
                )

                preview_image = (
                    Image.fromarray(
                        rgb_array
                    )
                    .convert(
                        "RGB"
                    )
                )

                draw = (
                    ImageDraw.Draw(
                        preview_image
                    )
                )

                bbox_rows = (
                    bbox_data.get(
                        "data",
                        []
                    )
                )

                bbox_info = (
                    bbox_data.get(
                        "info",
                        {}
                    )
                )

                id_to_labels = (
                    bbox_info.get(
                        "idToLabels",
                        {}
                    )
                )

                for row in bbox_rows:

                    if len(row) < 5:

                        continue

                    semantic_id = int(
                        row[0]
                    )

                    x_min = int(
                        row[1]
                    )

                    y_min = int(
                        row[2]
                    )

                    x_max = int(
                        row[3]
                    )

                    y_max = int(
                        row[4]
                    )

                    label_info = (
                        id_to_labels.get(
                            str(
                                semantic_id
                            ),
                            {}
                        )
                    )

                    class_name = (
                        label_info.get(
                            "class",
                            f"id_{semantic_id}"
                        )
                    )

                    draw.rectangle(
                        [
                            x_min,
                            y_min,
                            x_max,
                            y_max
                        ],
                        outline="red",
                        width=4
                    )

                    draw.text(
                        (
                            x_min + 5,
                            y_min + 5
                        ),
                        class_name,
                        fill="red"
                    )

                bbox_preview_path = os.path.join(
                    self.output_dir,
                    f"bbox_preview_"
                    f"{frame_id:04d}.png"
                )

                preview_image.save(
                    bbox_preview_path
                )

                print(
                    f"✓ Bounding-box preview saved: "
                    f"bbox_preview_"
                    f"{frame_id:04d}.png"
                )

        # ==================================================
        # SEMANTIC SEGMENTATION
        # ==================================================

        if self.seg_annotator is not None:

            seg_data = (
                self.seg_annotator
                .get_data()
            )

            if seg_data is None:

                raise RuntimeError(
                    "Semantic segmentation "
                    "annotator returned no data."
                )

            if not isinstance(
                seg_data,
                dict
            ):

                raise RuntimeError(
                    "Unexpected semantic "
                    "segmentation data format."
                )

            if "data" not in seg_data:

                raise RuntimeError(
                    "Semantic segmentation "
                    "data missing 'data'."
                )

            segmentation = (
                seg_data[
                    "data"
                ]
            )

            segmentation_path = os.path.join(
                self.output_dir,
                f"semantic_segmentation_"
                f"{frame_id:04d}.png"
            )

            segmentation_image = (
                Image.fromarray(
                    segmentation
                )
            )

            segmentation_image.save(
                segmentation_path
            )

            print(
                "✓ Semantic segmentation saved: "
                f"semantic_segmentation_"
                f"{frame_id:04d}.png"
            )

            # --------------------------------------------------
            # Semantic class mapping
            # --------------------------------------------------

            info = (
                seg_data.get(
                    "info",
                    {}
                )
            )

            id_to_labels = (
                info.get(
                    "idToLabels",
                    {}
                )
            )

            class_mapping = {}

            for (
                semantic_id,
                label_info
            ) in id_to_labels.items():

                if isinstance(
                    label_info,
                    dict
                ):

                    class_name = (
                        label_info.get(
                            "class",
                            "UNKNOWN"
                        )
                    )

                else:

                    class_name = str(
                        label_info
                    )

                # Kit orders multi-label names randomly per run; sort for stability.
                if "," in class_name:

                    class_name = ",".join(
                        sorted(
                            class_name.split(
                                ","
                            )
                        )
                    )

                class_mapping[
                    str(
                        semantic_id
                    )
                ] = {

                    "class":
                        class_name
                }

            mapping_output = {

                "colorized":
                    True,

                "classes":
                    class_mapping
            }

            mapping_path = os.path.join(
                self.output_dir,
                f"segmentation_classes_"
                f"{frame_id:04d}.json"
            )

            with open(
                mapping_path,
                "w"
            ) as file:

                json.dump(
                    mapping_output,
                    file,
                    indent=4
                )

            print(
                "✓ Segmentation class mapping saved: "
                f"segmentation_classes_"
                f"{frame_id:04d}.json"
            )

        # ==================================================
        # DEPTH
        # ==================================================

        if self.depth_annotator is not None:

            depth_data = (
                self.depth_annotator
                .get_data()
            )

            if depth_data is None:

                raise RuntimeError(
                    "Depth annotator returned no data."
                )

            depth = np.asarray(
                depth_data
            )

            # --------------------------------------------------
            # Raw depth NPY
            # --------------------------------------------------

            depth_npy_path = os.path.join(
                self.output_dir,
                f"depth_{frame_id:04d}.npy"
            )

            np.save(
                depth_npy_path,
                depth
            )

            print(
                f"✓ Depth array saved: "
                f"depth_{frame_id:04d}.npy"
            )

            # --------------------------------------------------
            # Statistics
            # --------------------------------------------------

            finite_mask = (
                np.isfinite(
                    depth
                )
            )

            finite_depth = (
                depth[
                    finite_mask
                ]
            )

            if finite_depth.size == 0:

                raise RuntimeError(
                    "No finite depth values detected."
                )

            min_depth = float(
                finite_depth.min()
            )

            max_depth = float(
                finite_depth.max()
            )

            mean_depth = float(
                finite_depth.mean()
            )

            median_depth = float(
                np.median(
                    finite_depth
                )
            )

            finite_pixels = int(
                finite_mask.sum()
            )

            infinite_pixels = int(
                np.isinf(
                    depth
                ).sum()
            )

            total_pixels = int(
                depth.size
            )

            finite_percent = float(
                finite_pixels
                /
                total_pixels
                *
                100.0
            )

            stats = {

                "shape":
                    list(
                        depth.shape
                    ),

                "dtype":
                    str(
                        depth.dtype
                    ),

                "minimum":
                    min_depth,

                "maximum":
                    max_depth,

                "mean":
                    mean_depth,

                "median":
                    median_depth,

                "total_pixels":
                    total_pixels,

                "finite_pixels":
                    finite_pixels,

                "infinite_pixels":
                    infinite_pixels,

                "finite_percent":
                    finite_percent
            }

            stats_path = os.path.join(
                self.output_dir,
                f"depth_statistics_"
                f"{frame_id:04d}.json"
            )

            with open(
                stats_path,
                "w"
            ) as file:

                json.dump(
                    stats,
                    file,
                    indent=4
                )

            print(
                "✓ Depth statistics saved: "
                f"depth_statistics_"
                f"{frame_id:04d}.json"
            )

            # --------------------------------------------------
            # Depth QA preview
            # --------------------------------------------------

            preview = np.zeros_like(
                depth,
                dtype=np.float32
            )

            depth_range = (
                max_depth
                -
                min_depth
            )

            if depth_range > 0:

                preview[
                    finite_mask
                ] = (

                    depth[
                        finite_mask
                    ]
                    -
                    min_depth

                ) / depth_range

            preview = np.clip(
                preview,
                0.0,
                1.0
            )

            preview_uint8 = (
                preview
                *
                255
            ).astype(
                np.uint8
            )

            depth_preview_path = os.path.join(
                self.output_dir,
                f"depth_preview_"
                f"{frame_id:04d}.png"
            )

            Image.fromarray(
                preview_uint8
            ).save(
                depth_preview_path
            )

            print(
                f"✓ Depth preview saved: "
                f"depth_preview_"
                f"{frame_id:04d}.png"
            )

        # ==================================================
        # COUNTERFACTUAL RT/PT PAIR
        # ==================================================

        if (
            self.renderer_mode
            ==
            "counterfactual"
        ):

            self._capture_counterfactual_pair(
                frame_id,
                camera_path
            )

        # ==================================================
        # FRAME METADATA
        # ==================================================

        metadata_path = os.path.join(
            self.output_dir,
            f"frame_{frame_id:04d}.json"
        )

        with open(
            metadata_path,
            "w"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

        print(
            f"✓ Metadata saved: "
            f"frame_{frame_id:04d}.json"
        )

        print(
            f"✓ Frame {frame_id} complete"
        )


    # ==================================================
    # JSON SERIALIZATION
    # ==================================================

    @staticmethod
    def _convert_to_json_serializable(
        value
    ):

        if hasattr(
            value,
            "tolist"
        ):

            return value.tolist()

        if isinstance(
            value,
            dict
        ):

            return {

                key:
                    ReplicatorManager
                    ._convert_to_json_serializable(
                        item
                    )

                for (
                    key,
                    item
                ) in value.items()
            }

        if isinstance(
            value,
            (
                list,
                tuple
            )
        ):

            return [

                ReplicatorManager
                ._convert_to_json_serializable(
                    item
                )

                for item in value
            ]

        return value
