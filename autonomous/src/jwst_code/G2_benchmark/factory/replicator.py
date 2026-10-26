import json
import os
import shutil
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import carb
import omni.kit.app
import omni.kit.viewport.utility as vp_utils
import omni.replicator.core as rep
import omni.usd

from pxr import UsdRender

from factory.class_labels import canonicalize_colorized_mask, class_mapping_from_labels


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
        # Orchestrator subframes stepped for the path-traced side under annotator capture.
        self.pathtracing_subframes = int(pathtraced_cfg.get("subframes", 4))

        # How the RT/PT pair is captured. 'viewport' drives omni.kit.capture.viewport per
        # frame; 'annotator' reads the persistent RGB annotator instead, avoiding the
        # per-capture teardown that stalls the renderer (B1 wedge analysis, 2026-09-24).
        self.capture_strategy = renderer_cfg.get("capture", "viewport")
        if self.capture_strategy not in {"viewport", "annotator"}:
            raise ValueError(
                f"renderer.capture must be viewport or annotator, got {self.capture_strategy!r}"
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
            if self.capture_strategy == "viewport":
                self._initialize_capture_extension()
            elif self.rgb_annotator is None:
                raise ValueError("renderer.capture=annotator requires sensors.rgb")
            else:
                print("Counterfactual capture: persistent RGB annotator (no viewport capture)")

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

        target_resolution = (self.width, self.height)
        # Repeated no-op calls leak RTX resource descriptors (legacy Factory fix).
        if target_resolution != self._last_viewport_resolution:
            viewport.set_texture_resolution(target_resolution)
            self._last_viewport_resolution = target_resolution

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

    def _set_hydra_updates(
        self,
        enabled
    ):
        """Gate renderer updates outside capture, for the deterministic lane only.

        Every app.update() between captures advances renderer state, which the
        diagnostic measured as selecting the result. Gating confines that
        advancement to the capture itself. Returns True if the gate was applied.
        """

        if os.environ.get('FACTORY_UPDATE_GATING') != '1':

            return False

        texture = getattr(
            self.render_product,
            'hydra_texture',
            None
        )

        if texture is None:

            return False

        texture.set_updates_enabled(
            enabled
        )

        return True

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
        os.chmod(destination, 0o660)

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
                int(os.environ.get('FACTORY_PT_SPP') or self.pathtracing_spp)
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

        from factory.capture_diagnostics import begin
        capture_receipt = begin(self, camera_path)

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

        # NVIDIA documents reset_renderer_accumulation() as making a fixed number of
        # subsequent rendered frames deterministic irrespective of prior frame history.
        # That is precisely the dependence measured in the reproducibility diagnostic, so
        # the deterministic lane resets here, with nothing rendering in between.
        if os.environ.get('FACTORY_DETERMINISTIC_CAPTURE') == '1':
            import omni.usd
            omni.usd.get_context().reset_renderer_accumulation()
            print('deterministic capture: renderer accumulation reset', flush=True)

        if self._set_hydra_updates(True):
            print('deterministic capture: hydra updates ON for capture', flush=True)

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

        self._set_hydra_updates(False)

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

        from factory.capture_diagnostics import finish
        finish(self, camera_path, output_name, capture_receipt)

        return (
            normalized_path
        )


    # ==================================================
    # CAPTURE COUNTERFACTUAL PAIR
    # ==================================================

    def begin_frozen_raster(self, frame_id, camera_path, *, time_code, freeze_state, capture_identity):
        """Opt into a snapshot handoff while the caller owns the native physics freeze."""
        raster = self.config.get("renderer", {}).get("raster", {})
        enabled = raster.get("enabled", False)
        if type(enabled) is not bool:
            raise ValueError("renderer.raster.enabled must be a boolean")
        if not enabled:
            return None
        capture_mode = raster.get('capture_mode', 'held')
        if capture_mode not in ('held', 'deferred'):
            raise ValueError('renderer.raster.capture_mode must be held or deferred')
        from factory.frozen_raster import FrozenRasterPacket
        packet_root = Path(raster["packet_root"])
        if not packet_root.is_absolute():
            raise ValueError("renderer.raster.packet_root must be an absolute persistent run path")
        packet_root.mkdir(parents=True, exist_ok=True)
        stage = omni.usd.get_context().get_stage()
        return FrozenRasterPacket(
            stage=stage, directory=packet_root / f"raster_packet_{frame_id:04d}",
            frame_id=frame_id, camera_path=camera_path, resolution=[self.width, self.height],
            time_code=time_code, freeze_state=freeze_state, capture_identity=capture_identity, require_held=capture_mode == 'held',
        )

    def _capture_counterfactual_pair(
        self,
        frame_id,
        camera_path,
        lineage=None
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

        if lineage is not None:
            pair_manifest['lineage'] = lineage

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
    # CAPTURE COUNTERFACTUAL PAIR — ANNOTATOR
    # ==================================================

    @staticmethod
    def _save_rgb_array(output_path, rgb_data):
        """Write an annotator RGB(A) array as an 8-bit RGB PNG, atomically."""
        if isinstance(rgb_data, Mapping):
            rgb_data = rgb_data["data"]
        array = np.asarray(rgb_data)
        if array.ndim != 3 or array.shape[2] not in (3, 4):
            raise RuntimeError(f"RGB annotator must return HxWx3 or HxWx4, got {array.shape}")
        output_path = Path(output_path)
        temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
        Image.fromarray(array[:, :, :3].astype(np.uint8, copy=False)).save(temporary, format="PNG")
        os.replace(temporary, output_path)
        return output_path

    def _capture_counterfactual_pair_annotator(self, frame_id, camera_path, realtime_rgb, lineage=None):
        """RT/PT pair read from the persistent RGB annotator; no per-frame capture objects.

        The real-time side is the annotation pass already rendered for this frame. The
        path-traced side switches the renderer, steps the orchestrator with the configured
        spp, reads the same annotator, and switches back. Nothing is created or torn down
        per frame, which is what the viewport-capture path did on every side of every frame.
        """
        output_dir = Path(self.output_dir)
        print(f"\nCOUNTERFACTUAL PAIR — FRAME {frame_id} (rgb annotator)")
        realtime_path = self._save_rgb_array(output_dir / f"rgb_rt_{frame_id:04d}.png", realtime_rgb)

        self.settings.set("/rtx/rendermode", self.pathtraced_renderer)
        self.settings.set("/renderer/multiGpu/enabled", False)
        self.settings.set("/rtx/pathtracing/optixDenoiser/enabled", self.pathtracing_denoiser)
        self.settings.set("/rtx/pathtracing/spp", self.pathtracing_spp)
        self.settings.set("/rtx/pathtracing/totalSpp", self.pathtracing_spp)
        self.settings.set("/rtx/pathtracing/maxBounces", self.pathtracing_max_bounces)
        rep.orchestrator.step(
            rt_subframes=self.pathtracing_subframes, delta_time=0.0, wait_for_render=True
        )
        pathtraced_rgb = self.rgb_annotator.get_data()
        if pathtraced_rgb is None:
            raise RuntimeError("RGB annotator returned no path-traced data.")
        pathtraced_path = self._save_rgb_array(output_dir / f"rgb_pt_{frame_id:04d}.png", pathtraced_rgb)

        self.settings.set("/rtx/rendermode", self.realtime_renderer)
        self._update(10)
        if self.settings.get("/rtx/rendermode") != self.realtime_renderer:
            raise RuntimeError("Failed to restore Real-Time renderer.")

        pair_manifest = {
            "frame_id": frame_id,
            "counterfactual": True,
            "capture_strategy": "rgb_annotator",
            "render_product": self.render_product_path,
            "camera": camera_path,
            "resolution": [self.width, self.height],
            "realtime": {
                "renderer": self.realtime_renderer,
                "rgb": str(realtime_path),
            },
            "pathtraced": {
                "renderer": self.pathtraced_renderer,
                "samples_per_pixel": self.pathtracing_spp,
                "rt_subframes": self.pathtracing_subframes,
                "denoiser": self.pathtracing_denoiser,
                "max_bounces": self.pathtracing_max_bounces,
                "rgb": str(pathtraced_path),
            },
            "controls": {
                "same_randomized_state": True,
                "same_camera": True,
                "same_render_product": True,
                "same_resolution": True,
                "renderer_only_difference": True,
            },
        }
        if lineage is not None:
            pair_manifest['lineage'] = lineage
        with open(output_dir / f"counterfactual_pair_{frame_id:04d}.json", "w") as file:
            json.dump(pair_manifest, file, indent=4)
        print(f"✓ Counterfactual pair complete (rgb annotator, {self.pathtracing_spp} spp)")

    # ==================================================
    # GENERATE FRAME
    # ==================================================

    @property
    def skip_qa_previews(self):
        """Whether to omit the bounding-box and depth QA previews.

        Neither is a required output and neither is read by training: they exist for a
        human to eyeball a frame. Skipping them cannot change a pixel of the dataset,
        which is why this is safe to switch on for a production campaign in a way that
        lowering the sample count is not.
        """
        return os.environ.get('FACTORY_SKIP_QA_PREVIEWS') == '1'

    def frame_is_complete(
        self,
        frame_id
    ):

        """Only checkpoint-verified frame sets qualify for resume."""
        from factory.checkpoints import complete_frame
        return bool(self.output_dir) and complete_frame(self.output_dir, int(frame_id))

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

        # --------------------------------------------------
        # Resume: skip frames already on disk.
        #
        # Only sound under frame_indexed_reseed, where a
        # frame's random draw comes from its index. Under
        # sequence reseeding, skipping shifts every later
        # frame and quietly yields a different dataset.
        # --------------------------------------------------

        if os.environ.get("FACTORY_RESUME_SKIP_EXISTING") == "1":

            if not bool(self.config.get("randomization", {}).get("frame_indexed_reseed", False)):

                print(
                    "FACTORY_RESUME_SKIP_EXISTING ignored: "
                    "randomization.frame_indexed_reseed is off, so skipping a "
                    "frame would shift every later frame's random draw."
                )

            elif self.frame_is_complete(
                frame_id
            ):

                print(
                    f"Skipping frame {frame_id}: already complete"
                )

                return None

        print(
            f"Rendering frame {frame_id}"
        )

        # --------------------------------------------------
        # ANNOTATION PASS
        #
        # Happens exactly once on the randomized state.
        #
        # Counterfactual mode begins/restores each frame
        # in RealTimePathTracing.
        # --------------------------------------------------

        if self._set_hydra_updates(True):

            print(
                "deterministic capture: hydra updates ON for frame",
                flush=True
            )

        rep.orchestrator.step(
            rt_subframes=4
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

            # Log metadata only; never dump the image payload.
            rgb_diagnostics = {
                "frame_id": frame_id,
                "camera": str(camera_path),
                "render_product": str(self.render_product_path),
                "expected_shape": [self.height, self.width, "3 or 4 channels"],
                "type": f"{type(rgb_data).__module__}.{type(rgb_data).__qualname__}",
                "shape": getattr(rgb_data, "shape", None),
                "dtype": str(getattr(rgb_data, "dtype", None)),
                "size": getattr(rgb_data, "size", None),
            }
            if isinstance(rgb_data, Mapping):
                rgb_diagnostics["keys"] = [str(key) for key in rgb_data.keys()]

            rgb_context = json.dumps(rgb_diagnostics, default=str)
            print(f"RGB annotator diagnostics: {rgb_context}", flush=True)

            if rgb_data is None:

                raise RuntimeError(
                    f"RGB annotator returned no data. {rgb_context}"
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

            if rgb_data is not None and not self.skip_qa_previews:

                try:
                    rgb_array = np.asarray(rgb_data)
                except Exception as exc:
                    raise RuntimeError(
                        f"RGB array conversion failed. {rgb_context}"
                    ) from exc

                rgb_array_context = (
                    f"array_shape={rgb_array.shape}, "
                    f"array_dtype={rgb_array.dtype}, "
                    f"array_size={rgb_array.size}"
                )
                print(f"RGB preview diagnostics: {rgb_array_context}", flush=True)

                if rgb_array.ndim != 3:

                    raise RuntimeError(
                        f"Unexpected RGB array shape. {rgb_array_context}. "
                        f"{rgb_context}"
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

            canonical_colors = bool(self.config.get("semantics", {}).get("canonical_colors", False))
            if canonical_colors:
                segmentation, class_mapping = canonicalize_colorized_mask(segmentation, id_to_labels)
            else:
                class_mapping = class_mapping_from_labels(id_to_labels)

            dataset_contract = self.config.get('dataset_contract')
            if dataset_contract:
                labels = json.loads(Path(dataset_contract['semantic_contract']).read_text())
                for entry in class_mapping.values():
                    name = entry['class']
                    if name in labels['classes']:
                        entry['contract_id'] = labels['classes'][name]['id']
                        entry['group2_mask'] = labels['classes'][name]['group2_mask']
                    elif name in {'BACKGROUND', 'background', 'UNLABELLED'}:
                        entry['contract_id'] = None if name == 'UNLABELLED' else labels['background_id']
                        entry['group2_mask'] = None
                    else:
                        raise ValueError(f'Unknown/conflicting G1 component label: {name}')

            Image.fromarray(segmentation).save(segmentation_path)

            print(
                "✓ Semantic segmentation saved: "
                f"semantic_segmentation_"
                f"{frame_id:04d}.png"
            )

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

            if not self.skip_qa_previews:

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
            if self.capture_strategy == "annotator":
                self._capture_counterfactual_pair_annotator(
                    frame_id, camera_path, rgb_data, lineage=metadata.get('lineage')
                )
            else:
                self._capture_counterfactual_pair(
                    frame_id, camera_path, lineage=metadata.get('lineage')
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

        # Close the gate over the idle window until the next frame starts.
        if self._set_hydra_updates(False):

            print(
                "deterministic capture: hydra updates gated OFF between frames",
                flush=True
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
