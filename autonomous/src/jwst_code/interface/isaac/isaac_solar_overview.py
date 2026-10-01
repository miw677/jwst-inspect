"""Isaac viewport navigation for the Group 1 local-to-solar-system presentation.

Owns camera presets, logarithmic zoom, native overview lighting, screen labels and subscriptions.
Orbital sampling belongs to group1_solar_system; neither component changes the inspection body's pose or policy inputs.
"""
from __future__ import annotations

import math

import numpy as np

from interface.group1.group1_solar_system import GUIDE_MIN_DISTANCE_M
from interface.isaac.isaac_camera_display import VISUALIZATION_SCOPE

OVERVIEW_LIGHT_PATH = VISUALIZATION_SCOPE + "/OverviewLighting"


def project_label(position, camera_to_world, *, horizontal_fov_rad: float, aspect: float):
    """Project a world point to normalized screen XY; return None behind or outside the camera."""
    world_to_camera = np.linalg.inv(np.asarray(camera_to_world, dtype=np.float64))
    point = np.append(np.asarray(position, dtype=np.float64), 1.0) @ world_to_camera
    depth = -point[2]
    if depth <= 0:
        return None
    half_width = depth * math.tan(horizontal_fov_rad / 2)
    x, y = 0.5 + point[0] / (2 * half_width), 0.5 - point[1] * aspect / (2 * half_width)
    return (float(x), float(y)) if 0.01 <= x <= 0.95 and 0.02 <= y <= 0.96 else None


class SolarOverview:
    """Keep the inspection camera independent from an interactive overview covering many distance scales."""

    def __init__(self, viewport, scene, scene_metadata):
        """Bind the overview camera, add two view presets and subscribe to display updates."""
        import omni.kit.app
        import omni.ui as ui
        from omni.kit.viewport.utility import get_active_viewport_window
        from pxr import UsdGeom

        self.viewport = viewport
        self.scene = scene
        self.camera_path = scene_metadata["overview_camera_prim"]
        self.camera = UsdGeom.Camera(scene.stage.GetPrimAtPath(self.camera_path))
        self.near_distance = max(60.0, float(scene_metadata["standoff_m"]) * 3.2)
        self._mode = "jwst"
        self._closed = False
        self._syncing_slider = False
        self._view_signature = None
        self._last_sun = scene.positions["Sun"].copy()
        self._labels = {}
        self._frame = None
        self._subscription = None
        self._zoom = None
        self._status = None
        self._light = None
        self.set_view("jwst")
        try:
            self._create_view_light()
            window = get_active_viewport_window()
            if window is None:
                raise RuntimeError("Solar overview requires the active Isaac viewport window")
            self._frame = window.get_frame("jwst_solar_overview")
            with self._frame:
                with ui.ZStack():
                    for name in scene.positions:
                        with ui.Placer(offset_x=0, offset_y=0, visible=False, draggable=False) as placer:
                            ui.Label(name, width=100, height=20, style={"color": 0xFFFFFFFF, "font_size": 15})
                        self._labels[name] = placer
                    # Bottom-right keeps both the native top toolbar and bottom-left axis gizmo clear.
                    with ui.VStack():
                        ui.Spacer()
                        with ui.HStack(height=108):
                            ui.Spacer()
                            with ui.ZStack(width=420):
                                ui.Rectangle(style={"background_color": 0xEE242424, "border_radius": 5})
                                with ui.VStack(spacing=4, style={"margin": 10}):
                                    with ui.HStack(height=28, spacing=8):
                                        ui.Button("JWST nearby", clicked_fn=lambda: self.set_view("jwst"))
                                        ui.Button("Solar system", clicked_fn=lambda: self.set_view("solar"))
                                    with ui.HStack(height=24, spacing=8):
                                        ui.Label("Zoom", width=42)
                                        slider = ui.FloatSlider(min=math.log10(5), max=math.log10(scene.solar_radius_m * 10))
                                        self._zoom = slider.model
                                        self._zoom.set_value(math.log10(self.near_distance))
                                        self._zoom.add_value_changed_fn(self._zoom_changed)
                                    self._status = ui.Label("", height=20, style={"font_size": 12})
                            ui.Spacer(width=16)
                        ui.Spacer(height=24)
            self._subscription = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
                self._on_frame, name="JWST solar overview",
            )
        except BaseException:
            self.close()
            raise

    def set_view(self, mode: str) -> None:
        """Frame either the local inspection area or every orbit provided by Group 1."""
        if mode not in {"jwst", "solar"}:
            raise ValueError("Overview preset must be jwst or solar")
        self._mode = mode
        if mode == "jwst":
            target = self.scene.target_center
            direction = np.asarray((-1.0, -0.7, -0.35))
            distance = self.near_distance
        else:
            target = self.scene.positions["Sun"]
            # Inertial ecliptic axes expressed in our fixed inspection axes.
            rotation = np.asarray(self.scene.local_to_inertial)[:3, :3]
            direction = np.asarray((0.0, -0.5, 1.0)) @ rotation.T
            # Frame a sphere containing the complete orbit data, using the narrower camera axis.
            width, height = self.viewport.get_texture_resolution()
            aspect = width / height if width > 0 and height > 0 else 16 / 9
            aperture = float(self.camera.GetHorizontalApertureAttr().Get()) / max(1.0, aspect)
            half_fov = math.atan(aperture / (2 * self.camera.GetFocalLengthAttr().Get()))
            distance = self.scene.solar_radius_m * 1.15 / math.sin(half_fov)
        self._write_view(target + direction / np.linalg.norm(direction) * distance, target)
        self.viewport.set_active_camera(self.camera_path)
        self._last_sun = self.scene.positions["Sun"].copy()
        self._view_signature = None

    def close(self) -> None:
        """Release the subscription, panel and native fill light before the environment is destroyed."""
        self._closed = True
        if self._subscription is not None:
            self._subscription.unsubscribe()
            self._subscription = None
        if self._frame is not None:
            self._frame.clear()
            self._frame = None
        self._labels.clear()
        if self._light is not None:
            self.scene.stage.RemovePrim(OVERVIEW_LIGHT_PATH)
            self._light = None

    def _create_view_light(self) -> None:
        """Add a native camera-facing fill; the existing capture guard hides its FlightVisuals parent."""
        from pxr import UsdGeom, UsdLux

        if not self.scene.stage.GetPrimAtPath(VISUALIZATION_SCOPE):
            UsdGeom.Scope.Define(self.scene.stage, VISUALIZATION_SCOPE)
        UsdGeom.Scope.Define(self.scene.stage, OVERVIEW_LIGHT_PATH)
        self._light = UsdLux.DistantLight.Define(self.scene.stage, OVERVIEW_LIGHT_PATH + "/Fill")
        self._light.CreateIntensityAttr(30000.0)
        self._light.CreateExposureAttr(0.0)
        self._light.CreateNormalizeAttr(True)
        self._light.CreateAngleAttr(30.0)
        self._light.CreateDiffuseAttr(1.0)
        self._light.CreateSpecularAttr(0.35)
        UsdLux.ShadowAPI.Apply(self._light.GetPrim()).CreateShadowEnableAttr(False)
        self._light.GetPrim().SetDocumentation(
            "Overview fill: adjust Intensity/Exposure in Property. Hidden during Group 2 image capture."
        )
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(self.camera.GetPrim())
        UsdGeom.Xformable(self._light).MakeMatrixXform().Set(matrix)

    def _write_view(self, eye, target) -> None:
        """Write a double-precision camera transform and its navigation pivot."""
        from pxr import Gf, Sdf

        eye, target = np.asarray(eye), np.asarray(target)
        forward = target - eye
        forward /= np.linalg.norm(forward)
        up = np.asarray((0.0, 0.0, 1.0))
        if abs(float(np.dot(forward, up))) > .98:
            up = np.asarray((0.0, 1.0, 0.0))
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye.tolist()), Gf.Vec3d(*target.tolist()), Gf.Vec3d(*up.tolist())).GetInverse()
        self.camera.MakeMatrixXform().Set(matrix)
        self.camera.SetResetXformStack(True)
        distance = float(np.linalg.norm(target - eye))
        self.camera.GetFocusDistanceAttr().Set(distance)
        self.camera.GetPrim().CreateAttribute("omni:kit:centerOfInterest", Sdf.ValueTypeNames.Vector3d).Set(
            Gf.Vec3d(0, 0, -distance),
        )

    def _zoom_changed(self, model) -> None:
        """Change distance exponentially so one slider can cover metres through planetary orbits."""
        if self._syncing_slider or self._closed:
            return
        from pxr import UsdGeom

        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(self.camera.GetPrim())
        eye = np.asarray(matrix.ExtractTranslation())
        pivot = self.camera.GetPrim().GetAttribute("omni:kit:centerOfInterest").Get()
        target = np.asarray(matrix.Transform(pivot))
        direction = eye - target
        distance = 10 ** float(model.get_value_as_float())
        self._write_view(target + direction / np.linalg.norm(direction) * distance, target)

    def _on_frame(self, _event) -> None:
        """Refresh overview-only guides and labels; never advance orbital time during rendering or Pause."""
        import omni.ui as ui
        from pxr import Gf, UsdGeom

        if self._closed:
            return
        # Hide this display light when the user selects a different camera. Capture also hides the parent.
        viewing_overview = str(self.viewport.camera_path) == self.camera_path
        lighting = UsdGeom.Imageable(self.scene.stage.GetPrimAtPath(OVERVIEW_LIGHT_PATH))
        visibility = UsdGeom.Tokens.inherited if viewing_overview else UsdGeom.Tokens.invisible
        if lighting.GetVisibilityAttr().Get() != visibility:
            lighting.GetVisibilityAttr().Set(visibility)
        if not self.viewport.updates_enabled or not viewing_overview:
            return
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(self.camera.GetPrim())
        eye = np.asarray(matrix.ExtractTranslation())
        sun = self.scene.positions["Sun"]
        if self._mode == "solar":
            # A Sun-centred overview keeps its inertial viewpoint while the nearby PhysX scene stays at zero.
            shift = sun - self._last_sun
            if np.any(shift):
                matrix.SetTranslateOnly(Gf.Vec3d(*(eye + shift).tolist()))
                self.camera.MakeMatrixXform().Set(matrix)
                eye = eye + shift
        self._last_sun = sun.copy()
        width, height = self.viewport.get_texture_resolution()
        if width <= 0 or height <= 0:
            return
        aspect = width / height
        horizontal = float(self.camera.GetHorizontalApertureAttr().Get())
        focal = float(self.camera.GetFocalLengthAttr().Get())
        hfov = 2 * math.atan(horizontal / (2 * focal))
        vfov = 2 * math.atan(math.tan(hfov / 2) / aspect)
        distance = float(np.linalg.norm(eye - self.scene.target_center))
        signature = (tuple(np.asarray(matrix).reshape(-1)), width, height, focal, self.scene.time_code)
        if signature == self._view_signature:
            return
        self._view_signature = signature
        light_transform = self._light.GetPrim().GetAttribute("xformOp:transform")
        if light_transform.Get() != matrix:
            light_transform.Set(matrix)
        self.camera.GetVerticalApertureAttr().Set(horizontal / aspect)
        self.camera.GetClippingRangeAttr().Set(Gf.Vec2f(max(.01, distance * 1e-7), max(1e13, distance * 20)))
        self.scene.update_guides(eye, vertical_fov_rad=vfov, height_px=height)
        for name, placer in self._labels.items():
            screen = project_label(self.scene.positions[name], matrix, horizontal_fov_rad=hfov, aspect=aspect)
            placer.visible = screen is not None and distance >= GUIDE_MIN_DISTANCE_M
            if placer.visible:
                placer.offset_x, placer.offset_y = ui.Percent(screen[0] * 100), ui.Percent(screen[1] * 100)
        pivot = self.camera.GetPrim().GetAttribute("omni:kit:centerOfInterest").Get()
        zoom_distance = float(np.linalg.norm(np.asarray(pivot)))
        self._syncing_slider = True
        try:
            self._zoom.set_value(math.log10(max(5.0, zoom_distance)))
        finally:
            self._syncing_slider = False
        self._status.text = f"{self.scene.epoch_tdb} TDB + {self.scene.simulation_seconds:.1f} s · orbital time 1:1"
