"""Draw Isaac-only flight guides without owning mission or physics logic.

The source USD files remain static assets.  This module adds transient
``UsdGeom.BasisCurves`` to the live Isaac stage for the first environment:

* a bounded blue Inspector trajectory; and
* an orange camera boresight that turns green when alignment is acceptable.

``IsaacInspectionEnv`` supplies already evaluated positions, directions, and
alignment state.  Consequently this display layer cannot change PhysX state,
mission progress, controller actions, reward, or recorded metrics.  The same
helpers are used after either the simple scene or the Group 1 scene is mounted.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Iterable


# =============================================================================
# RUNTIME USD PATHS AND DISPLAY SETTINGS
# =============================================================================
VISUALIZATION_SCOPE = "/World/FlightVisuals"
INSPECTOR_TRAIL_PATH = f"{VISUALIZATION_SCOPE}/InspectorTrail"
CAMERA_RAY_PATH = f"{VISUALIZATION_SCOPE}/CameraRay"

TRAIL_COLOR = (0.10, 0.55, 1.00)
CAMERA_ALIGNED_COLOR = (0.20, 1.00, 0.25)
CAMERA_MISALIGNED_COLOR = (1.00, 0.55, 0.05)

# Place the external viewer far enough away to contain the complete outer
# safety sphere.  The diagonal direction keeps all three spatial axes visible.
OVERVIEW_CAMERA_DIRECTION = (1.0, 1.0, 0.65)
OVERVIEW_CAMERA_DISTANCE_SCALE = 5.0
OVERVIEW_CAMERA_MIN_DISTANCE_M = 100.0


def _point3(value: Iterable[float], *, name: str) -> tuple[float, float, float]:
    """Return one finite three-dimensional point or direction."""

    point = tuple(float(component) for component in value)
    if len(point) != 3 or not all(math.isfinite(component) for component in point):
        raise ValueError(f"{name} must contain three finite values")
    return point


def overview_camera_view(
    target_center_world_m: Iterable[float],
    outer_range_m: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return an oblique eye/target pair that frames the complete scene."""

    target = _point3(target_center_world_m, name="target_center_world_m")
    radius = float(outer_range_m)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("outer_range_m must be positive and finite")

    direction_norm = math.sqrt(
        sum(component**2 for component in OVERVIEW_CAMERA_DIRECTION)
    )
    unit_direction = tuple(
        component / direction_norm for component in OVERVIEW_CAMERA_DIRECTION
    )
    distance = max(
        OVERVIEW_CAMERA_MIN_DISTANCE_M,
        OVERVIEW_CAMERA_DISTANCE_SCALE * radius,
    )
    eye = tuple(
        target[index] + unit_direction[index] * distance for index in range(3)
    )
    return eye, target


def configure_overview_camera(
    camera_prim_path: str,
    *,
    target_center_world_m: Iterable[float],
    outer_range_m: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Move the external USD camera to the shared scene-relative overview."""

    if not str(camera_prim_path).startswith("/"):
        raise ValueError("camera_prim_path must be an absolute USD prim path")
    eye, target = overview_camera_view(target_center_world_m, outer_range_m)

    # Import inside the runtime boundary so CPU-only unit tests do not require
    # Isaac Sim.  This changes only the authored viewport camera transform.
    from isaacsim.core.rendering_manager import ViewportManager

    ViewportManager.set_camera_view(
        str(camera_prim_path),
        eye=list(eye),
        target=list(target),
    )
    return eye, target


# =============================================================================
# ISAAC LIVE-STAGE VISUALIZATION
# =============================================================================
class IsaacFlightVisualization:
    """Own the runtime USD curves used to inspect one visible flight."""

    def __init__(
        self,
        stage: Any,
        *,
        trail_max_points: int = 1600,
        trail_min_spacing_m: float = 0.05,
    ) -> None:
        if trail_max_points < 2:
            raise ValueError("trail_max_points must be at least 2")
        if trail_min_spacing_m <= 0:
            raise ValueError("trail_min_spacing_m must be positive")

        from pxr import UsdGeom

        self._trail_points: deque[tuple[float, float, float]] = deque(
            maxlen=trail_max_points
        )
        self._trail_min_spacing_m = float(trail_min_spacing_m)

        UsdGeom.Scope.Define(stage, VISUALIZATION_SCOPE)
        self._trail_counts, self._trail_positions, _ = self._define_curve(
            stage,
            INSPECTOR_TRAIL_PATH,
            width=0.09,
            color=TRAIL_COLOR,
        )
        ray_counts, self._ray_positions, self._ray_color = self._define_curve(
            stage,
            CAMERA_RAY_PATH,
            width=0.06,
            color=CAMERA_MISALIGNED_COLOR,
        )
        ray_counts.Set([2])
        self._ray_positions.Set([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)])

    @staticmethod
    def _define_curve(
        stage: Any,
        path: str,
        *,
        width: float,
        color: tuple[float, float, float],
    ) -> tuple[Any, Any, Any]:
        """Create one linear USD curve and return its mutable attributes."""

        from pxr import UsdGeom

        curve = UsdGeom.BasisCurves.Define(stage, path)
        curve.CreateTypeAttr(UsdGeom.Tokens.linear)
        curve.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
        curve.CreateWidthsAttr([width])
        curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        color_attr = curve.CreateDisplayColorAttr([color])
        counts_attr = curve.CreateCurveVertexCountsAttr([])
        points_attr = curve.CreatePointsAttr([])
        return counts_attr, points_attr, color_attr

    def reset(self, position_world_m: Iterable[float]) -> None:
        """Start a new episode trail at the Inspector's reset position."""

        self._trail_points.clear()
        self._trail_points.append(
            _point3(position_world_m, name="position_world_m")
        )
        self._write_trail()

    def update(
        self,
        *,
        position_world_m: Iterable[float],
        camera_boresight_world: Iterable[float],
        visual_target_world_m: Iterable[float],
        camera_aligned: bool,
    ) -> None:
        """Update the trail and actual camera boresight for one rendered frame."""

        start = _point3(position_world_m, name="position_world_m")
        boresight = _point3(
            camera_boresight_world, name="camera_boresight_world"
        )
        target = _point3(visual_target_world_m, name="visual_target_world_m")
        boresight_norm = math.sqrt(sum(component**2 for component in boresight))
        if boresight_norm <= 1e-12:
            raise ValueError("camera_boresight_world must be nonzero")
        boresight = tuple(component / boresight_norm for component in boresight)

        self._append_trail(start)
        ray_length = math.dist(start, target)
        ray_end = tuple(
            start[index] + boresight[index] * ray_length for index in range(3)
        )
        self._ray_positions.Set([start, ray_end])
        self._ray_color.Set(
            [CAMERA_ALIGNED_COLOR if camera_aligned else CAMERA_MISALIGNED_COLOR]
        )

    def _append_trail(self, point: tuple[float, float, float]) -> None:
        if self._trail_points and math.dist(point, self._trail_points[-1]) < (
            self._trail_min_spacing_m
        ):
            return
        self._trail_points.append(point)
        self._write_trail()

    def _write_trail(self) -> None:
        count = len(self._trail_points)
        if count == 0:
            self._trail_counts.Set([])
            self._trail_positions.Set([])
            return
        if count == 1:
            # A linear nonperiodic BasisCurve needs two vertices. Duplicating
            # the reset point keeps the prim valid until the Inspector moves.
            point = self._trail_points[0]
            self._trail_counts.Set([2])
            self._trail_positions.Set([point, point])
            return
        self._trail_counts.Set([count])
        self._trail_positions.Set(list(self._trail_points))


__all__ = [
    "CAMERA_RAY_PATH",
    "INSPECTOR_TRAIL_PATH",
    "IsaacFlightVisualization",
    "OVERVIEW_CAMERA_DISTANCE_SCALE",
    "OVERVIEW_CAMERA_MIN_DISTANCE_M",
    "VISUALIZATION_SCOPE",
    "configure_overview_camera",
    "overview_camera_view",
]
