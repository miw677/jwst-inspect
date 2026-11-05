"""Tests for geometry_metrics: world-space gathering, area-weighted sampling, warp mesh distances and the two-way comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import warp as wp
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from dtlib import geometry_metrics


@pytest.fixture(scope="module")
def cpu() -> wp.Device:
    wp.init()
    return wp.get_device("cpu")


def _plane(stage: Usd.Stage, path: str, *, z: float = 0.0, size: float = 1.0) -> UsdGeom.Mesh:
    """A unit quad in the xy plane at the given height."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0, 0, z), Gf.Vec3f(size, 0, z), Gf.Vec3f(size, size, z), Gf.Vec3f(0, size, z)]))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([4]))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([0, 1, 2, 3]))
    return mesh


def _plane_stage(path: Path, *, z: float = 0.0) -> Path:
    stage = Usd.Stage.CreateNew(str(path))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    _plane(stage, "/World/Plane", z=z)
    stage.GetRootLayer().Save()
    return path


def _surface(points: np.ndarray, triangles: np.ndarray, source: str = "synthetic") -> geometry_metrics.Surface:
    return geometry_metrics.Surface(points=points.astype(np.float32), triangles=triangles.astype(np.int32), meshes=1, source=source)


class TestFanTriangles:
    def test_quads_and_pentagons_fan_from_the_first_corner(self) -> None:
        triangles = geometry_metrics.fan_triangles(np.array([4, 5]), np.arange(9))
        assert triangles.tolist() == [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [4, 7, 8]]

    def test_pure_triangles_pass_through(self) -> None:
        assert geometry_metrics.fan_triangles(np.array([3, 3]), np.arange(6)).tolist() == [[0, 1, 2], [3, 4, 5]]

    def test_a_degenerate_face_is_refused(self) -> None:
        with pytest.raises(ValueError, match="fewer than 3"):
            geometry_metrics.fan_triangles(np.array([2]), np.array([0, 1]))


class TestGatherSurface:
    def test_world_transforms_visibility_and_scopes_are_honoured(self, tmp_path: Path) -> None:
        path = tmp_path / "scene.usda"
        stage = Usd.Stage.CreateNew(str(path))
        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())
        _plane(stage, "/World/Base")
        moved = UsdGeom.Xform.Define(stage, "/World/Moved")
        moved.AddTranslateOp().Set(Gf.Vec3d(10, 0, 0))
        _plane(stage, "/World/Moved/Plane")
        hidden = _plane(stage, "/World/Hidden")
        UsdGeom.Imageable(hidden.GetPrim()).MakeInvisible()
        _plane(stage, "/World/Zones/Corridor")
        _plane(stage, "/World/ExportArtifact/Cube")
        proxy = _plane(stage, "/World/Proxy")
        UsdGeom.Imageable(proxy.GetPrim()).CreatePurposeAttr(UsdGeom.Tokens.proxy)
        stage.GetRootLayer().Save()

        surface = geometry_metrics.gather_surface(path, exclude_prefixes=("/World/ExportArtifact",))
        assert surface.meshes == 2
        assert len(surface.points) == 8
        assert surface.triangle_count == 4
        assert surface.points[:, 0].max() == pytest.approx(11.0)
        assert surface.triangles.max() == 7

    def test_a_stage_without_geometry_is_an_error(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.usda"
        stage = Usd.Stage.CreateNew(str(path))
        UsdGeom.Xform.Define(stage, "/World")
        stage.GetRootLayer().Save()
        with pytest.raises(ValueError, match="no renderable mesh"):
            geometry_metrics.gather_surface(path)


class TestSampling:
    def test_samples_lie_on_the_surface_and_repeat_under_the_seed(self) -> None:
        points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
        triangles = np.array([[0, 1, 2], [0, 2, 3]])
        surface = _surface(points, triangles)
        first = geometry_metrics.sample_points(surface, 512, seed=50)
        again = geometry_metrics.sample_points(surface, 512, seed=50)
        assert first.shape == (512, 3)
        assert (first == again).all()
        assert np.abs(first[:, 2]).max() == 0.0
        assert first[:, 0].min() >= 0.0 and first[:, 0].max() <= 1.0

    def test_area_weighting_favours_the_large_triangle(self) -> None:
        points = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [10.1, 10, 0], [10.2, 10, 0], [10.2, 10.1, 0]], dtype=np.float32)
        surface = _surface(points, np.array([[0, 1, 2], [3, 4, 5]]))
        samples = geometry_metrics.sample_points(surface, 2000, seed=50)
        assert (samples[:, 0] > 10.05).mean() < 0.01

    def test_zero_area_and_zero_count_are_errors(self) -> None:
        degenerate = _surface(np.zeros((3, 3), dtype=np.float32), np.array([[0, 1, 2]]))
        with pytest.raises(ValueError, match="zero total area"):
            geometry_metrics.sample_points(degenerate, 8, seed=50)
        plane = _surface(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32), np.array([[0, 1, 2]]))
        with pytest.raises(ValueError, match="must be positive"):
            geometry_metrics.sample_points(plane, 0, seed=50)


class TestDistancesAndCompare:
    def test_identical_surfaces_measure_zero(self, cpu: wp.Device, tmp_path: Path) -> None:
        surface = geometry_metrics.gather_surface(_plane_stage(tmp_path / "a.usda"))
        result = geometry_metrics.compare(surface, surface, samples=256, tolerances_m=[0.005], seed=50, device=cpu, max_distance=10.0)
        assert result["chamfer_m"] == pytest.approx(0.0, abs=1e-6)
        assert result["fscores"][0]["fscore"] == 1.0
        assert result["device"] == "cpu"

    def test_a_known_offset_is_recovered_in_both_directions(self, cpu: wp.Device, tmp_path: Path) -> None:
        base = geometry_metrics.gather_surface(_plane_stage(tmp_path / "base.usda", z=0.0))
        lifted = geometry_metrics.gather_surface(_plane_stage(tmp_path / "lifted.usda", z=0.1))
        result = geometry_metrics.compare(lifted, base, samples=256, tolerances_m=[0.05, 0.2], seed=50, device=cpu, max_distance=10.0)
        assert result["to_reference"]["mean_m"] == pytest.approx(0.1, abs=1e-4)
        assert result["to_candidate"]["mean_m"] == pytest.approx(0.1, abs=1e-4)
        assert result["chamfer_m"] == pytest.approx(0.2, abs=1e-3)
        assert result["hausdorff_sampled_m"] == pytest.approx(0.1, abs=1e-4)
        below, above = result["fscores"]
        assert below["tolerance_m"] == 0.05 and below["fscore"] == 0.0
        assert above["tolerance_m"] == 0.2 and above["fscore"] == 1.0

    def test_a_query_beyond_the_radius_is_an_error_not_a_fallback(self, cpu: wp.Device) -> None:
        plane = _surface(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32), np.array([[0, 1, 2]]))
        mesh = geometry_metrics.build_mesh(plane, cpu)
        with pytest.raises(ValueError, match="no surface within"):
            geometry_metrics.directed_distances(np.array([[0.2, 0.2, 5.0]], dtype=np.float32), mesh, device=cpu, max_distance=1.0)


class TestRequireCuda:
    def test_without_a_cuda_device_the_metrics_refuse_to_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(wp, "get_cuda_device_count", lambda: 0)
        with pytest.raises(geometry_metrics.DeviceError, match="detected none"):
            geometry_metrics.require_cuda()


def _box_points() -> np.ndarray:
    return np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 2.0) for z in (0.0, 3.0)])


class TestColliderProxy:
    def test_icosphere_points_sit_on_the_sphere_and_subdivide(self) -> None:
        points, faces = geometry_metrics.icosphere(np.array([1.0, 2.0, 3.0]), 2.0, subdivisions=2)
        radii = np.linalg.norm(points - np.array([1.0, 2.0, 3.0]), axis=1)
        assert radii == pytest.approx(np.full(len(points), 2.0), abs=1e-9)
        assert len(faces) == 20 * 4**2

    def test_bounding_cube_proxy_closes_the_box(self) -> None:
        points, triangles = geometry_metrics.collider_proxy(_box_points(), np.array([3]), np.array([0, 1, 2]), "boundingCube", qhull_options="QJ", sphere_subdivisions=1)
        surface = _surface(points, triangles)
        assert surface.triangle_count == 12
        assert geometry_metrics.triangle_areas(surface).sum() == pytest.approx(2 * (1 * 2 + 1 * 3 + 2 * 3), rel=1e-6)

    def test_convex_hull_proxy_covers_the_box_area(self) -> None:
        points, triangles = geometry_metrics.collider_proxy(_box_points(), np.array([3]), np.array([0, 1, 2]), "convexHull", qhull_options="QJ", sphere_subdivisions=1)
        assert geometry_metrics.triangle_areas(_surface(points, triangles)).sum() == pytest.approx(22.0, rel=1e-3)

    def test_mesh_simplification_keeps_the_source_triangles(self) -> None:
        source = _box_points()
        points, triangles = geometry_metrics.collider_proxy(source, np.array([3]), np.array([0, 1, 2]), "meshSimplification", qhull_options="QJ", sphere_subdivisions=1)
        assert points is source
        assert triangles.tolist() == [[0, 1, 2]]

    def test_an_uncookable_approximation_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no host-reproducible proxy"):
            geometry_metrics.collider_proxy(_box_points(), np.array([3]), np.array([0, 1, 2]), "convexDecomposition", qhull_options="QJ", sphere_subdivisions=1)


class TestGatherColliderSurface:
    def _collider_stage(self, path: Path, approximation: str | None, *, enabled: bool = True) -> Path:
        from pxr import UsdPhysics

        stage = Usd.Stage.CreateNew(str(path))
        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())
        mesh = _plane(stage, "/World/Panel")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr().Set(enabled)
        if approximation is not None:
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr().Set(approximation)
        _plane(stage, "/World/NoCollider", z=5.0)
        stage.GetRootLayer().Save()
        return path

    def test_only_enabled_colliders_enter_with_their_authored_proxy(self, tmp_path: Path) -> None:
        surface = geometry_metrics.gather_collider_surface(self._collider_stage(tmp_path / "cube.usda", "boundingCube"))
        assert surface.meshes == 1
        assert surface.triangle_count == 12

    def test_a_sphere_approximation_tessellates(self, tmp_path: Path) -> None:
        surface = geometry_metrics.gather_collider_surface(self._collider_stage(tmp_path / "sphere.usda", "boundingSphere"), sphere_subdivisions=1)
        assert surface.triangle_count == 20 * 4

    def test_a_disabled_collider_leaves_nothing_and_fails(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="no enabled mesh collider"):
            geometry_metrics.gather_collider_surface(self._collider_stage(tmp_path / "off.usda", "convexHull", enabled=False))
