"""Parametric parts geometry: connected pieces are found through welded points, pick rules choose the intended piece, and generated parts are closed and correctly placed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from programs import parametric_parts as pp


def _two_triangles_apart() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 5), (1, 0, 5), (0, 1, 5), (1, 1, 5)], dtype=float)
    counts = np.array([3, 3, 3])
    indices = np.array([0, 1, 2, 3, 4, 5, 4, 6, 5])
    return points, counts, indices


def test_pieces_separate_disconnected_faces() -> None:
    points, counts, indices = _two_triangles_apart()
    labels = pp.pieces(points, counts, indices, weld_m=1e-4)
    assert labels[0] != labels[1] and labels[1] == labels[2]


def test_pieces_weld_duplicated_points() -> None:
    points = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=float)
    labels = pp.pieces(points, np.array([3, 3]), np.array([0, 1, 2, 3, 4, 5]), weld_m=1e-4)
    assert labels[0] == labels[1], "faces sharing a position through duplicated points are one piece"


def test_pick_rules() -> None:
    points, counts, indices = _two_triangles_apart()
    stats = pp.piece_stats(points, counts, indices, pp.pieces(points, counts, indices, weld_m=1e-4))
    kept = pp.choose(stats, "largest", set(), None)
    assert kept["faces"] == 2
    far = pp.choose(stats, "farthest_from_kept", {kept["label"]}, kept)
    assert far["faces"] == 1
    with pytest.raises(RuntimeError):
        pp.choose(stats, "largest", {row["label"] for row in stats}, None)


def test_box_and_disc_are_closed() -> None:
    for _points, counts, indices, groups in (pp.box_mesh((1.0, 2.0, 3.0)), pp.disc_mesh(1.0, 0.1, 16)):
        edges: dict[tuple[int, int], int] = {}
        start = 0
        for count in counts:
            face = indices[start:start + count]
            for a, b in zip(face, np.roll(face, -1), strict=True):
                key = (int(min(a, b)), int(max(a, b)))
                edges[key] = edges.get(key, 0) + 1
            start += count
        assert set(edges.values()) == {2}, "every edge is shared by exactly two faces"
        assert sorted(np.concatenate(list(groups.values())).tolist()) == list(range(len(counts)))


def test_frame_matrix_maps_axes() -> None:
    matrix = pp.frame_matrix(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    assert np.allclose(np.array([1.0, 0.0, 0.0]) @ matrix[:3, :3], [0.0, 1.0, 0.0])
    assert np.allclose(np.array([0.0, 0.0, 1.0]) @ matrix[:3, :3], [1.0, 0.0, 0.0])


FIELD = {"axis": 0, "sign": 1.0, "interface": 1.0, "centre": np.array([0.1, -0.2]), "factor": 0.8, "taper": 0.5}


def test_cross_field_identity_forward_and_factor_beyond() -> None:
    points = np.array([(0.5, 2.0, 1.0), (1.0, 2.0, 1.0), (2.0, 2.1, -0.2), (3.0, -1.9, 1.8)])
    moved, scale, _ = pp.cross_field(points, **FIELD)
    assert np.allclose(moved[:2], points[:2])
    assert np.allclose(scale[2:], 0.8)
    assert np.allclose(moved[2:, 0], points[2:, 0])
    assert np.allclose(moved[2:, 1:] - FIELD["centre"], 0.8 * (points[2:, 1:] - FIELD["centre"]))


def test_cross_field_is_continuous_across_the_taper() -> None:
    xs = np.linspace(0.9, 1.6, 2001)
    points = np.c_[xs, np.full_like(xs, 2.0), np.full_like(xs, 1.5)]
    moved, scale, _ = pp.cross_field(points, **FIELD)
    assert np.max(np.abs(np.diff(moved[:, 1]))) < 1e-3
    assert np.all(np.diff(scale) <= 1e-12)


def test_carried_normals_stay_perpendicular_to_deformed_tangents() -> None:
    rng = np.random.default_rng(50)
    points = np.c_[rng.uniform(1.0, 1.5, 64), rng.uniform(-2, 2, 64), rng.uniform(-2, 2, 64)]
    normals = rng.normal(size=(64, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    tangents = np.cross(normals, rng.normal(size=(64, 3)))
    _, scale, slope = pp.cross_field(points, **FIELD)
    carried = pp.cross_field_normals(normals, points, scale, slope, axis=0, centre=FIELD["centre"])
    step = 1e-6
    ahead, _, _ = pp.cross_field(points + step * tangents, **FIELD)
    behind, _, _ = pp.cross_field(points - step * tangents, **FIELD)
    deformed = (ahead - behind) / (2 * step)
    cosine = np.abs(np.sum(carried * deformed, axis=1)) / np.linalg.norm(deformed, axis=1)
    assert cosine.max() < 1e-5


def test_shared_knob_registers_once_and_refuses_conflicting_defaults() -> None:
    seen: list[str] = []

    def knob(name: str, default: float, cast: type = float) -> float:
        if name in seen:
            raise RuntimeError(f"knob {name} registered twice")
        seen.append(name)
        return cast(default)

    config = {"schema": 1, "a": {"knob": "W", "value": 4.4}, "b": [{"knob": "W", "value": 4.4}]}
    settings = pp.resolve_settings(config, knob, spec=Path("spec.yaml"), label_attribute="l", label_instance="i", group2_attribute="g", measured_root="/m", uv_tile_m=1.0)
    assert settings["values"] == {"W": 4.4} and seen == ["W"]
    with pytest.raises(ValueError, match="different defaults"):
        pp.resolve_settings({"schema": 1, "a": {"knob": "V", "value": 1.0}, "b": {"knob": "V", "value": 2.0}}, knob, spec=Path("spec.yaml"), label_attribute="l", label_instance="i", group2_attribute="g", measured_root="/m", uv_tile_m=1.0)
