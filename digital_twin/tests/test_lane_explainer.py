"""The film path, the grid composer, the keep-normals lanes and compressed buffers behave as declared on inputs with known answers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dtlib import film, lanes, raster

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = ROOT / "config/lanes/raster_lanes_v1.yaml"
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


def test_spline_passes_through_every_keyframe() -> None:
    keys = np.array([[0.0, 0.0, 0.0], [4.0, 1.0, 0.0], [5.0, 5.0, 2.0], [0.0, 6.0, 1.0]])
    dense, params = film.catmull_rom(keys, 4000)
    for key in keys:
        assert np.linalg.norm(dense - key, axis=1).min() < 1e-6
    assert np.all(np.diff(params) >= 0)


def test_speed_profile_starts_and_ends_at_rest_and_is_monotonic() -> None:
    fraction = np.linspace(0.0, 1.0, 1001)
    covered = film.speed_profile(fraction, 0.1)
    assert covered[0] == pytest.approx(0.0) and covered[-1] == pytest.approx(1.0)
    assert np.all(np.diff(covered) >= -1e-12)
    speed = np.diff(covered)
    assert speed[0] < speed[500] and speed[-1] < speed[500]
    with pytest.raises(ValueError):
        film.speed_profile(fraction, 0.5)


def test_camera_path_has_the_frames_asked_for_and_reaches_its_keyframes() -> None:
    keys = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [-10.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    path = film.camera_path(keys, np.zeros_like(keys), 240, ease=0.1, samples=20000)
    assert path.positions.shape == (240, 3) and path.looks.shape == (240, 3)
    assert path.keyframe_to_nearest_frame_m.max() <= path.step_m.max()
    assert np.allclose(path.positions[0], keys[0]) and np.allclose(path.positions[-1], keys[-1])


@pytest.mark.skipif(not FONT.is_file(), reason="the pinned DejaVu font is not installed here")
def test_grid_composer_lays_out_cells_legend_and_inset() -> None:
    image = np.zeros((108, 192, 4), dtype=np.uint8)
    image[40:60, 80:120, :3] = 255
    cells = [film.Cell(image, f"lane {i}", "traces", "0.0 levels", (240, 240, 240)) for i in range(7)]
    canvas = film.compose_grid(cells, columns=4, cell_px=(192, 108), title="t", stamp="s", font_path=FONT, inset=(40, 80, 16), inset_scale=2, legend=["legend"])
    assert canvas.size == (4 * 192, 52 + 2 * (58 + 108 + 30))
    pixels = np.asarray(canvas)
    assert pixels[52 + 58 + 50, 100].sum() > 0


def test_keep_normals_raster_lanes_exist_and_keep_their_inputs() -> None:
    catalogue = lanes.load_catalogue(CATALOGUE)
    for lane_id, backend in (("storm_preview_normals", "storm"), ("nvdiffrast_preview_normals", "nvdiffrast")):
        lane = catalogue[lane_id]
        assert lane.backend == backend and lane.material_model == "preview" and lane.preview_normal_inputs == "keep"
    assert catalogue["storm_preview"].preview_normal_inputs == "drop"


def test_load_view_reads_compressed_buffers(tmp_path: Path) -> None:
    lane = lanes.load_catalogue(CATALOGUE)["nvdiffrast_preview_normals"]
    hdr = np.zeros((4, 6, 4), dtype=np.float32)
    hdr[1:3, 2:4, :3] = 2.0
    distance = np.full((4, 6), np.inf, dtype=np.float32)
    distance[1:3, 2:4] = 5.0
    np.savez_compressed(tmp_path / "v__HdrColor.npz", array=hdr)
    np.savez_compressed(tmp_path / "v__distance_to_camera.npz", array=distance)
    payload = {"scene": {"classes": {"BACKGROUND": 0}}, "captures": [{"view": "v", "buffers": {"HdrColor": {"path": "v__HdrColor.npz"}, "distance_to_camera": {"path": "v__distance_to_camera.npz"}}, "timing": {"median_total_ms": 12.0}}]}
    (tmp_path / "nvdiffrast_capture.json").write_text(json.dumps(payload))
    result = raster.ProbeResult(lane.id, "MEASURED", tmp_path, tmp_path / "nvdiffrast_capture.json", payload)
    frame = raster.load_view(lane, result, "v", gain=0.5)
    assert frame["rgba"][1, 2, 0] == 255 and frame["rgba"][0, 0, 0] == 0
    assert np.isfinite(frame["distance"]).sum() == 4
    assert frame["renderer_s"] == pytest.approx(0.012)
    assert hashlib.sha256(np.ascontiguousarray(np.load(tmp_path / "v__HdrColor.npz")["array"]).tobytes()).hexdigest() == hashlib.sha256(hdr.tobytes()).hexdigest()
