"""CPU tests of cnav_dr, the whole-view photometric randomization behind the policy's DR images of Christian's views.
Run with autonomous/src/jwst_code (PR #335's G2_benchmark) and autonomous/src/camera_nav_vp on PYTHONPATH."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import cnav_dr  # noqa: E402

T = pytest.importorskip("G2_benchmark.training.data")

NEUTRAL_SENSOR = {"gain": [1.0, 1.0], "white_balance": 0.0, "gamma": [1.0, 1.0], "blur_p": 0.0,
                  "blur_sigma_px": [0.3, 0.3], "read_noise": [0.0, 0.0], "shot_noise": [0.0, 0.0]}


def write_config(tmp_path: Path, **values) -> Path:
    config = {"aug": "sensor", "sensor": dict(T.SENSOR_RANDOMIZATION), "parts": {}, "background": {"p": 1.0},
              "reflection": {"p": 1.0}, "ramp": None, "copy_paste": None, "raster_variants": None, **values}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def write_view(folder: Path, class_ids: dict) -> tuple[np.ndarray, np.ndarray]:
    """A 48 x 64 view: dark sky (value 3), a mirror block (value 120) and a bus block (value 50), with the inspector in
    one corner and an unlabelled strip, written as component_ids.png and component_labels.json."""
    folder.mkdir(parents=True, exist_ok=True)
    rgb = np.full((48, 64, 3), 3, dtype=np.uint8)
    ids = np.full((48, 64), class_ids["background"], dtype=np.uint8)
    rgb[8:20, 10:30], ids[8:20, 10:30] = 120, class_ids["mirror"]
    rgb[26:40, 34:56], ids[26:40, 34:56] = 50, class_ids["bus"]
    ids[:4, :4] = class_ids["inspector"]
    ids[44:, :] = 255
    Image.fromarray(ids).save(folder / "component_ids.png")
    (folder / "component_labels.json").write_text(json.dumps({"class_ids": class_ids}), encoding="utf-8")
    return rgb, ids


def test_family_ids_maps_by_name_not_by_number(tmp_path):
    shuffled = {"background": 0, "bus": 1, "structure": 2, "sunshield": 3, "mirror": 4, "solar_array": 5,
                "antenna": 6, "sensor": 7, "mli": 8, "inspector": 9}
    write_view(tmp_path / "v", shuffled)
    ids = cnav_dr.family_ids(tmp_path / "v")
    assert ids[10, 12] == cnav_dr.PART_NAMES.index("mirror") + 1
    assert ids[30, 40] == cnav_dr.PART_NAMES.index("bus") + 1
    assert ids[30, 5] == 0                                          # empty space
    assert ids[1, 1] == cnav_dr.OTHER and ids[46, 30] == cnav_dr.OTHER   # inspector and unlabelled: neither


def test_draws_are_reproducible_and_differ(tmp_path):
    standard = {name: k for k, name in enumerate(("background", *cnav_dr.PART_NAMES, "inspector"))}
    rgb, _ = write_view(tmp_path / "v", standard)
    ids = cnav_dr.family_ids(tmp_path / "v")
    randomizer = cnav_dr.Randomizer(write_config(tmp_path, parts={"mirror_brightness": [0.5, 2.0]}), seed=50)
    first, again = randomizer.randomize(rgb, ids, 0, 7), randomizer.randomize(rgb, ids, 0, 7)
    assert first.dtype == np.uint8 and first.shape == rgb.shape
    assert np.array_equal(first, again)
    assert not np.array_equal(first, randomizer.randomize(rgb, ids, 1, 7))     # another draw
    assert not np.array_equal(first, randomizer.randomize(rgb, ids, 0, 8))     # another view
    assert randomizer.record()["order"] == ["reflection", "background", "parts", "sensor"]


def test_randomization_changes_values_never_positions(tmp_path):
    """Only the bus is brightened (x2, everything else neutral): every bus pixel doubles and every other pixel keeps
    its value, so nothing in the frame moves."""
    standard = {name: k for k, name in enumerate(("background", *cnav_dr.PART_NAMES, "inspector"))}
    rgb, _ = write_view(tmp_path / "v", standard)
    ids = cnav_dr.family_ids(tmp_path / "v")
    config = write_config(tmp_path, sensor=NEUTRAL_SENSOR, parts={"bus_brightness": [2.0, 2.0]}, background=None,
                          reflection=None)
    out = cnav_dr.Randomizer(config, seed=50).randomize(rgb, ids, 3, 0)
    bus = ids == cnav_dr.PART_NAMES.index("bus") + 1
    assert np.all(out[bus] == 100)
    assert np.array_equal(out[~bus], rgb[~bus])


@pytest.mark.parametrize("values", [{"aug": "geo_photo"}, {"ramp": {"epochs": 10, "start": 0.25}},
                                    {"copy_paste": {"p": 0.5, "max_parts": 2}}, {"raster_variants": {"runs": []}}])
def test_settings_that_cannot_apply_to_a_whole_view_are_refused(tmp_path, values):
    with pytest.raises(ValueError):
        cnav_dr.Randomizer(write_config(tmp_path, **values))


def test_image_and_ids_must_match_in_size(tmp_path):
    randomizer = cnav_dr.Randomizer(write_config(tmp_path))
    with pytest.raises(ValueError):
        randomizer.randomize(np.zeros((10, 12, 3), np.uint8), np.zeros((10, 13), np.uint8), 0, 0)
