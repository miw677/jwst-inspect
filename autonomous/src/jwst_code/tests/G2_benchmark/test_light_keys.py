"""Light keys: the one mapping from the 12 recorded L0 light prim paths to the keys of RTX cases and Raster subsets."""
import pytest

from G2_benchmark.raster import light_keys
from G2_benchmark.raster import rtx_calibration as rtx


ENVIRONMENT = "/World/envs/env_0/Environment"
LAMP = "/World/envs/env_0/Inspector/Visual/{side}ArmPivot/Arm/Floodlights/{level}/Pan/Tilt/Light"
# The 12 light paths every L0 capture manifest records (as in the RTX calibration fixtures), with their keys.
REAL_LIGHTS = {
    f"{ENVIRONMENT}/Sun": "sun",
    f"{ENVIRONMENT}/StarDome": "dome",
    f"{ENVIRONMENT}/InspectionFillPositiveX": "fill_pos_x",
    f"{ENVIRONMENT}/InspectionFillNegativeX": "fill_neg_x",
    f"{ENVIRONMENT}/InspectionFillPositiveY": "fill_pos_y",
    f"{ENVIRONMENT}/InspectionFillNegativeY": "fill_neg_y",
    f"{ENVIRONMENT}/InspectionFillPositiveZ": "fill_pos_z",
    f"{ENVIRONMENT}/InspectionFillNegativeZ": "fill_neg_z",
    LAMP.format(side="Left", level="Top"): "lamp_left_top",
    LAMP.format(side="Left", level="Bottom"): "lamp_left_bottom",
    LAMP.format(side="Right", level="Top"): "lamp_right_top",
    LAMP.format(side="Right", level="Bottom"): "lamp_right_bottom",
}


def test_every_real_l0_light_path_maps_to_its_key():
    assert len(REAL_LIGHTS) == 12 and set(REAL_LIGHTS.values()) == set(light_keys.LIGHT_KEYS)
    for path, key in REAL_LIGHTS.items():
        assert light_keys.light_key(path) == key
    assert light_keys.light_key(f"{ENVIRONMENT}/ExtraLight") is None
    assert light_keys.light_key(f"{ENVIRONMENT}/SunDisc") is None
    assert light_keys.FILL_KEYS == ("fill_pos_x", "fill_neg_x", "fill_pos_y", "fill_neg_y", "fill_pos_z", "fill_neg_z")
    assert light_keys.LAMP_KEYS == ("lamp_left_top", "lamp_left_bottom", "lamp_right_top", "lamp_right_bottom")
    # The RTX calibration names its single-light cases by the same keys, in the same render order.
    assert rtx.SINGLE_LIGHT_CASES == light_keys.LIGHT_KEYS


def test_a_complete_light_set_is_named_by_key_and_gaps_or_extras_are_refused():
    paths = list(REAL_LIGHTS)
    named = light_keys.light_paths_by_key(paths)
    assert list(named) == list(light_keys.LIGHT_KEYS)
    assert all(REAL_LIGHTS[path] == key for key, path in named.items())
    with pytest.raises(ValueError, match="Unexpected"):
        light_keys.light_paths_by_key([*paths, f"{ENVIRONMENT}/ExtraLight"])
    with pytest.raises(ValueError, match="duplicate"):
        light_keys.light_paths_by_key([*paths, f"/Other{ENVIRONMENT}/Sun"])
    with pytest.raises(ValueError, match="missing"):
        light_keys.light_paths_by_key(paths[:-1])


def test_a_requested_subset_is_resolved_in_request_order():
    paths = list(REAL_LIGHTS)
    assert light_keys.select_light_paths(["fill_neg_z", "sun"], paths) == {
        "fill_neg_z": f"{ENVIRONMENT}/InspectionFillNegativeZ", "sun": f"{ENVIRONMENT}/Sun"}
    assert light_keys.require_keys(("sun", "lamp_left_top")) == ("sun", "lamp_left_top")
    with pytest.raises(ValueError, match="Unknown"):
        light_keys.require_keys(["moon"])
    with pytest.raises(ValueError, match="distinct"):
        light_keys.require_keys(["sun", "sun"])
    with pytest.raises(ValueError, match="distinct"):
        light_keys.require_keys([])
    # The Raster scene has no dome light, so a dome subset matches none of its lights.
    raster_lights = [path for path, key in REAL_LIGHTS.items() if key != "dome"]
    with pytest.raises(ValueError, match="matches 0"):
        light_keys.select_light_paths(["dome"], raster_lights)
