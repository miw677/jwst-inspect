from __future__ import annotations

import time

from dtlib import lwir_sensor as ls

SPEC = "/data/shared/assets/digital_twin/inspector_microsat/versions/v3/inspector_spec_v1_2.yaml"


def test_a_target_at_the_lens_draws_a_bounded_disc_and_says_so() -> None:
    config = ls.LwirConfig.from_spec(SPEC)
    sensor = ls.LwirSensor(config, device="cpu")
    ceiling = sensor.settings["defocus_max_px"]
    # a few centimetres puts the target inside the inspector itself, where the optics give a disc far wider than the array
    near = 0.03
    assert config.defocus_blur_px(near) > 4 * ceiling
    started = time.perf_counter()
    disc, _ = sensor.defocus_kernel(near)
    elapsed = time.perf_counter() - started
    assert disc.shape[0] <= ceiling + 3
    assert elapsed < 30.0, f"a capped disc rasterised in {elapsed:.1f} s"
    record = sensor.defocus_record(near)
    assert record["defocus_capped"] and record["defocus_drawn_px"] == ceiling and record["defocus_blur_px"] > ceiling


def test_the_operating_range_is_not_touched_by_the_ceiling() -> None:
    config = ls.LwirConfig.from_spec(SPEC)
    sensor = ls.LwirSensor(config, device="cpu")
    for range_m in (config.focus_distance_m, 15.0, 40.0, 200.0):
        record = sensor.defocus_record(range_m)
        assert not record["defocus_capped"], range_m
        assert record["defocus_drawn_px"] == record["defocus_blur_px"]
    assert sensor.defocus_record(None) == {"defocus_blur_px": None, "defocus_drawn_px": None, "defocus_capped": False}
