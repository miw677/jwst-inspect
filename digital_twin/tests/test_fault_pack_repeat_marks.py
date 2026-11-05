"""The pack marks each footprint mask of a repeated scene with the release's repeat verdict, so a marginal damage never counts as an image-only positive or negative; a scene the release did not repeat keeps an empty verdict, and a repeated scene's mask without a verdict is refused."""

from __future__ import annotations

import json

import pytest

from dtlib import fault_pack as fp

PRIMARY = "anomaly_scene_combined_v1__20261009T210557Z__apmc5__8d5df0"
RUNS = {"combined_scene": PRIMARY, "tear_scene": "anomaly_scene_tear_v1__20261009T050729Z__apmc5__9a378c"}
ATTEMPTS = json.dumps([PRIMARY, "anomaly_scene_combined_v1__20261009T210557Z__apmc5__e60a02"])


def verdict(key, capture, footprint, status, reason=None):
    return {"scene": "combined_full", "repeat_attempts": ATTEMPTS, "anomaly_key": key, "capture": capture, "footprint": footprint, "status": status, "marginal_reason": reason}


VERDICTS = [verdict("A0501", "grazing_relief/A0501_closeup", "coating_loss", "visible"),
            verdict("A0501", "grazing_relief/A0501_closeup", "relief", "marginal", "status flips across repeats")]


def test_exposure_variants_follow_their_render_without_a_status_of_their_own():
    masks = [{"stage": "combined_scene", "mask": "sensor/ev+0/A0501__coating_loss__grazing_relief__A0501_closeup__ev+0__damage_mask.npy"},
             {"stage": "combined_scene", "mask": "sensor/ev-1/A0501__relief__grazing_relief__A0501_closeup__ev-1__damage_mask.npy"}]
    out = fp.repeat_marks(masks, RUNS, VERDICTS)
    assert [(m["repeat_status"], m["repeat_base_status"], m["marginal"], m["image_only_eligible"]) for m in out] == [(None, "visible", False, True), (None, "marginal", True, False)]
    assert out[1]["marginal_reason"].startswith("exposure variant ev-1 of a marginal render")


def test_an_exposure_variant_whose_render_has_no_verdict_is_refused():
    masks = [{"stage": "combined_scene", "mask": "sensor/ev+1/A0502__coating_loss__mirror_specular__A0502_survey__ev+1__damage_mask.npy"}]
    with pytest.raises(ValueError, match="no repeat verdict"):
        fp.repeat_marks(masks, RUNS, VERDICTS)


def test_combined_masks_carry_their_verdict_and_marginal_ones_leave_image_only():
    masks = [{"stage": "combined_scene", "mask": "A0501__coating_loss__grazing_relief__A0501_closeup__damage_mask.npy"},
             {"stage": "combined_scene", "mask": "A0501__relief__grazing_relief__A0501_closeup__damage_mask.npy"}]
    out = fp.repeat_marks(masks, RUNS, VERDICTS)
    assert [(m["repeat_status"], m["marginal"], m["image_only_eligible"]) for m in out] == [("visible", False, True), ("marginal", True, False)]
    assert out[1]["marginal_reason"] == "status flips across repeats"
    assert out[0]["repeat_scene"] == "combined_full"


def test_a_stage_the_release_did_not_repeat_keeps_an_empty_verdict():
    out = fp.repeat_marks([{"stage": "tear_scene", "mask": "A0003__grazing_relief__closeup__damage_mask.npy"}], RUNS, VERDICTS)
    assert (out[0]["repeat_status"], out[0]["marginal"], out[0]["image_only_eligible"]) == (None, False, True)


def test_a_repeated_scene_mask_without_a_verdict_is_refused():
    masks = [{"stage": "combined_scene", "mask": "A0502__coating_loss__mirror_specular__A0502_survey__damage_mask.npy"}]
    with pytest.raises(ValueError, match="no repeat verdict"):
        fp.repeat_marks(masks, RUNS, VERDICTS)
