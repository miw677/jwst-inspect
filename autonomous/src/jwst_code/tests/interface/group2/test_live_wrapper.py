"""Card 2.2: the live wrapper returns Group 2's observation record shape over a checkpoint our loader opens."""
from __future__ import annotations

import json

import numpy as np
import pytest

from interface.group2 import live_wrapper as lw

torch = pytest.importorskip("torch")

CLASSES = {"background": 0, "mirror": 1, "structure": 2, "sunshield": 3, "bus": 4, "solar_array": 5, "antenna": 6,
           "sensor": 7, "mli": 8, "inspector": 9}


class StripeNet(torch.nn.Module):
    """Predicts mirror on the left half, sunshield on the right half, at any input size, with a known confidence."""

    def forward(self, x):
        n, _, h, w = x.shape
        logits = torch.zeros(n, 10, h, w)
        logits[:, 1, :, : w // 2] = 4.0
        logits[:, 3, :, w // 2:] = 4.0
        return logits


def make_model(**kw):
    meta = {"schema": "g3-seg-checkpoint-v1", "model": "stripes", "classes": CLASSES,
            "input": {"layout": "RGB", "scale": "1/255", "mean": None, "std": None, "resolution": [64, 32], "mode": "native"},
            "logit_bias": None, "provenance": {"note": "test fixture"}}
    return lw.LiveSegmenter(StripeNet(), meta, device="cpu", **kw)


def test_observe_returns_group2s_record_shape_with_hypotheses_and_mask():
    model = make_model()
    rgb = np.full((32, 64, 3), 128, dtype=np.uint8)
    obs = model.observe(rgb, "rgb_rt_0001", acquired_at=1_700_000_000.0, include_mask=True)
    assert obs["status"] == "valid" and obs["valid"] is True and obs["reason"] is None
    for key in ("observation_kind", "contract_hint", "privilege_profile", "source_image_id", "acquired_at", "arrived_at",
                "emitted_at", "inference_ms", "model_id", "model_revision", "checkpoint_sha256", "class_table",
                "core_classes", "confidence_definition", "input", "hypotheses", "frame_mean_confidence", "scope"):
        assert key in obs, key
    assert obs["privilege_profile"] == "sensor_conditioned" and obs["confidence_definition"] == "uncalibrated_model_score"
    assert obs["input"] == {"height": 32, "width": 64, "lit_fraction": 1.0, "resized_to": None}
    assert set(obs["hypotheses"]) == {"mirror", "sunshield"}
    mirror = obs["hypotheses"]["mirror"]
    assert mirror["area_px"] == 32 * 32 and mirror["area_fraction"] == pytest.approx(0.5) and mirror["core_class"] is True
    assert mirror["bbox_xyxy_px"] == [0, 0, 32, 32] and obs["hypotheses"]["sunshield"]["bbox_xyxy_px"] == [32, 0, 64, 32]
    expected = float(np.exp(4.0) / (np.exp(4.0) + 9))             # softmax maximum of the stripe net's logits
    assert mirror["mean_confidence"] == pytest.approx(expected, abs=1e-3) and obs["frame_mean_confidence"] == mirror["mean_confidence"]
    assert obs["mask"].shape == (32, 64) and obs["mask"].dtype == np.uint8 and int(obs["mask"][0, 0]) == 1 and int(obs["mask"][0, 63]) == 3
    assert set(obs["core_classes"]) == {"sunshield", "mirror", "bus"} and obs["class_table"]["1"] == "mirror"
    assert obs["scope"]["provenance"] == {"note": "test fixture"} and obs["inference_ms"] >= 0
    json.dumps({k: v for k, v in obs.items() if k != "mask"})      # the record is JSON-serializable without the mask


def test_resizes_to_the_checkpoint_resolution_and_brings_the_mask_back():
    model = make_model()
    obs = model.observe(np.full((20, 100, 3), 200, dtype=np.uint8), "big", include_mask=True)
    assert obs["input"]["resized_to"] == {"width": 64, "height": 32} and obs["mask"].shape == (20, 100)
    assert obs["hypotheses"]["mirror"]["bbox_xyxy_px"][2] == 50


def test_bad_inputs_report_a_status_and_never_raise():
    model = make_model()
    assert model.observe(None, "none")["status"] == "not_available"
    wrong = model.observe(np.zeros((32, 64), dtype=np.uint8), "2d")
    assert wrong["status"] == "invalid" and "expected HxWx3 uint8" in wrong["reason"] and wrong["valid"] is False
    dark = model.observe(np.zeros((32, 64, 3), dtype=np.uint8), "dark")
    assert dark["status"] == "invalid" and dark["reason"].startswith("content floor") and dark["hypotheses"] == {}


def test_low_confidence_status_follows_the_frame_mean():
    model = make_model(low_confidence_mean=0.999)
    obs = model.observe(np.full((32, 64, 3), 128, dtype=np.uint8), "x")
    assert obs["status"] == "low_confidence" and obs["valid"] is True


def test_iou_per_class_leaves_out_absent_families_and_ignored_pixels():
    pred = np.array([[1, 1, 3, 3]], dtype=np.uint8)
    truth = np.array([[1, 3, 3, 255]], dtype=np.uint8)
    names = list(CLASSES)
    assert lw.iou_per_class(pred, truth, names) == {"mirror": 0.5, "sunshield": 0.5}, "the ignored pixel counts for neither side"
