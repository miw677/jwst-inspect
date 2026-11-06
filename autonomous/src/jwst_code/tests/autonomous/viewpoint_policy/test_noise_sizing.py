"""Feature-noise sizing (noise_sizing.py): its features are the policy's mask_features, the measured change is exact on
constructed cases, only complete val views count, and the written configuration is one learn.py reads."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from autonomous.viewpoint_policy import noise_sizing as NS
from autonomous.viewpoint_policy.atlas import CLASSES, mask_features
from autonomous.viewpoint_policy.env import FeatureNoise


def test_features_are_the_policys_mask_features():
    rng = np.random.default_rng(0)
    for shape in ((12, 16), (40, 30)):
        mask = rng.integers(0, 11, size=shape).astype(np.uint8)
        mask[:, :3] = 0
        mask[mask == 5] = 0                                       # one family absent
        assert np.allclose(NS.features(mask), mask_features(mask), atol=1e-6)


def test_sizing_measures_drops_extras_and_spreads():
    raster, pt = np.zeros((4, 24)), np.zeros((4, 24))
    raster[:, 0], pt[:3, 0] = 0.1, 0.1                          # mirror in every Raster view, lost in one PT view
    pt[0, 3], pt[1, 3] = 0.01, 0.03                               # structure only under PT, in two views
    raster[:, 6], pt[:, 6] = 0.2, 0.4                             # sunshield doubles everywhere, moves 0.2 on x
    pt[:, 7] = 0.2
    change = NS.sizing(raster, pt)
    assert change["drop"]["mirror"] == 0.25 and change["drop"]["sunshield"] == 0.0
    assert change["extra"]["structure"] == 0.5 and change["extra"]["mirror"] == 0.0
    assert change["extra_fraction"] == pytest.approx(list(np.percentile([0.01, 0.03], [10, 90])))
    assert change["fraction_log_sd"]["sunshield"] == pytest.approx(0.0)
    assert change["centroid_sd"]["sunshield"] == pytest.approx(math.sqrt((4 * 0.04) / 8))
    floored = NS.floored(pt, 0.02)                                # below 2 % of the frame: absent
    assert floored[0, 3] == 0.0 and floored[1, 3] == 0.03


def _write_mask(path, mask):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode="L").save(path)


def test_size_reads_every_complete_val_view_and_writes_a_feature_noise(tmp_path):
    pred, rows = tmp_path / "pred", []
    mirror, bus = 1 + CLASSES.index("mirror"), 1 + CLASSES.index("bus")
    for v in range(3):
        for renderer in NS.RENDERERS:
            rows.append({"eval_set": "val", "duplicate_of": None, "physical_view_id": f"v{v}", "renderer": renderer,
                         "flight_id": "f1", "step": 100 * v})
            mask = np.zeros((20, 24), dtype=np.uint8)
            mask[2:10, 2:10] = mirror
            if renderer == "pt":
                mask[15:17, 20:22] = bus                          # a false bus in every PT view
                if v == 0:
                    mask[2:10, 2:10] = 0                          # the mirror lost in one PT view of three
            _write_mask(pred / "f1" / f"{100 * v:08d}" / f"{renderer}.png", mask)
    rows.append({"eval_set": "val", "duplicate_of": None, "physical_view_id": "v9", "renderer": "raster",
                 "flight_id": "f1", "step": 900})                 # no RT or PT prediction: left out
    rows.append({"eval_set": "test", "duplicate_of": None, "physical_view_id": "t0", "renderer": "pt",
                 "flight_id": "f2", "step": 0})                   # not val: left out
    result = NS.size(rows, pred, floors=(0.0,), workers=1)
    pt, rt = result[0.0]["pt"], result[0.0]["rt"]
    assert pt["counts"]["views"] == 3
    assert pt["drop"]["mirror"] == pytest.approx(1 / 3) and pt["extra"]["bus"] == 1.0
    assert rt["drop"]["mirror"] == 0.0 and rt["extra"]["bus"] == 0.0
    assert pt["extra_fraction"] == pytest.approx([4 / 480, 4 / 480])
    config = NS.config(pt, floor=0.0, source={"pred": str(pred)})
    path = tmp_path / "noise.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    noise = FeatureNoise.from_config(json.loads(path.read_text(encoding="utf-8")))
    assert noise.drop[CLASSES.index("mirror")] == pytest.approx(1 / 3)
    assert noise.extra[CLASSES.index("bus")] == 1.0
    assert noise.extra_fraction == pytest.approx((4 / 480, 4 / 480))
