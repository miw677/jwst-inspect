"""Class policy: the manifest table, the Inspector and ignore rules for loss, metrics and the cross-renderer scope."""
import numpy as np
import pytest

from G2_benchmark.models.taxonomy import (
    CORE_NAMES, IGNORE_ID, NUM_CLASSES, class_table, consensus_target, loss_target, metric_target)
from interface.group2.component_gt import FAMILY_IDS


def test_class_table_matches_the_component_gt_family_table():
    table = class_table(dict(FAMILY_IDS))
    assert table["names"] == ["background", "mirror", "structure", "sunshield", "bus", "solar_array", "antenna",
                              "sensor", "mli", "inspector"]
    assert table["scored_ids"] == list(range(1, 9)) and table["inspector_id"] == 9 and NUM_CLASSES == 10
    assert table["core_names"] == list(CORE_NAMES) == ["sunshield", "mirror", "bus"]
    assert table["scored_names"] == table["names"][1:9]


@pytest.mark.parametrize("edit", [
    lambda t: t.pop("inspector"), lambda t: t.update(inspector=10), lambda t: t.update(background=11),
    lambda t: t.update(bus=3), lambda t: t.update(mirror=1.0)])
def test_class_table_refuses_other_tables(edit):
    table = dict(FAMILY_IDS)
    edit(table)
    with pytest.raises(ValueError):
        class_table(table)


def test_target_rules_ignore_the_inspector_and_rt_ignore_for_raster():
    gt = np.array([[0, 1, 9], [3, 255, 8]], dtype=np.uint8)
    target = metric_target(gt)
    assert target.tolist() == [[0, 1, 255], [3, 255, 8]] and gt[0, 2] == 9          # copy, input untouched
    rt = np.array([[0, 255, 1], [3, 3, 255]], dtype=np.uint8)
    raster = np.array([[0, 3, 1], [3, 3, 4]], dtype=np.uint8)
    assert loss_target(raster, rt).tolist() == [[0, 255, 1], [3, 3, 255]]
    assert loss_target(raster).tolist() == raster.tolist()
    assert consensus_target(np.array([[1, 2, 9, 255]], np.uint8), np.array([[1, 3, 9, 255]], np.uint8)).tolist() == [
        [1, IGNORE_ID, IGNORE_ID, IGNORE_ID]]


def test_targets_refuse_values_outside_the_table():
    with pytest.raises(ValueError, match="outside the family table"):
        metric_target(np.array([[0, 10]], dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        metric_target(np.array([[0, 1]], dtype=np.int64))
    with pytest.raises(ValueError, match="same shape"):
        loss_target(np.zeros((2, 2), np.uint8), np.zeros((2, 3), np.uint8))
