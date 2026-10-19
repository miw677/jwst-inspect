"""Expert relabelling: perturbed copies of recorded rows carry the memoryless teacher's command and nothing else."""
from dataclasses import asdict, replace

import pytest
import torch

from autonomous.behavior_cloning import expert_relabel as relabel
from autonomous.behavior_cloning.bc_model import IN_POINTING, FeatureEncoder
from autonomous.environment.definitions import MissionPhase
from tests.autonomous.behavior_cloning.fixtures import cruise_states, cruise_teacher_config, tensor_body_mission


def _recorded(count, seed=4):
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    inputs, actions = cruise_states(mission, policy, count, seed=seed)
    encoder = FeatureEncoder(mission)
    return mission, policy, encoder, encoder.pack(inputs), actions


def test_copies_are_perturbed_parents_with_the_memoryless_teacher_label():
    mission, policy, encoder, packed, _ = _recorded(400)
    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    rows, labels, copy_phases, report = relabel.relabel_perturbed_rows(
        encoder, asdict(policy), packed, phases, generator=torch.Generator().manual_seed(9))
    assert report["requested"] == round(relabel.RELABEL_FRACTION * len(packed)) == 100
    assert 0 < report["kept"] == len(rows) == len(labels) == len(copy_phases) <= report["requested"]
    assert report["schema"] == relabel.RELABEL_SCHEMA and report["phase_samples"] == {str(int(MissionPhase.INSPECT)): report["kept"]}
    # Positions are never perturbed, so every copy identifies its parent; every copy differs from it elsewhere.
    parents = torch.cdist(rows[:, relabel.POSITION], packed[:, relabel.POSITION]).argmin(dim=1)
    assert torch.equal(rows[:, relabel.POSITION], packed[parents][:, relabel.POSITION])
    assert not torch.equal(rows, packed[parents]) and all(not torch.equal(r, p) for r, p in zip(rows, packed[parents]))
    torch.testing.assert_close(labels, relabel.MemorylessTeacher(encoder, asdict(policy)).act(rows))
    assert (labels.abs() < relabel.SATURATION).all()
    again = relabel.relabel_perturbed_rows(encoder, asdict(policy), packed, phases,
                                           generator=torch.Generator().manual_seed(9))
    assert torch.equal(again[0], rows) and again[3]["parents_sha256"] == report["parents_sha256"]
    assert sum(report["kinds_applied"].values()) >= report["kept"]
    assert report["requested"] == report["kept"] + report["unchanged"] + report["saturated"]


def test_excluded_rows_never_become_parents_and_rates_reach_the_boresight():
    mission, policy, encoder, packed, _ = _recorded(300)
    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    allowed = torch.arange(12)
    exclude = torch.arange(12, len(packed))
    rows, _, _, report = relabel.relabel_perturbed_rows(encoder, asdict(policy), packed, phases,
                                                        generator=torch.Generator().manual_seed(2), exclude=exclude)
    assert report["excluded_rows"] == len(exclude) and report["requested"] == len(allowed)
    parents = torch.cdist(rows[:, relabel.POSITION], packed[:, relabel.POSITION]).argmin(dim=1)
    assert set(parents.tolist()) <= set(allowed.tolist())
    rows, _, _, _ = relabel.relabel_perturbed_rows(encoder, asdict(policy), packed, phases,
                                                   generator=torch.Generator().manual_seed(3))
    parents = torch.cdist(rows[:, relabel.POSITION], packed[:, relabel.POSITION]).argmin(dim=1)
    boresight, _, _ = relabel.boresight_axes(packed[parents])
    delta = rows[:, relabel.ANGULAR_VELOCITY] - packed[parents][:, relabel.ANGULAR_VELOCITY]
    # Nominal rows carry no body rate about the boresight; the copies must, or roll-rate damping stays unidentified.
    assert ((delta * boresight).sum(dim=1).abs() > 1e-3).any()


def test_scalar_and_per_row_magnitudes_agree_and_saturated_labels_are_dropped():
    mission, policy, encoder, packed, _ = _recorded(50)
    axis = relabel.boresight_axes(packed)[1]
    torch.testing.assert_close(relabel.rotate_attitude(packed, axis, 2.0),
                               relabel.rotate_attitude(packed, axis, torch.full((len(packed), 1), 2.0)))
    torch.testing.assert_close(relabel.shift_range(packed, mission, 0.1),
                               relabel.shift_range(packed, mission, torch.full((len(packed), 1), 0.1)))
    torch.testing.assert_close(relabel.rotate_goal(packed, 5.0), relabel.rotate_goal(packed, torch.full((len(packed),), 5.0)))
    torch.testing.assert_close(relabel.rotate_attitude(packed, axis, torch.tensor([2.0])),
                               relabel.rotate_attitude(packed, axis, 2.0))
    scaled = packed.clone()
    scaled[:, IN_POINTING] *= 3.0
    torch.testing.assert_close(relabel.pointing_unit(scaled), relabel.pointing_unit(packed))
    rotated = relabel.rotate_attitude(packed, axis, 2.0)
    assert (rotated[:, relabel.QUATERNION][:, 3] >= 0).all()
    assert not torch.equal(rotated[:, relabel.QUATERNION], packed[:, relabel.QUATERNION])
    assert torch.equal(rotated[:, relabel.POSITION], packed[:, relabel.POSITION])
    # A teacher whose every command saturates leaves no usable label: the copies are dropped, not kept at +-1.
    greedy = replace(policy, velocity_gain_per_s=50.0, attitude_gain_per_s2=50.0)
    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    rows, labels, _, report = relabel.relabel_perturbed_rows(encoder, asdict(greedy), packed, phases,
                                                             generator=torch.Generator().manual_seed(1))
    assert report["kept"] == len(rows) == len(labels) == 0 and report["requested"] > 0


def test_a_drawn_kind_that_changes_nothing_is_not_a_perturbation():
    mission, policy, encoder, packed, _ = _recorded(400)
    packed[:, IN_POINTING] = 0.0   # "hold the current boresight": rotating a zero pointing vector changes nothing
    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    rows, _, _, report = relabel.relabel_perturbed_rows(encoder, asdict(policy), packed, phases,
                                                        generator=torch.Generator().manual_seed(9))
    parents = torch.cdist(rows[:, relabel.POSITION], packed[:, relabel.POSITION]).argmin(dim=1)
    assert 0 < report["kept"] == len(rows) and report["unchanged"] > report["requested"] // 16
    assert all(not torch.equal(r, p) for r, p in zip(rows, packed[parents]))


@pytest.mark.parametrize("rows, exclude_all", [(0, False), (2, False), (50, True)])
def test_empty_and_fully_excluded_splits_yield_no_copies(rows, exclude_all):
    """No rows, too few rows for one copy (round(0.25 * 2) == 0) and a split whose every row is a gate probe row
    (the fixture datasets' validation split) all return empty copies that tensors() can still concatenate."""
    _, policy, encoder, packed, _ = _recorded(50)
    packed = packed[:rows]
    phases = torch.full((rows,), int(MissionPhase.INSPECT), dtype=torch.int32)
    exclude = torch.arange(rows) if exclude_all else None
    copies, labels, copy_phases, report = relabel.relabel_perturbed_rows(
        encoder, asdict(policy), packed, phases, generator=torch.Generator().manual_seed(1), exclude=exclude)
    assert copies.shape == (0, packed.shape[1]) and labels.shape == (0, 6) and copy_phases.shape == (0,)
    assert copy_phases.dtype == phases.dtype and encoder.frame(copies).shape == (0, encoder.frame(packed).shape[1])
    assert report["recorded_rows"] == rows and report["excluded_rows"] == (rows if exclude_all else 0)
    assert report["requested"] == report["kept"] == 0 and report["phase_samples"] == {}
    assert sum(report["kinds_applied"].values()) == 0
