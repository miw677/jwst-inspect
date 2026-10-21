"""Expert relabelling: perturbed copies of recorded rows carry the memoryless teacher's command and nothing else."""
from dataclasses import asdict, replace

import pytest
import torch

from autonomous.behavior_cloning import expert_relabel as relabel
from autonomous.behavior_cloning.bc_model import (
    IN_NAVIGATION_GOAL, IN_POINTING, IN_TARGET_ATTITUDE, V1_INPUT_SIZE, FeatureEncoder,
)
from autonomous.controllers.guided_scripted_controller import GuidedScriptedFlightController
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import MissionPhase, ScriptedControllerConfig
from tests.autonomous.behavior_cloning.data_bc_v3.viewpoint_states import (
    assert_golden, golden, golden_cruise_rows, golden_json, viewpoint_states, without_guidance,
)
from tests.autonomous.behavior_cloning.fixtures import (
    angle_deg, cruise_states, cruise_teacher_config, tensor_body_mission,
)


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
    assert report["schema"] == relabel.RELABEL_SCHEMA
    assert report["phase_samples"] == {str(int(MissionPhase.INSPECT)): report["kept"]}
    # Positions are never perturbed, so every copy identifies its parent; every copy differs from it elsewhere.
    parents = torch.cdist(rows[:, relabel.POSITION], packed[:, relabel.POSITION]).argmin(dim=1)
    assert torch.equal(rows[:, relabel.POSITION], packed[parents][:, relabel.POSITION])
    assert not torch.equal(rows, packed[parents]) and all(not torch.equal(r, p) for r, p in zip(rows, packed[parents]))
    teacher = relabel.MemorylessTeacher(encoder, asdict(policy))
    assert type(teacher.controller) is GuidedScriptedFlightController
    torch.testing.assert_close(labels, teacher.act(rows))
    # On Total rows the guided teacher is the plain memoryless Scripted law, bit for bit.
    scripted = ScriptedFlightController(mission, teacher.controller.policy_cfg)
    scripted.reset()
    assert torch.equal(labels, scripted.act(**without_guidance(encoder.unpack(rows))))
    assert (labels.abs() < relabel.SATURATION).all()
    assert report["kinds_applied"]["target_attitude"] == report["kinds_applied"]["goal_arc"] == 0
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
    torch.testing.assert_close(relabel.rotate_goal(packed, 5.0),
                               relabel.rotate_goal(packed, torch.full((len(packed),), 5.0)))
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


def test_total_rows_are_perturbed_and_labelled_exactly_as_before_viewpoint_guidance():
    """The four Total kinds draw first, so an upgraded Total split yields the frozen pre-change copies and labels."""
    data = golden()
    packed, _ = golden_cruise_rows(data)
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    rows, labels, _, report = relabel.relabel_perturbed_rows(
        FeatureEncoder(mission), asdict(policy), packed, phases, generator=torch.Generator().manual_seed(9),
        exclude=torch.arange(0, len(packed), 7))
    before = golden_json(data, "relabel__report")
    assert_golden(rows[:, :V1_INPUT_SIZE], data["relabel__rows"])
    assert_golden(labels, data["relabel__labels"])
    assert report["parents_sha256"] == before["parents_sha256"] and report["kept"] == before["kept"]
    assert {name: report["kinds_applied"][name] for name in before["kinds_applied"]} == before["kinds_applied"]
    assert report["schema"] == relabel.RELABEL_SCHEMA != before["schema"]


def _guided_rows(count, seed=5):
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    inputs, actions = viewpoint_states(mission, policy, count, seed=seed)
    encoder = FeatureEncoder(mission)
    return mission, policy, encoder, encoder.pack(inputs), actions


def test_guided_rows_turn_the_target_attitude_and_regional_cruise_rows_the_goal_arc():
    mission, policy, encoder, packed, _ = _guided_rows(800)
    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    rows, labels, _, report = relabel.relabel_perturbed_rows(
        encoder, asdict(policy), packed, phases, generator=torch.Generator().manual_seed(4))
    parents = torch.cdist(rows[:, relabel.POSITION], packed[:, relabel.POSITION]).argmin(dim=1)
    source = packed[parents]
    # Guided rows: the pointing stays (the teacher follows the target attitude), the target attitude may turn.
    assert torch.equal(rows[:, IN_POINTING], source[:, IN_POINTING])
    turned = (rows[:, IN_TARGET_ATTITUDE] != source[:, IN_TARGET_ATTITUDE]).any(dim=1)
    arc_moved = (rows[:, IN_NAVIGATION_GOAL] != source[:, IN_NAVIGATION_GOAL]).any(dim=1)
    assert turned.any() and arc_moved.any() and report["guided_rows"] == report["kept"] > 0
    applied = report["kinds_applied"]
    assert applied["pointing"] == 0 and applied["target_attitude"] == int(turned.sum())
    assert applied["goal_arc"] == int(arc_moved.sum())
    assert (rows[:, IN_TARGET_ATTITUDE][:, 3] >= 0).all()
    # The goal moves along its great circle: it stays in the radial plane and keeps its length.
    radial = source[:, relabel.POSITION] / source[:, relabel.POSITION].norm(dim=1, keepdim=True)
    normal = torch.linalg.cross(radial, source[:, IN_NAVIGATION_GOAL], dim=1)
    torch.testing.assert_close((rows[:, IN_NAVIGATION_GOAL] * normal).sum(dim=1), torch.zeros(len(rows)),
                               atol=1e-6, rtol=0)
    torch.testing.assert_close(rows[:, IN_NAVIGATION_GOAL].norm(dim=1), source[:, IN_NAVIGATION_GOAL].norm(dim=1))
    # Labels are the memoryless guided teacher's (arc braking, target attitude), not plain Scripted's.
    teacher = GuidedScriptedFlightController(mission, ScriptedControllerConfig(**asdict(policy)))
    teacher.reset()
    assert torch.equal(labels, teacher.act(**encoder.unpack(rows)))
    scripted = ScriptedFlightController(mission, teacher.policy_cfg)
    scripted.reset()
    assert not torch.allclose(labels, scripted.act(**without_guidance(encoder.unpack(rows))), atol=1e-3)


def test_pole_cap_rows_are_never_turned_in_attitude_and_goal_arcs_only_steer_cruise():
    mission, policy, encoder, packed, _ = _guided_rows(800, seed=6)
    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    polar = torch.zeros(len(packed), dtype=torch.bool)
    polar[::2] = True
    rows, _, _, report = relabel.relabel_perturbed_rows(
        encoder, asdict(policy), packed, phases, generator=torch.Generator().manual_seed(4), polar_cap=polar)
    parents = torch.cdist(rows[:, relabel.POSITION], packed[:, relabel.POSITION]).argmin(dim=1)
    capped, source = polar[parents], packed[parents]
    assert capped.any() and (~capped).any() and report["polar_rows_skipped"] > 0
    for columns in (relabel.QUATERNION, IN_TARGET_ATTITUDE):
        assert torch.equal(rows[capped][:, columns], source[capped][:, columns])
    assert (rows[~capped][:, IN_TARGET_ATTITUDE] != source[~capped][:, IN_TARGET_ATTITUDE]).any()
    assert (rows[~capped][:, relabel.QUATERNION] != source[~capped][:, relabel.QUATERNION]).any()
    # An abort request ends the regional cruise law, so its goal arc is never moved.
    aborting = packed.clone()
    aborting[:, relabel.ABORT] = 1.0
    rows, _, _, report = relabel.relabel_perturbed_rows(
        encoder, asdict(policy), aborting, phases, generator=torch.Generator().manual_seed(4))
    parents = torch.cdist(rows[:, relabel.POSITION], aborting[:, relabel.POSITION]).argmin(dim=1)
    assert report["kinds_applied"]["goal_arc"] == 0
    assert torch.equal(rows[:, IN_NAVIGATION_GOAL], aborting[parents][:, IN_NAVIGATION_GOAL])
    with pytest.raises(ValueError, match="one flag per recorded row"):
        relabel.relabel_perturbed_rows(encoder, asdict(policy), packed, phases,
                                       generator=torch.Generator().manual_seed(4), polar_cap=polar[:3])


def test_goal_arc_and_target_attitude_primitives():
    mission, _, encoder, packed, _ = _guided_rows(64, seed=7)
    radial = packed[:, relabel.POSITION] / packed[:, relabel.POSITION].norm(dim=1, keepdim=True)
    arc = angle_deg(radial, packed[:, IN_NAVIGATION_GOAL])
    torch.testing.assert_close(angle_deg(radial, relabel.rotate_goal_arc(packed, 3.0)[:, IN_NAVIGATION_GOAL]),
                               arc + 3.0, atol=1e-3, rtol=0)
    torch.testing.assert_close(relabel.rotate_goal_arc(packed, torch.full((64,), -1.0)),
                               relabel.rotate_goal_arc(packed, -1.0))
    parallel = packed.clone()
    parallel[:, IN_NAVIGATION_GOAL] = radial
    torch.testing.assert_close(angle_deg(radial, relabel.rotate_goal_arc(parallel, 2.0)[:, IN_NAVIGATION_GOAL]),
                               torch.full((64,), 2.0), atol=1e-3, rtol=0)
    axis = relabel.perpendicular_axis(relabel.target_boresight(packed), 0.3)
    turned = relabel.rotate_target_attitude(packed, axis, 2.0)
    torch.testing.assert_close(angle_deg(relabel.target_boresight(turned), relabel.target_boresight(packed)),
                               torch.full((64,), 2.0), atol=2e-3, rtol=0)
    changed = set(((turned - packed) != 0).any(dim=0).nonzero().flatten().tolist())
    assert changed <= set(range(IN_TARGET_ATTITUDE.start, IN_TARGET_ATTITUDE.stop))
    total = FeatureEncoder(mission).pack(cruise_states(mission, cruise_teacher_config(), 8, seed=1)[0])
    assert torch.equal(relabel.rotate_target_attitude(total, axis[:8], 2.0), total)   # no valid target: unchanged


def test_hover_rows_add_range_copies_whose_teacher_force_does_not_move():
    """Hover holds a point stored relative to the vehicle: a radial move leaves the teacher's force where it was,
    and every Hover parent adds HOVER_RANGE_COPIES such copies after the other kinds."""
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    inputs, _ = cruise_states(mission, policy, 60, seed=5)
    position = inputs["observation"][:, 0:3] * mission.max_range_m
    offset = 0.05 * torch.randn((60, 3), generator=torch.Generator().manual_seed(2))
    inputs["observation"][:, 7:10] = 0.0    # a held Hover: at rest near its point, so no command saturates
    inputs = {**inputs, "flight_phase": torch.full((60,), int(MissionPhase.HOVER)),
              "hover_position_m": position + offset}
    encoder = FeatureEncoder(mission)
    packed, phases = encoder.pack(inputs), torch.full((60,), int(MissionPhase.HOVER))
    teacher = relabel.MemorylessTeacher(encoder, asdict(policy))
    moved = relabel.shift_range(packed, mission, 0.1)
    torch.testing.assert_close(teacher.act(moved)[:, :3], teacher.act(packed)[:, :3], atol=1e-4, rtol=1e-4)
    rows, labels, copy_phases, report = relabel.relabel_perturbed_rows(
        encoder, asdict(policy), packed, phases, generator=torch.Generator().manual_seed(9))
    assert report["hover_range_requested"] == relabel.HOVER_RANGE_COPIES * len(packed)
    assert 0 < report["kinds_applied"]["hover_range"] <= report["kept"] == len(rows)
    assert report["requested"] + report["hover_range_requested"] == (report["kept"] + report["unchanged"]
                                                                     + report["saturated"])
    assert (copy_phases == int(MissionPhase.HOVER)).all()
    torch.testing.assert_close(labels, teacher.act(rows))
    # No Hover row in a split: no range copy, and the other copies are the ones drawn before range copies existed.
    inspect = torch.full((60,), int(MissionPhase.INSPECT))
    total = relabel.relabel_perturbed_rows(encoder, asdict(policy), packed, inspect,
                                           generator=torch.Generator().manual_seed(9))[3]
    assert total["hover_range_requested"] == total["kinds_applied"]["hover_range"] == 0
