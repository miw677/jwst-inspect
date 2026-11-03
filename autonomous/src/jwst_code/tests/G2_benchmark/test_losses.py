"""Losses: ignore pixels add nothing, the Inspector is never a positive, consistency vanishes when renderers agree,
and distillation vanishes when the student matches its teachers."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from G2_benchmark.models.taxonomy import loss_target
from G2_benchmark.training.losses import ce_dice, distillation, renderer_consistency, teacher_probabilities


DICE_IDS = list(range(1, 9))


def test_ignore_pixels_contribute_nothing():
    torch.manual_seed(0)
    logits = torch.randn(2, 10, 6, 7, requires_grad=True)
    target = torch.randint(0, 9, (2, 6, 7))
    target[:, :2] = 255
    loss, parts = ce_dice(logits, target, DICE_IDS)
    loss.backward()
    assert torch.count_nonzero(logits.grad[:, :, :2]) == 0
    changed = logits.detach().clone()
    changed[:, :, :2] = 100.0 * torch.randn_like(changed[:, :, :2])
    again, _ = ce_dice(changed, target, DICE_IDS)
    assert torch.allclose(loss.detach(), again)
    valid = target != 255
    ce = F.cross_entropy(logits.detach().permute(0, 2, 3, 1)[valid], target[valid])
    assert torch.allclose(parts["ce"], ce)


def test_all_ignored_micro_batch_is_a_zero_loss():
    logits = torch.randn(1, 10, 4, 4, requires_grad=True)
    loss, parts = ce_dice(logits, torch.full((1, 4, 4), 255), DICE_IDS)
    loss.backward()
    assert float(loss) == 0.0 and float(parts["dice"]) == 0.0 and torch.count_nonzero(logits.grad) == 0


def test_inspector_is_never_a_positive():
    gt = np.array([[9, 9, 1, 0]], dtype=np.uint8)[None]
    target = torch.from_numpy(loss_target(gt[0])[None].astype(np.int64))
    assert target.tolist() == [[[255, 255, 1, 0]]]
    logits = torch.zeros(1, 10, 1, 4)
    logits[0, 9] = 5.0                                             # predicting the Inspector everywhere
    loss_nine, _ = ce_dice(logits, target, DICE_IDS)
    logits_other = logits.clone()
    logits_other[0, 9, 0, :2] = -5.0                               # changes only where the GT was 9
    loss_other, _ = ce_dice(logits_other, target, DICE_IDS)
    assert torch.allclose(loss_nine, loss_other)
    assert 9 not in DICE_IDS


def test_dice_counts_only_present_scored_classes():
    target = torch.tensor([[[1, 1, 0, 0]]])
    perfect = torch.full((1, 10, 1, 4), -20.0)
    perfect[0, 1, 0, :2] = 20.0
    perfect[0, 0, 0, 2:] = 20.0
    _, parts = ce_dice(perfect, target, DICE_IDS)
    assert float(parts["dice"]) < 1e-6 and float(parts["ce"]) < 1e-6


def test_consistency_is_zero_for_identical_logits_and_positive_otherwise():
    torch.manual_seed(1)
    one = torch.randn(1, 10, 5, 5)
    same = torch.ones(5, 5, dtype=torch.uint8)
    assert float(renderer_consistency(one.repeat(3, 1, 1, 1), same)) < 1e-7
    different = torch.cat([one, torch.randn(2, 10, 5, 5)])
    value = renderer_consistency(different, same)
    assert float(value) > 0
    mask = torch.zeros(5, 5, dtype=torch.uint8)
    assert float(renderer_consistency(different, mask)) == 0.0
    assert float(renderer_consistency(one, same)) == 0.0


def test_teacher_probabilities_are_the_mean_softmax_at_the_temperature():
    torch.manual_seed(2)
    a, b = torch.randn(1, 10, 3, 4), torch.randn(1, 10, 3, 4)
    assert torch.allclose(teacher_probabilities([a]), torch.softmax(a, 1))
    expected = (torch.softmax(a / 2.0, 1) + torch.softmax(b / 2.0, 1)) / 2
    assert torch.allclose(teacher_probabilities([a, b], 2.0), expected)


def test_distillation_vanishes_for_a_student_that_matches_its_teachers_and_skips_ignore_pixels():
    torch.manual_seed(3)
    logits = torch.randn(2, 10, 5, 6, requires_grad=True)
    target = torch.randint(0, 9, (2, 5, 6))
    for temperature in (1.0, 2.0):
        same = teacher_probabilities([logits.detach()], temperature)
        assert float(distillation(logits, same, target, temperature)) < 1e-6
    teacher = teacher_probabilities([torch.randn(2, 10, 5, 6)])
    target[:, :2] = 255
    value = distillation(logits, teacher, target)
    value.backward()
    assert float(value) > 0 and torch.count_nonzero(logits.grad[:, :, :2]) == 0
    changed = logits.detach().clone()
    changed[:, :, :2] = 50.0 * torch.randn_like(changed[:, :, :2])
    assert torch.allclose(value.detach(), distillation(changed, teacher, target))


def test_distillation_is_the_temperature_squared_times_the_mean_kl():
    logits = torch.tensor([[[[2.0]], [[0.0]], [[-1.0]]]])                       # one pixel, three classes
    teacher = torch.tensor([[[[0.5]], [[0.3]], [[0.2]]]])
    target = torch.zeros(1, 1, 1, dtype=torch.long)
    student = torch.softmax(logits / 2.0, 1)
    kl = float((teacher * (teacher.log() - student.log())).sum())
    assert float(distillation(logits, teacher, target, 2.0)) == pytest.approx(4.0 * kl, rel=1e-6)
    ruled_out = torch.tensor([[[[0.7]], [[0.3]], [[0.0]]]])                    # a class the teachers rule out adds 0
    kept = ruled_out[:, :2]
    expected = float((kept * (kept.log() - torch.log_softmax(logits, 1)[:, :2])).sum())
    assert float(distillation(logits, ruled_out, target)) == pytest.approx(expected, rel=1e-6)


def test_all_ignored_micro_batch_is_a_zero_distillation_loss():
    logits = torch.randn(1, 10, 4, 4, requires_grad=True)
    value = distillation(logits, teacher_probabilities([torch.randn(1, 10, 4, 4)]), torch.full((1, 4, 4), 255))
    value.backward()
    assert float(value) == 0.0 and torch.count_nonzero(logits.grad) == 0
