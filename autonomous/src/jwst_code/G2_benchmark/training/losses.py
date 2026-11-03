"""Training losses, all at fp32: cross-entropy plus soft Dice on the scored classes, renderer consistency, and
distillation toward teachers.

Targets carry 255 for ignore (and for the Inspector, whose GT never becomes a positive; see models.taxonomy), so both
terms skip those pixels. The softmax runs over all 10 channels, so channel 9 is only ever pushed down, as in the
originals. The consistency term is the Jensen-Shannon divergence between the renderers of one view, mean_r KL(p_r ||
p_mean), on pixels whose Raster and RT labels agree (every pixel for an RT/PT-only view). The distillation term is
T^2 x KL(p_teachers || p_student) at temperature T, p_teachers being the teachers' mean softmax at T, on the pixels
the cross-entropy sees.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


IGNORE_ID = 255
DICE_EPS = 1.0


def ce_dice(logits: torch.Tensor, target: torch.Tensor, dice_ids, dice_weight: float = 1.0
            ) -> tuple[torch.Tensor, dict]:
    """CE (ignore 255) + dice_weight x soft Dice over the dice_ids present in the micro-batch target.

    logits [R, C, h, w], target [R, h, w] (long or uint8). Returns (loss, {"ce": tensor, "dice": tensor}) with the
    parts detached; a micro-batch without valid pixels gives a zero loss that still back-propagates.
    """
    logits, target = logits.float(), target.long()
    valid = target != IGNORE_ID
    if not bool(valid.any()):
        zero = logits.sum() * 0.0
        return zero, {"ce": zero.detach(), "dice": zero.detach()}
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE_ID)
    probs = torch.softmax(logits, 1).permute(0, 2, 3, 1)[valid]          # [N, C] over valid pixels
    labels = target[valid]
    classes = logits.shape[1]
    counts = torch.bincount(labels, minlength=classes).to(probs.dtype)
    overlap = torch.zeros(classes, dtype=probs.dtype, device=probs.device).index_add_(
        0, labels, probs.gather(1, labels[:, None]).squeeze(1))
    per_class = 1.0 - (2.0 * overlap + DICE_EPS) / (probs.sum(0) + counts + DICE_EPS)
    ids = torch.as_tensor(list(dice_ids), dtype=torch.long, device=probs.device)
    present = counts[ids] > 0
    dice = per_class[ids][present].mean() if bool(present.any()) else ce * 0.0
    return ce + dice_weight * dice, {"ce": ce.detach(), "dice": dice.detach()}


def renderer_consistency(logits: torch.Tensor, same_label: torch.Tensor) -> torch.Tensor:
    """mean_r KL(p_r || p_mean) per pixel, averaged over same_label pixels; 0 for a single renderer or no pixels.

    logits [R, C, h, w]; same_label [h, w] (bool or uint8).
    """
    logits = logits.float()
    renderers = logits.shape[0]
    mask = same_label.to(device=logits.device, dtype=torch.bool)
    if renderers < 2 or not bool(mask.any()):
        return logits.sum() * 0.0
    log_p = torch.log_softmax(logits, 1)
    log_mean = torch.logsumexp(log_p, 0, keepdim=True) - math.log(renderers)
    divergence = (log_p.exp() * (log_p - log_mean)).sum(1).mean(0)           # [h, w]
    return divergence[mask].mean()


def teacher_probabilities(teacher_logits, temperature: float = 1.0) -> torch.Tensor:
    """The teachers' mean softmax at temperature T: mean_k softmax(z_k / T). teacher_logits: tensors [R, C, h, w]."""
    total = None
    for logits in teacher_logits:
        probs = torch.softmax(logits.float() / temperature, 1)
        total = probs if total is None else total + probs
    return total / len(teacher_logits)


def distillation(logits: torch.Tensor, teacher_probs: torch.Tensor, target: torch.Tensor,
                 temperature: float = 1.0) -> torch.Tensor:
    """T^2 x KL(teacher_probs || softmax(logits / T)) per pixel, averaged over the target's valid pixels (not 255).

    logits [R, C, h, w] (the student's); teacher_probs [R, C, h, w] from teacher_probabilities at the same T, without
    gradient; target [R, h, w]. T^2 keeps the gradient's size comparable across temperatures. A micro-batch without
    valid pixels gives a zero loss that still back-propagates.
    """
    logits, target = logits.float(), target.long()
    valid = target != IGNORE_ID
    if not bool(valid.any()):
        return logits.sum() * 0.0
    teacher = teacher_probs.float()
    log_student = torch.log_softmax(logits / temperature, 1)
    per_pixel = (torch.xlogy(teacher, teacher) - teacher * log_student).sum(1)        # [R, h, w]; 0 log 0 = 0
    return temperature ** 2 * per_pixel[valid].mean()
