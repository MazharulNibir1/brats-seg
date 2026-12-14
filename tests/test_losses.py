import math

import pytest
import torch

from brats_seg.losses.distillation import bernoulli_kl
from brats_seg.losses.segmentation import segmentation_loss

SHAPE = (2, 3, 4, 4, 4)
BRAIN = torch.ones(2, 1, 4, 4, 4, dtype=torch.bool)


def test_segmentation_loss_by_hand() -> None:
    target = torch.zeros(1, 1, 2, 2, 2)
    target[0, 0, 0] = 1
    # Every probability is 0.5: Dice = 2 * 2 / (4 + 4), BCE = ln 2.
    loss = segmentation_loss(torch.zeros_like(target), target)
    assert loss.item() == pytest.approx(0.5 + math.log(2), abs=1e-5)
    assert segmentation_loss(target * 100 - 50, target).item() == pytest.approx(0, abs=1e-5)


def test_regions_are_independent_not_softmax() -> None:
    everywhere = torch.ones(SHAPE)  # all three regions at once, which softmax cannot express
    assert segmentation_loss(everywhere * 50, everywhere).item() == pytest.approx(0, abs=1e-5)


def test_kl_is_zero_only_for_equal_logits() -> None:
    logits = torch.randn(SHAPE, generator=torch.Generator().manual_seed(0)) * 5
    assert bernoulli_kl(logits, logits, BRAIN, 2.0).item() == 0
    assert bernoulli_kl(logits, logits + 0.5, BRAIN, 2.0).item() > 0


@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_kl_by_hand(temperature: float) -> None:
    # Teacher probability 0.75 and student 0.5 at either temperature.
    teacher = torch.full(SHAPE, temperature * math.log(3))
    expected = 0.75 * math.log(0.75 / 0.5) + 0.25 * math.log(0.25 / 0.5)
    kl = bernoulli_kl(torch.zeros(SHAPE), teacher, BRAIN, temperature)
    assert kl.item() == pytest.approx(expected, abs=1e-6)


def test_kl_counts_brain_voxels_only() -> None:
    teacher, student = torch.full(SHAPE, math.log(3)), torch.zeros(SHAPE)
    brain = BRAIN.clone()
    brain[:, :, 2:] = False
    student[:, :, 2:] = 1000
    whole = bernoulli_kl(torch.zeros(SHAPE), teacher, BRAIN, 1.0)
    torch.testing.assert_close(bernoulli_kl(student, teacher, brain, 1.0), whole)
    assert bernoulli_kl(student, teacher, torch.zeros_like(BRAIN), 1.0).item() == 0


def test_kl_stays_finite_for_confident_logits() -> None:
    student = torch.full(SHAPE, -200.0, requires_grad=True)
    kl = bernoulli_kl(student, torch.full(SHAPE, 200.0), BRAIN, 2.0)
    kl.backward()
    assert kl.item() == pytest.approx(100)
    assert student.grad is not None and student.grad.isfinite().all()
