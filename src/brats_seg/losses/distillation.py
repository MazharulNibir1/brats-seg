"""The one term that the distillation arm adds."""

import torch
from torch.nn.functional import logsigmoid


def bernoulli_kl(
    student: torch.Tensor, teacher: torch.Tensor, brain: torch.Tensor, temperature: float
) -> torch.Tensor:
    """KL(sigmoid(teacher / T) || sigmoid(student / T)), averaged over brain voxels and regions.

    Logits are (batch, region, x, y, z) and `brain` is a (batch, 1, x, y, z) mask. The caller
    applies the usual T^2, which keeps gradients the same size at any temperature.
    """
    student, teacher = student / temperature, teacher / temperature
    inside = teacher.sigmoid() * (logsigmoid(teacher) - logsigmoid(student))
    outside = (-teacher).sigmoid() * (logsigmoid(-teacher) - logsigmoid(-student))
    divergence = (inside + outside) * brain
    return divergence.sum() / (brain.sum() * student.shape[1]).clamp(min=1)
