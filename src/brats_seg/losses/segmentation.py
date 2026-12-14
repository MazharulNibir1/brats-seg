"""The label loss, identical in both arms."""

import torch
from monai.losses import DiceLoss
from torch.nn.functional import binary_cross_entropy_with_logits


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Soft Dice + BCE. MONAI's DiceCELoss is avoided: it uses softmax, but the regions overlap."""
    return DiceLoss(sigmoid=True)(logits, target) + binary_cross_entropy_with_logits(logits, target)
