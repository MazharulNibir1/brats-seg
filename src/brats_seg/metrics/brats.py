"""Dice per region, with MONAI's rule for empty regions."""

import torch


def region_dice(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """(region, x, y, z) masks or probabilities to one Dice per region, NaN if it has no target."""
    prediction, target = prediction.flatten(1).float(), target.flatten(1).float()
    size = target.sum(1)
    dice = 2 * (prediction * target).sum(1) / (prediction.sum(1) + size)
    return dice.where(size > 0, torch.nan)


def average_dice(scores: torch.Tensor) -> list[float]:
    """(case, region) Dice to each region's mean, skipping NaN, followed by the mean of those."""
    regions = scores.nanmean(0)
    return [*regions.tolist(), regions.mean().item()]
