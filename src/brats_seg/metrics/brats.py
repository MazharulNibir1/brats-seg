"""Dice per region, under two rules for empty regions."""

import torch


def region_dice(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """(region, x, y, z) masks or probabilities to one Dice per region, NaN if it has no target."""
    prediction, target = prediction.flatten(1).float(), target.flatten(1).float()
    size = target.sum(1)
    dice = 2 * (prediction * target).sum(1) / (prediction.sum(1) + size)
    return dice.where(size > 0, torch.nan)


def strict_dice(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """As `region_dice`, but a region with no target scores 1 if predicted empty and 0 if not."""
    empty = ~prediction.flatten(1).any(1)
    dice = region_dice(prediction, target)
    return dice.where(target.flatten(1).any(1), empty.to(dice.dtype))


def average_dice(scores: torch.Tensor) -> list[float]:
    """(case, region) Dice to each region's mean, skipping NaN, followed by the mean of those."""
    regions = scores.nanmean(0)
    return [*regions.tolist(), regions.mean().item()]
