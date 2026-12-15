"""Dice and HD95 per region, under two rules for empty regions."""

import math
import warnings

import torch
from monai.metrics import compute_hausdorff_distance

MISSING_HD95 = math.hypot(240, 240, 155)  # 373.13 mm, the diagonal of a BraTS volume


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


def strict_hd95(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """(region, x, y, z) masks at 1 mm to HD95 per region in mm: 0 if both are empty and
    `MISSING_HD95` if only one is.

    A surface voxel is a mask voxel with at least one of its six face neighbours outside the mask.
    Distances run between voxel centres. HD95 is the larger of the two directed 95th percentiles,
    interpolated linearly, as in MONAI.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "the (ground truth|prediction) of class")
        distance = compute_hausdorff_distance(
            prediction[None].cpu(), target[None].cpu(), include_background=True, percentile=95
        )[0]
    return distance.nan_to_num(nan=0.0, posinf=MISSING_HD95)  # MONAI: nan both empty, inf one


def average_dice(scores: torch.Tensor) -> list[float]:
    """(case, region) Dice to each region's mean, skipping NaN, followed by the mean of those."""
    regions = scores.nanmean(0)
    return [*regions.tolist(), regions.mean().item()]
