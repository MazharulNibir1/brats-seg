import pytest
import torch

from brats_seg.metrics.brats import average_dice, region_dice, strict_dice


def test_region_dice_by_hand() -> None:
    target = torch.zeros(4, 2, 2, 2)
    target[0, 0] = 1  # 4 voxels
    target[2, 0, 0, 0] = 1
    prediction = torch.zeros_like(target)
    prediction[0, 0, 0] = 1  # 2 voxels, both correct: 2*2 / (2+4)
    prediction[1, 0, 0] = 1  # false alarm in an empty region: skipped
    # region 2 is missed entirely; region 3 is empty in both: skipped
    expected = torch.tensor([2 / 3, torch.nan, 0, torch.nan])
    torch.testing.assert_close(region_dice(prediction, target), expected, equal_nan=True)


def test_strict_dice_scores_empty_regions() -> None:
    target = torch.zeros(4, 2, 2, 2)
    target[0, 0] = target[2, 0, 0, 0] = 1
    prediction = torch.zeros_like(target, dtype=torch.bool)
    prediction[0, 0, 0] = prediction[1, 0, 0] = True
    # Partly right; false alarm in an empty region; missed; empty in both.
    expected = torch.tensor([2 / 3, 0, 0, 1])
    torch.testing.assert_close(strict_dice(prediction, target), expected)


def test_region_dice_on_probabilities() -> None:
    target = torch.tensor([1.0, 1.0, 0.0, 0.0]).reshape(1, 4, 1, 1)
    probability = torch.tensor([0.9, 0.6, 0.5, 0.0]).reshape(1, 4, 1, 1)
    assert region_dice(probability, target).item() == pytest.approx(2 * 1.5 / (2.0 + 2))


def test_average_is_per_region_first() -> None:
    nan = torch.nan
    scores = torch.tensor([[0.8, 0.9, nan], [0.6, 0.7, 0.2], [nan, 0.8, 0.4]])
    # TC 0.7, WT 0.8, ET 0.3. Averaging each case first would give 0.65, not 0.6.
    assert average_dice(scores) == pytest.approx([0.7, 0.8, 0.3, 0.6])
