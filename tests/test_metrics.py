import pytest
import torch

from brats_seg.metrics.brats import (
    MISSING_HD95,
    average_dice,
    region_dice,
    strict_dice,
    strict_hd95,
)


def masks(*regions: list[tuple[int, int, int]]) -> torch.Tensor:
    """One (12, 12, 12) mask per region, true at the listed voxels."""
    result = torch.zeros(len(regions), 12, 12, 12, dtype=torch.bool)
    for index, voxels in enumerate(regions):
        for voxel in voxels:
            result[index, *voxel] = True
    return result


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


def test_empty_region_table_for_both_metrics() -> None:
    one = [(3, 3, 3)]
    # Both present; both empty; false alarm; miss.
    prediction, target = masks(one, [], one, []), masks(one, [], [], one)
    torch.testing.assert_close(strict_dice(prediction, target), torch.tensor([1.0, 1, 0, 0]))
    expected = torch.tensor([0, 0, MISSING_HD95, MISSING_HD95])
    torch.testing.assert_close(strict_hd95(prediction, target), expected)
    assert pytest.approx(373.13, abs=0.005) == MISSING_HD95  # the design's diagonal
    # MONAI's rule skips both regions without a target.
    expected_skip = torch.tensor([1.0, torch.nan, torch.nan, 0])
    torch.testing.assert_close(region_dice(prediction, target), expected_skip, equal_nan=True)


@pytest.mark.parametrize(
    ("prediction", "target", "hd95"),
    [
        ([(2, 2, 2)], [(2, 2, 7)], 5.0),  # single voxels, offset along one axis
        ([(2, 2, 2)], [(5, 6, 2)], 5.0),  # offset (3, 4, 0)
        ([(2, 2, 2)], [(3, 4, 4)], 3.0),  # offset (1, 2, 2)
        # Every voxel is on the surface. Distances 0 one way; 0 and 1 the other, whose 95th
        # percentile interpolates to 0.95.
        ([(2, 2, 2)], [(2, 2, 2), (2, 2, 3)], 0.95),
    ],
)
def test_hd95_by_hand(
    prediction: list[tuple[int, int, int]], target: list[tuple[int, int, int]], hd95: float
) -> None:
    result = strict_hd95(masks(prediction), masks(target))
    assert result.tolist() == pytest.approx([hd95])
    assert strict_hd95(masks(target), masks(prediction)).tolist() == pytest.approx([hd95])


def test_hd95_uses_the_surface_not_the_inside() -> None:
    cube = torch.zeros(1, 12, 12, 12, dtype=torch.bool)
    cube[0, 2:5, 2:5, 2:5] = True
    # The cube's surface is its 26 outer voxels: 6 at 1 mm from the centre, 12 at sqrt(2) and 8
    # at sqrt(3). The 95th percentile of those 26 lies among the corners: sqrt(3). The centre
    # voxel is 1 mm from the nearest surface voxel. The hidden centre itself is not a surface.
    assert strict_hd95(cube, masks([(3, 3, 3)])).item() == pytest.approx(3**0.5)
