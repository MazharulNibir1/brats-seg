import pytest
import torch

from brats_seg.models.student import build_student
from brats_seg.models.teacher import OriginalPatchMerging


@pytest.mark.parametrize(("width", "millions"), [(8, 1.18), (12, 2.65), (16, 4.70)])
def test_student_size_and_shape(width: int, millions: float) -> None:
    model = build_student(width).eval()
    assert sum(p.numel() for p in model.parameters()) / 1e6 == pytest.approx(millions, abs=0.005)
    with torch.inference_mode():
        assert model(torch.zeros(1, 4, 32, 32, 32)).shape == (1, 3, 32, 32, 32)


def test_teacher_merging_repeats_the_sub_grids_it_was_trained_with() -> None:
    merging = OriginalPatchMerging(1)
    merging.norm = merging.reduction = torch.nn.Identity()
    x, y, z = torch.meshgrid(*[torch.arange(2.0)] * 3, indexing="ij")
    merged = merging((100 * x + 10 * y + z)[None, ..., None])
    assert merged.flatten().tolist() == [0, 100, 10, 1, 101, 10, 1, 111]
