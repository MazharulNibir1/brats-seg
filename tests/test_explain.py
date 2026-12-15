"""Integrated gradients, the tumour window and the explain command on a tiny synthetic case."""

import json
from pathlib import Path

import nibabel as nib
import pytest
import torch

from brats_seg import cli
from brats_seg.data import synthetic
from brats_seg.models.student import build_student
from brats_seg.xai.explain import _spearman, tumour_window
from brats_seg.xai.saliency import integrated_gradients

PROTOCOL = {"roi": 16, "overlap": 0.5, "blending": "constant", "threshold": 0.5, "window_batch": 2}
CASE = "BraTS-GLI-00001-000"


def test_integrated_gradients_are_complete_for_a_quadratic() -> None:
    window = torch.randn(1, 4, 3, 3, 3)
    attribution, gap = integrated_gradients(lambda x: (x**2).sum(), window, steps=4)
    assert torch.allclose(attribution, window[0] ** 2, atol=1e-5)  # midpoint rule is exact here
    assert gap < 1e-5


def test_tumour_window_is_centred_and_kept_inside() -> None:
    mask = torch.zeros(40, 30, 20, dtype=torch.bool)
    mask[10:15, 2:4, 18] = True
    assert tumour_window(mask, 8) == (8, 0, 12)
    with pytest.raises(ValueError, match="no tumour"):
        tumour_window(torch.zeros_like(mask), 8)


def _write_inputs(tmp_path: Path, random_seed: int) -> list[str]:
    """A width-8 student that predicts every region everywhere, a case and an explain config."""
    torch.manual_seed(0)
    model = build_student(8)
    torch.nn.init.constant_(model.conv_final[2].conv.bias, 5.0)
    state = {f"student.{name}": value for name, value in model.state_dict().items()}
    checkpoint = tmp_path / "best.ckpt"
    settings = {"student": {"width": 8}, "protocol": PROTOCOL}
    torch.save({"state_dict": state, "settings": settings}, checkpoint)
    synthetic.write_case(tmp_path / CASE)
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "explain.yaml").write_text(
        f"explain: {{steps: 4, max_rank_correlation: 0.5, random_seed: {random_seed}}}\n"
    )
    return [
        "explain",
        *("--checkpoint", str(checkpoint), "--case", str(tmp_path / CASE)),
        *("--out", str(tmp_path / "out"), "--config-dir", str(configs)),
    ]


def test_explain_writes_maps_on_the_case_grid(tmp_path: Path) -> None:
    # Integrated gradients on this tiny case keep the input's pattern under random weights, so
    # the command may report a failed check (exit 1); Grad-CAM must change.
    assert cli.main(_write_inputs(tmp_path, random_seed=1)) in (0, 1)
    summary = json.loads((tmp_path / "out" / "explain.json").read_text())
    assert set(summary["regions"]) == {"TC", "WT", "ET"}
    for region in summary["regions"].values():
        assert region["rank_correlation_randomised"]["grad_cam"] < 0.5
    assert not list((tmp_path / "out").glob("ig-*"))
    for name in ("gradcam-TC",):
        volume = nib.load(tmp_path / "out" / f"{name}.nii.gz")
        assert volume.shape == synthetic.SHAPE and volume.get_data_dtype() == "uint8"
        assert 0 < volume.get_fdata().max() <= 255


def test_explain_fails_when_randomising_leaves_the_weights_unchanged(tmp_path: Path) -> None:
    # Seed 0 rebuilds the very weights that were saved: the maps cannot change.
    assert cli.main(_write_inputs(tmp_path, random_seed=0)) == 1
    summary = json.loads((tmp_path / "out" / "explain.json").read_text())
    assert not summary["sanity_passed"]
    for region in summary["regions"].values():
        assert (
            min(region["rank_correlation_randomised"].values()) > 0.9
        )  # GPU noise reorders near-ties


def test_a_constant_map_has_no_correlation_rather_than_nan() -> None:
    # Grad-CAM can be zero everywhere; the browser cannot parse NaN in explain.json.
    assert _spearman(torch.zeros(2, 3), torch.rand(2, 3)) is None
    assert _spearman(torch.arange(6.0), torch.arange(6.0)) == pytest.approx(1.0)
