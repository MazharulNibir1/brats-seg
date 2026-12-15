"""The export command, the val precision comparison and the browser parity comparison."""

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from brats_seg import cli
from brats_seg.data import synthetic
from brats_seg.data.dataset import Case
from brats_seg.export import parity
from brats_seg.models.student import build_student

PROTOCOL = {"roi": 16, "overlap": 0.5, "blending": "constant", "threshold": 0.5, "window_batch": 2}


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    """An untrained width-8 student saved as training saves it."""
    torch.manual_seed(0)
    state = {f"student.{name}": value for name, value in build_student(8).state_dict().items()}
    path = tmp_path / "best.ckpt"
    torch.save(
        {"state_dict": state, "settings": {"student": {"width": 8}, "protocol": PROTOCOL}}, path
    )
    return path


@pytest.fixture
def cases(tmp_path: Path) -> list[Case]:
    names = ["BraTS-GLI-00001-000", "BraTS-GLI-00002-000"]
    for name in names:
        synthetic.write_case(tmp_path / "cases" / name)
    return [Case(tmp_path / "cases" / name, fold=0) for name in names]


def test_export_writes_both_files_and_their_description(checkpoint: Path, tmp_path: Path) -> None:
    out = tmp_path / "models"
    assert cli.main(["export", "--checkpoint", str(checkpoint), "--out", str(out)]) == 0
    description = json.loads((out / "student.json").read_text())
    assert description["channels"] == ["t2f", "t1c", "t1n", "t2w"]
    assert description["regions"] == ["TC", "WT", "ET"]
    assert description["input_shape"] == [1, 4, 128, 128, 128]
    assert description["roi"] == 16 and description["threshold"] == 0.5
    assert len(description["checkpoint_sha256"]) == 64
    for precision in ("fp16", "fp32"):
        assert (out / description["models"][precision]["file"]).exists()


def test_mask_file_keeps_nifti_axis_order(tmp_path: Path) -> None:
    masks = torch.rand(3, 4, 5, 6) > 0.5
    parity.write_mask(tmp_path / "mask.bin", masks)
    flat = np.fromfile(tmp_path / "mask.bin", np.uint8)
    assert flat[1] == sum(int(masks[r, 1, 0, 0]) << r for r in range(3))  # first axis fastest
    assert torch.equal(parity.read_mask(tmp_path / "mask.bin", (4, 5, 6)), masks)
    with pytest.raises(ValueError, match="voxels"):
        parity.read_mask(tmp_path / "mask.bin", (4, 5, 7))


def test_fp16_and_fp32_agree_on_val(checkpoint: Path, cases: list[Case]) -> None:
    text = parity.compare_precision(checkpoint, cases, torch.device("cpu"), max_loss=0.002)
    assert "| TC |" in text and "2 cases" in text
    assert text.rstrip().endswith("per region.")


def test_browser_comparison(checkpoint: Path, cases: list[Case], tmp_path: Path) -> None:
    browser = tmp_path / "browser"
    browser.mkdir()
    report = {
        "checkpoint_sha256": parity.file_sha256(checkpoint),
        "precision": "fp16",
        "backend": "webgpu",
        "user_agent": "test",
        "cases": {case.name: {"windows": 1, "segment_ms": 1000} for case in cases},
    }
    (browser / "report.json").write_text(json.dumps(report))
    for case in cases:  # a browser that found nothing
        np.zeros(synthetic.SHAPE, np.uint8).tofile(browser / f"{case.name}.bin")
    device = torch.device("cpu")
    _, passed = parity.compare_browser(checkpoint, cases, browser, device, max_gap=0.002)
    for case in cases:  # a browser that matches PyTorch exactly
        (browser / f"{case.name}.pytorch.bin").rename(browser / f"{case.name}.bin")
    text, matched = parity.compare_browser(checkpoint, cases, browser, device, max_gap=0.002)
    assert matched and not passed
    assert "| Mean | 1.0000 | 1.0000 | 1.0000 | +0.0000 | +0.0000 | +0.0000 |" in text


def test_browser_comparison_refuses_another_checkpoint(
    checkpoint: Path, cases: list[Case], tmp_path: Path
) -> None:
    (tmp_path / "report.json").write_text(json.dumps({"checkpoint_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="another checkpoint"):
        parity.compare_browser(checkpoint, cases, tmp_path, torch.device("cpu"), max_gap=0.002)


def test_parity_cases_are_the_seeded_draw() -> None:
    configs = Path(__file__).parents[1] / "configs"
    test = json.loads((configs / "splits.json").read_text())["test"]
    chosen = json.loads((configs / "parity_cases.json").read_text())
    assert random.Random(0).sample(sorted(test), 11) == [*chosen["parity"], chosen["sample"]]
