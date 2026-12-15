"""Compare a candidate segmentation with a reference: fp16 against fp32 on val, to choose the
shipped precision, and the browser against PyTorch on the parity cases."""

import copy
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from brats_seg.config import Protocol
from brats_seg.data.dataset import Case
from brats_seg.data.inspection import REGIONS
from brats_seg.data.loader import prefetch
from brats_seg.data.transforms import normalised, region_masks
from brats_seg.engine.checkpoint import file_sha256, load_student
from brats_seg.engine.evaluation import CASES_AHEAD
from brats_seg.engine.inference import predict_in_brain_box
from brats_seg.metrics.brats import strict_dice

type Segmenter = Callable[[torch.Tensor], torch.Tensor]  # scans to (region, x, y, z) masks


def segmenter(model: torch.nn.Module, protocol: Protocol, dtype: torch.dtype) -> Segmenter:
    """The browser protocol with weights and activations in `dtype`; inputs and logits in fp32,
    as in the exported files."""
    model = copy.deepcopy(model).to(dtype)

    def window(scans: torch.Tensor) -> torch.Tensor:
        return model(scans.to(dtype)).float()

    return lambda image: (
        predict_in_brain_box(window, image, protocol).sigmoid() >= protocol.threshold
    )


def load_case(case: Case) -> tuple[torch.Tensor, torch.Tensor]:
    """Scans normalised over the whole volume, and (TC, WT, ET) masks."""
    volumes = normalised()({"image": case.images, "label": case.label})
    return volumes["image"].as_tensor(), region_masks(volumes["label"].as_tensor()).bool()


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines) + "\n"


def compare_precision(
    checkpoint: Path, cases: list[Case], device: torch.device, max_loss: float
) -> str:
    """Val Dice per region in exact fp32 and in fp16, and the precision to ship, as Markdown."""
    model, settings = load_student(checkpoint)
    protocol = Protocol(**settings["protocol"])
    # The reference is exact fp32: no TF32 convolutions or matrix products.
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    segmenters = {
        "fp32": segmenter(model.to(device), protocol, torch.float32),
        "fp16": segmenter(model.to(device), protocol, torch.float16),
    }
    dice: dict[str, list[torch.Tensor]] = {name: [] for name in segmenters}
    for done, (image, target) in enumerate(prefetch(load_case, cases, CASES_AHEAD), 1):
        for name, segment in segmenters.items():
            dice[name].append(strict_dice(segment(image.to(device)).cpu(), target))
        print(f"{done}/{len(cases)}", flush=True)
    means = {name: torch.stack(scores).mean(0) for name, scores in dice.items()}
    loss = means["fp32"] - means["fp16"]
    rows = [
        [region, f"{means['fp32'][r]:.4f}", f"{means['fp16'][r]:.4f}", f"{-loss[r]:+.4f}"]
        for r, region in enumerate(REGIONS)
    ]
    ship = "fp16" if bool((loss <= max_loss).all()) else "fp32"
    return (
        f"Val mean Dice, {len(cases)} cases, checkpoint sha256 {file_sha256(checkpoint)}, "
        f"{device.type}\n\n"
        + table(["Region", "fp32", "fp16", "fp16 - fp32"], rows)
        + f"\nShip {ship}: fp16 may lose at most {max_loss} per region.\n"
    )


def read_mask(path: Path, shape: tuple[int, ...]) -> torch.Tensor:
    """A mask as the page writes it: one byte per voxel, bit r set for region r, first axis
    fastest as in NIfTI files. Returns (region, x, y, z) masks."""
    flat = np.fromfile(path, np.uint8)
    if flat.size != np.prod(shape):
        raise ValueError(f"{path} has {flat.size} voxels, expected {shape}")
    bits = flat.reshape(shape, order="F")
    return torch.from_numpy(np.stack([(bits >> r) & 1 for r in range(len(REGIONS))])).bool()


def write_mask(path: Path, masks: torch.Tensor) -> None:
    """The inverse of `read_mask`."""
    bits = sum(mask.numpy().astype(np.uint8) << r for r, mask in enumerate(masks))
    np.asarray(bits, np.uint8).ravel(order="F").tofile(path)


def compare_browser(
    checkpoint: Path,
    cases: list[Case],
    browser: Path,
    device: torch.device,
    max_gap: float,
) -> tuple[str, bool]:
    """Writes PyTorch's masks beside the browser's. Per case and region: Dice between the browser's and PyTorch's masks, and the browser's
    Dice against the labels minus PyTorch's, as Markdown; and whether the gap is small enough."""
    report = json.loads((browser / "report.json").read_text())
    if report["checkpoint_sha256"] != file_sha256(checkpoint):
        raise ValueError(f"the browser ran a model from another checkpoint than {checkpoint}")
    model, settings = load_student(checkpoint)
    # One window at a time: the Mac this runs on has little memory to spare.
    protocol = replace(Protocol(**settings["protocol"]), window_batch=1)
    reference = segmenter(model.to(device), protocol, torch.float32)
    rows, agreement, change = [], [], []
    for case in cases:
        image, target = load_case(case)
        expected = reference(image.to(device)).cpu()
        write_mask(browser / f"{case.name}.pytorch.bin", expected)
        actual = read_mask(browser / f"{case.name}.bin", tuple(target.shape[1:]))
        agreement.append(strict_dice(actual, expected))
        change.append(strict_dice(actual, target) - strict_dice(expected, target))
        timing = report["cases"][case.name]
        rows.append(
            [case.name, *(f"{d:.4f}" for d in agreement[-1]), *(f"{d:+.4f}" for d in change[-1])]
            + [f"{timing['windows']}", f"{timing['segment_ms'] / 1000:.1f}"]
        )
    gap = 1 - torch.stack(agreement).mean(0)
    rows.append(
        [
            "Mean",
            *(f"{1 - g:.4f}" for g in gap),
            *(f"{d:+.4f}" for d in torch.stack(change).mean(0)),
        ]
        + ["", ""]
    )
    passed = bool((gap <= max_gap).all())
    header = ["Case", *(f"{r} agreement" for r in REGIONS), *(f"{r} change" for r in REGIONS)]
    text = (
        f"Browser against PyTorch fp32 ({device.type}): {report['precision']} model on "
        f"{report['backend']}, {report['user_agent']}. Agreement: Dice between the two masks. "
        "Change: the browser's Dice against the labels minus PyTorch's.\n\n"
        + table([*header, "Windows", "Seconds"], rows)
        + f"\n{'PASS' if passed else 'FAIL'}: 1 - mean agreement must be at most "
        f"{max_gap} per region; it is {', '.join(f'{g:.4f}' for g in gap)}.\n"
    )
    return text, passed
