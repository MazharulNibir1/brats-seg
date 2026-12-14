"""Preprocessing that matches the teacher's, the brain-box crop, and random training crops."""

import numpy as np
import torch
from monai.transforms import (
    Compose,
    ConvertToMultiChannelBasedOnBratsClasses,
    ConvertToMultiChannelBasedOnBratsClassesd,
    Lambdad,
    LoadImaged,
    NormalizeIntensityd,
)

from brats_seg.config import AugmentationConfig
from brats_seg.data.dataset import Case
from brats_seg.data.inspection import LABELS

ET_LABEL = 3  # BraTS 2023; it was 4 in BraTS 2021
ORDER_STREAM, AUGMENTATION_STREAM = 0, 1  # keep the two uses of one seed independent

type Sample = tuple[torch.Tensor, torch.Tensor]  # fp16 scans (4, x, y, z), uint8 labels (x, y, z)


def check_labels(label: torch.Tensor) -> torch.Tensor:
    if unexpected := set(label.unique().tolist()) - LABELS:
        raise ValueError(f"unexpected labels {sorted(unexpected)}")
    return label


def normalised() -> Compose:
    """{"image": four paths, "label": path} to (4, x, y, z) scans and the (x, y, z) label map.

    The arrays keep the axis order stored in the files: no reorientation, respacing or cropping.
    """
    return Compose(
        [
            LoadImaged(["image", "label"], reader="NibabelReader"),
            Lambdad("label", check_labels),
            NormalizeIntensityd("image", nonzero=True, channel_wise=True),
        ]
    )


def deterministic() -> Compose:
    """As `normalised`, with the label map turned into (TC, WT, ET) masks."""
    convert = ConvertToMultiChannelBasedOnBratsClassesd("label", et_label=ET_LABEL)
    return Compose([*normalised().transforms, convert])


def region_masks(label: torch.Tensor) -> torch.Tensor:
    """(x, y, z) label map to (TC, WT, ET) masks as floats."""
    masks = ConvertToMultiChannelBasedOnBratsClasses(et_label=ET_LABEL)(label)
    return torch.as_tensor(masks).float()


def brain_box(image: torch.Tensor, minimum: int) -> tuple[slice, slice, slice]:
    """Smallest box around every non-zero voxel of any scan, widened evenly to `minimum`."""
    brain = image.any(0)
    if min(brain.shape) < minimum:
        raise ValueError(f"a {tuple(brain.shape)} volume is smaller than the {minimum} window")
    box = []
    for axis, others in enumerate(((1, 2), (0, 2), (0, 1))):
        inside = brain.any(others).nonzero()
        first, size = int(inside[0]), int(inside[-1] - inside[0]) + 1
        length = max(size, minimum)
        start = min(max(first - (length - size) // 2, 0), brain.shape[axis] - length)
        box.append(slice(start, start + length))
    return box[0], box[1], box[2]


def load_cropped(case: Case, minimum: int) -> Sample:
    """Normalise over the whole volume, then crop to the brain box, as the browser does."""
    volumes = normalised()({"image": case.images, "label": case.label})
    image, label = volumes["image"].as_tensor(), volumes["label"].as_tensor()
    box = brain_box(image, minimum)
    return image[:, *box].to(torch.float16), label[box].to(torch.uint8)


def random_gpu(
    samples: list[Sample], config: AugmentationConfig, size: int, seed: int, step: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One random cubic crop per sample: scans, region masks and brain mask, batch first.

    Every choice depends only on (seed, step), so both arms see the same crops and a resumed run
    continues as if it had not stopped. The work runs on whatever device holds the samples.
    """
    rng = np.random.default_rng((seed, AUGMENTATION_STREAM, step))
    images, targets, brains = [], [], []
    for image, label in samples:
        corner = [int(rng.integers(length - size + 1)) for length in label.shape]
        window = tuple(slice(start, start + size) for start in corner)
        flips = [axis - 3 for axis in range(3) if rng.random() < config.flip]
        scale = 1 + rng.uniform(-config.scale, config.scale)
        shift = rng.uniform(-config.shift, config.shift)

        scans = image[:, *window].float().flip(flips)
        images.append(scans * scale + shift)
        targets.append(region_masks(label[window]).flip(flips))
        brains.append(scans.any(0, keepdim=True))
    return torch.stack(images), torch.stack(targets), torch.stack(brains)
