"""Deterministic preprocessing, identical to the teacher's original validation pipeline."""

import torch
from monai.transforms import (
    Compose,
    ConvertToMultiChannelBasedOnBratsClassesd,
    Lambdad,
    LoadImaged,
    NormalizeIntensityd,
)

from brats_seg.data.inspection import LABELS

ET_LABEL = 3  # BraTS 2023; it was 4 in BraTS 2021


def check_labels(label: torch.Tensor) -> torch.Tensor:
    if unexpected := set(label.unique().tolist()) - LABELS:
        raise ValueError(f"unexpected labels {sorted(unexpected)}")
    return label


def deterministic() -> Compose:
    """{"image": four paths, "label": path} to (4, x, y, z) scans and (TC, WT, ET) masks.

    The arrays keep the axis order stored in the files: no reorientation, respacing or cropping.
    """
    return Compose(
        [
            LoadImaged(["image", "label"], reader="NibabelReader"),
            Lambdad("label", check_labels),
            ConvertToMultiChannelBasedOnBratsClassesd("label", et_label=ET_LABEL),
            NormalizeIntensityd("image", nonzero=True, channel_wise=True),
        ]
    )
