"""Frozen MONAI SwinUNETR teacher (BraTS21, fold 0)."""

from pathlib import Path

import numpy as np
import torch
from monai.networks.nets import SwinUNETR

# The checkpoint also stores best_acc as a NumPy scalar, under NumPy 1.x's module path.
NUMPY_SCALAR = [
    (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
    np.dtype,
    np.dtypes.Float32DType,
]


def load_teacher(checkpoint: Path) -> SwinUNETR:
    """Input channels: flair, t1ce, t1, t2. Output logits: TC, WT, ET."""
    model = SwinUNETR(in_channels=4, out_channels=3, feature_size=48)
    with torch.serialization.safe_globals(NUMPY_SCALAR):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval()
