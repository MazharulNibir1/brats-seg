"""Frozen MONAI SwinUNETR teacher (BraTS21, fold 0)."""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch
from monai.networks.nets import SwinUNETR
from monai.networks.nets.swin_unetr import PatchMergingV2

from brats_seg.config import TeacherFiles

# The checkpoint also stores best_acc as a NumPy scalar, under NumPy 1.x's module path.
NUMPY_SCALAR: list[Any] = [
    (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),  # type: ignore[attr-defined]
    np.dtype,
    np.dtypes.Float32DType,
]
# First voxel of each 2x2x2 sub-grid, in the order the checkpoint was trained with.
MERGE_OFFSETS = (
    (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (1, 0, 1), (0, 1, 0), (0, 0, 1), (1, 1, 1),
)  # fmt: skip


class OriginalPatchMerging(PatchMergingV2):
    """Patch merging as in MONAI before 1.5.0, which repeats two sub-grids and omits two others.

    MONAI 1.5.0 corrected "merging" (PR 8285). The old weights still load, but the corrected layer
    gives them inputs they were not trained on.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The teacher's 128^3 window keeps every stage even, so no padding is needed.
        parts = [x[:, i::2, j::2, k::2] for i, j, k in MERGE_OFFSETS]
        return self.reduction(self.norm(torch.cat(parts, -1)))


def fetch_verified(url: str, sha256: str, path: Path) -> Path:
    """Download unless `path` exists. Either way, raise if the content is not the expected one."""
    source = path
    if not path.exists():
        source = path.with_name(path.name + ".part")
        print(f"downloading {url}", flush=True)
        urllib.request.urlretrieve(url, source)
    with source.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != sha256:
        raise ValueError(f"{source} has SHA-256 {actual}, expected {sha256}. Delete it and rerun.")
    return source.rename(path)


def fetch_folds(files: TeacherFiles, folder: Path) -> Path:
    return fetch_verified(
        f"{files.release}/{files.folds}", files.folds_sha256, folder / files.folds
    )


def fetch_archive(files: TeacherFiles, folder: Path) -> Path:
    return fetch_verified(
        f"{files.release}/{files.archive}", files.archive_sha256, folder / files.archive
    )


def open_checkpoint(archive: Path) -> BinaryIO:
    """The single checkpoint in the release archive, read into memory to save disk space."""
    with zipfile.ZipFile(archive) as files:
        names = [n for n in files.namelist() if n.endswith(".pt") and "__MACOSX" not in n]
        if len(names) != 1:
            raise ValueError(f"expected one checkpoint in {archive}, found {names}")
        return io.BytesIO(files.read(names[0]))


def load_teacher(checkpoint: Path | BinaryIO) -> SwinUNETR:
    """Input channels: flair, t1ce, t1, t2. Output logits: TC, WT, ET."""
    model = SwinUNETR(
        in_channels=4,
        out_channels=3,
        feature_size=48,
        downsample=OriginalPatchMerging,  # type: ignore[arg-type]
    )
    with torch.serialization.safe_globals(NUMPY_SCALAR):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval()
