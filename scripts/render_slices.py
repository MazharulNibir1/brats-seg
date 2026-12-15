"""Render the demo page's pictures: greyscale slices of every scan of each sample case, through the
centre of its expert-labelled tumour, in three planes, with one treatment for all.

    python scripts/render_slices.py  ->  web/samples/slices/<case>/<scan>-<plane>.webp

They are derived from BraTS data (CC BY-NC 4.0), so they ship in the samples release with the
scans, not in git (reports/design.md, section 4)."""

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCANS = ("t2f", "t1n", "t1c", "t2w")
PLANES = ("axial", "coronal", "sagittal")
SCALE = 2  # 1 mm voxels drawn at 2 px, sharp on high-density screens


def to_bytes(volume: np.ndarray) -> np.ndarray:
    """Brain voxels from their 0.5th to 99.5th percentile onto 0-255; the background stays black."""
    low, high = np.percentile(volume[volume > 0], [0.5, 99.5])
    return (np.clip((volume - low) / max(high - low, 1e-6), 0, 1) * 255).astype(np.uint8)


def plane(volume: np.ndarray, name: str, at: tuple[int, int, int]) -> np.ndarray:
    """One slice through voxel `at`, rows top to bottom: anterior up for axial, superior up for
    the others, as NIfTI's first two axes run towards the left and posterior on BraTS's grid."""
    x, y, z = at
    picked = {
        "axial": volume[:, :, z],
        "coronal": volume[:, y, :],
        "sagittal": volume[x, :, :],
    }[name]
    return np.flipud(picked.T) if name != "axial" else picked.T


def render_case(folder: Path, out: Path) -> list[Path]:
    """Every scan in every plane through the centre of the labelled tumour, as WebP files."""
    labels = np.asarray(nib.load(folder / f"{folder.name}-seg.nii.gz").dataobj)
    found = np.argwhere(labels > 0)
    if not len(found):
        raise ValueError(f"{folder.name}: the labels contain no tumour")
    centre = tuple(int(v) for v in found.mean(0).round())
    volumes = [
        np.asarray(nib.load(folder / f"{folder.name}-{scan}.nii.gz").dataobj) for scan in SCANS
    ]
    brain = np.argwhere(np.any([v > 0 for v in volumes], axis=0))
    low, high = brain.min(0), brain.max(0) + 1  # pictures are cropped to the brain
    out.mkdir(parents=True, exist_ok=True)
    written = []
    box = tuple(slice(lo, hi) for lo, hi in zip(low, high, strict=True))
    inside = tuple(int(c - lo) for c, lo in zip(centre, low, strict=True))
    for scan, volume in zip(SCANS, volumes, strict=True):
        cropped = to_bytes(volume)[box]
        for name in PLANES:
            picture = Image.fromarray(np.ascontiguousarray(plane(cropped, name, inside)), "L")
            picture = picture.resize((picture.width * SCALE, picture.height * SCALE), Image.LANCZOS)
            path = out / f"{scan}-{name}.webp"
            picture.save(path, quality=80)
            written.append(path)
    return written


if __name__ == "__main__":
    samples = json.loads((ROOT / "web/samples/samples.json").read_text())["samples"]
    for sample in samples:
        case = sample["case"]
        render_case(ROOT / "data/parity" / case, ROOT / "web/samples/slices" / case)
        print(case, file=sys.stderr)
