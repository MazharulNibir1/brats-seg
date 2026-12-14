"""A tiny BraTS-like folder whose scans reveal the labels, for --debug and the tests."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import openpyxl

SHAPE = (20, 18, 17)
type Row = tuple[str, str, int]  # 2023 folder name, 2021 ID, fold
DEBUG_CASES: list[Row] = [
    ("BraTS-GLI-00001-000", "BraTS2021_00005", 0),
    ("BraTS-GLI-00001-001", "BraTS2021_00004", 1),
    ("BraTS-GLI-00002-000", "BraTS2021_00003", 1),
    ("BraTS-GLI-00003-000", "BraTS2021_00002", 2),
    ("BraTS-GLI-00004-000", "BraTS2021_00001", 3),
]


def save_volume(path: Path, volume: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(volume, np.diag([-1, -1, 1, 1])), path)


def write_case(folder: Path, *, enhancing: bool = True) -> None:
    """t2f is bright over the whole tumour, t1n over its core and t1c over its enhancing part."""
    folder.mkdir(parents=True)
    label = np.zeros(SHAPE, np.uint8)
    label[3:12, 4:10, 2:8] = 2
    label[4:9, 5:9, 3:7] = 1
    if enhancing:
        label[5:8, 6:8, 4:6] = 3
    bright = {"t2f": label > 0, "t1c": label == 3, "t1n": (label == 1) | (label == 3)}
    for scan in ("t2f", "t1c", "t1n", "t2w"):
        volume = np.zeros(SHAPE, np.int16)
        volume[1:-1, 1:-1, 1:-1] = 10
        volume[bright.get(scan, label < 0)] = 100
        save_volume(folder / f"{folder.name}-{scan}.nii.gz", volume)
    save_volume(folder / f"{folder.name}-seg.nii.gz", label)


def write_workbook(path: Path, rows: list[tuple], sheet: str = "Sheet1") -> None:
    book = openpyxl.Workbook()
    book.active.title = sheet
    for row in rows:
        book.active.append(row)
    book.save(path)


def write_folds(path: Path, folds: list[tuple[str, int]]) -> None:
    entries = [{"fold": fold, "label": f"T/{name}/{name}_seg.nii.gz"} for name, fold in folds]
    path.write_text(json.dumps({"training": entries}))


def write_debug_data(root: Path, folds: Path) -> None:
    for name, _, _ in DEBUG_CASES:
        write_case(root / name)
    write_workbook(
        root / "mapping.xlsx",
        [("BraTS2021", "BraTS2023"), *((old, new) for new, old, _ in DEBUG_CASES)],
    )
    write_folds(folds, [(old, fold) for _, old, fold in DEBUG_CASES])
