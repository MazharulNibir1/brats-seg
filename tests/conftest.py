"""A synthetic BraTS folder whose scans reveal the labels, each region in a different scan."""

import json
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import openpyxl
import pytest

SHAPE = (20, 18, 17)
# 2023 folder name, 2021 ID, fold. Numbers disagree on purpose; patient 00001 is in both folds.
CASES = [
    ("BraTS-GLI-00001-000", "BraTS2021_00007", 0),
    ("BraTS-GLI-00001-001", "BraTS2021_00002", 1),
    ("BraTS-GLI-00002-000", "BraTS2021_00001", 0),
    ("BraTS-GLI-00003-000", "BraTS2021_00004", 1),
    ("BraTS-GLI-00004-000", "BraTS2021_00003", 2),
]
NO_ENHANCING = "BraTS-GLI-00002-000"


@dataclass(frozen=True)
class Dataset:
    root: Path
    folds: Path

    def folder(self, name: str) -> Path:
        return self.root / "extracted" / name

    def write_workbook(self, rows: list[tuple], sheet: str = "Sheet1") -> None:
        book = openpyxl.Workbook()
        book.active.title = sheet
        for row in rows:
            book.active.append(row)
        book.save(self.root / "mapping.xlsx")

    def write_folds(self, folds: list[tuple[str, int]]) -> None:
        entries = [{"fold": fold, "label": f"T/{name}/{name}_seg.nii.gz"} for name, fold in folds]
        self.folds.write_text(json.dumps({"training": entries}))


def save_volume(path: Path, volume: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(volume, np.diag([-1, -1, 1, 1])), path)


def _write_case(folder: Path) -> None:
    folder.mkdir(parents=True)
    label = np.zeros(SHAPE, np.uint8)
    label[3:12, 4:10, 2:8] = 2
    label[4:9, 5:9, 3:7] = 1
    if folder.name != NO_ENHANCING:
        label[5:8, 6:8, 4:6] = 3
    bright = {"t2f": label > 0, "t1c": label == 3, "t1n": (label == 1) | (label == 3)}
    for scan in ("t2f", "t1c", "t1n", "t2w"):
        volume = np.zeros(SHAPE, np.int16)
        volume[1:-1, 1:-1, 1:-1] = 10
        volume[bright.get(scan, label < 0)] = 100
        save_volume(folder / f"{folder.name}-{scan}.nii.gz", volume)
    save_volume(folder / f"{folder.name}-seg.nii.gz", label)


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    data = Dataset(tmp_path / "data", tmp_path / "folds.json")
    for name, _, _ in CASES:
        _write_case(data.folder(name))
    # Extra columns and a case that is not on disk, as in the real workbook.
    data.write_workbook(
        [("Site", "BraTS2021", "Other", "BraTS2023"), (1, None, "x", "BraTS-GLI-09999-000")]
        + [(1, old, "x", new) for new, old, _ in CASES]
    )
    data.write_folds([(old, fold) for _, old, fold in CASES])
    return data
