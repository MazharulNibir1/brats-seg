"""A synthetic BraTS folder whose scans reveal the labels, each region in a different scan."""

from dataclasses import dataclass
from pathlib import Path

import pytest

from brats_seg.data import synthetic
from brats_seg.data.synthetic import SHAPE, Row, save_volume

__all__ = ["SHAPE", "save_volume"]

# 2023 folder name, 2021 ID, fold. Numbers disagree on purpose; patient 00001 is in both folds.
CASES: list[Row] = [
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
        synthetic.write_workbook(self.root / "mapping.xlsx", rows, sheet)

    def write_folds(self, folds: list[tuple[str, int]]) -> None:
        synthetic.write_folds(self.folds, folds)


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    data = Dataset(tmp_path / "data", tmp_path / "folds.json")
    for name, _, _ in CASES:
        synthetic.write_case(data.folder(name), enhancing=name != NO_ENHANCING)
    # Extra columns and a case that is not on disk, as in the real workbook.
    data.write_workbook(
        [("Site", "BraTS2021", "Other", "BraTS2023"), (1, None, "x", "BraTS-GLI-09999-000")]
        + [(1, old, "x", new) for new, old, _ in CASES]
    )
    data.write_folds([(old, fold) for _, old, fold in CASES])
    return data
