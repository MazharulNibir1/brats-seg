"""Match every BraTS 2023 case folder to its BraTS 2021 ID and published fold."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import openpyxl

from brats_seg.data.inspection import SCANS, SEGMENTATION, scan_folder

SHEET = "Sheet1"
NAME_2023, NAME_2021 = "BraTS2023", "BraTS2021"
PROBLEMS_SHOWN = 10


@dataclass(frozen=True)
class Case:
    folder: Path
    fold: int

    @property
    def name(self) -> str:
        return self.folder.name

    @property
    def patient(self) -> str:
        return self.name.rsplit("-", 1)[0]

    @property
    def images(self) -> list[Path]:
        """Scans in the teacher's channel order."""
        return [self.folder / f"{self.name}-{scan}.nii.gz" for scan in SCANS]

    @property
    def label(self) -> Path:
        return self.folder / f"{self.name}-{SEGMENTATION}.nii.gz"


def read_mapping(workbook: Path) -> dict[str, list[str | None]]:
    """Every 2021 ID listed beside each 2023 name, so that the caller can reject repeats."""
    book = openpyxl.load_workbook(workbook, data_only=True)
    if SHEET not in book.sheetnames:
        raise ValueError(f"{workbook.name} has no sheet {SHEET!r}: {book.sheetnames}")
    rows = book[SHEET].iter_rows(values_only=True)
    header = next(rows)
    if header.count(NAME_2023) != 1 or header.count(NAME_2021) != 1:
        raise ValueError(f"{workbook.name} needs one {NAME_2023} and one {NAME_2021}: {header}")
    key, value = header.index(NAME_2023), header.index(NAME_2021)
    mapping = defaultdict(list)
    for row in rows:
        mapping[row[key]].append(row[value])
    return dict(mapping)


def read_folds(path: Path) -> dict[str, int]:
    """2021 ID to fold number."""
    entries = json.loads(path.read_text())["training"]
    folds = {Path(e["label"]).name.removesuffix("_seg.nii.gz"): e["fold"] for e in entries}
    if len(folds) != len(entries):
        raise ValueError(f"{path.name} repeats {len(entries) - len(folds)} cases")
    return folds


def list_cases(data_root: Path, folds_file: Path) -> list[Case]:
    """All cases, sorted by name. Raises on any unmapped, duplicate or incomplete case."""
    found = scan_folder(data_root)
    problems = list(found.problems)
    if len(found.workbooks) > 1:
        problems.append(f"several workbooks: {[path.name for path in found.workbooks]}")
    if problems:
        raise ValueError("; ".join(problems[:PROBLEMS_SHOWN]))

    mapping = read_mapping(found.workbooks[0])
    folds = read_folds(folds_file)
    cases = []
    used: Counter[str] = Counter()
    for folder in found.cases:
        ids = mapping.get(folder.name, [])
        if len(ids) != 1:
            problems.append(f"{folder.name} has {len(ids)} rows in the workbook")
        elif ids[0] not in folds:
            problems.append(f"{folder.name} maps to {ids[0]!r}, which has no fold")
        else:
            used[ids[0]] += 1
            case = Case(folder, folds[ids[0]])
            missing = [path.name for path in (*case.images, case.label) if not path.is_file()]
            problems += [f"missing {name}" for name in missing]
            cases.append(case)
    problems += [f"{name} is the 2021 ID of {n} cases" for name, n in used.items() if n > 1]
    problems += [f"{name} has a fold but no data" for name in folds if name not in used]
    if problems:
        more = (
            f" (and {len(problems) - PROBLEMS_SHOWN} more)"
            if len(problems) > PROBLEMS_SHOWN
            else ""
        )
        raise ValueError("; ".join(problems[:PROBLEMS_SHOWN]) + more)
    return cases
