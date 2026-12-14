"""Read-only check of the raw BraTS 2023 GLI folder and its mapping workbook."""

from __future__ import annotations

import gzip
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import openpyxl

SCANS = ("t2f", "t1c", "t1n", "t2w")
SEGMENTATION = "seg"
CASE_NAME = re.compile(r"(BraTS-GLI-\d{5})-\d{3}")
LABELS = {0, 1, 2, 3}
REGIONS = {"TC": {1, 3}, "WT": {1, 2, 3}, "ET": {3}}
WORKBOOK_ROWS = 5
PROGRESS_EVERY = 50


@dataclass
class DataFolder:
    cases: list[Path] = field(default_factory=list)
    workbooks: list[Path] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


@dataclass
class CaseReport:
    case: str
    files: list[str] = field(default_factory=list)
    geometry: str | None = None
    labels: list[float] | None = None
    empty_regions: list[str] = field(default_factory=list)
    brain_box: list[int] | None = None
    problems: list[str] = field(default_factory=list)


def scan_folder(root: Path) -> DataFolder:
    """Find case folders by name at any depth, and any workbook beside them."""
    found = DataFolder()

    def unreadable(error: OSError) -> None:
        found.problems.append(f"cannot list {error.filename}: {error.strerror}")

    for folder, subfolders, files in os.walk(root, onerror=unreadable):
        path = Path(folder)
        if CASE_NAME.fullmatch(path.name):
            found.cases.append(path)
            subfolders.clear()
            continue
        found.workbooks += [path / name for name in files if name.endswith(".xlsx")]
        if any(name.endswith(".nii.gz") for name in files):
            found.problems.append(f"scans outside a BraTS-GLI-XXXXX-XXX folder: {path}")
    found.cases.sort(key=lambda path: path.name)
    for name, count in Counter(path.name for path in found.cases).items():
        if count > 1:
            found.problems.append(f"{name} appears in {count} folders")
    if not found.cases:
        found.problems.append(f"no BraTS-GLI-XXXXX-XXX folders under {root}")
    if not found.workbooks:
        found.problems.append(f"no .xlsx workbook under {root}")
    return found


def describe_workbook(path: Path) -> dict[str, Any]:
    """Each sheet's row count, first row and the next five, without interpreting them."""
    book = openpyxl.load_workbook(path, data_only=True)
    sheets = {}
    for sheet in book.worksheets:
        total = sheet.max_row  # read first: iterating past the end adds blank rows
        last = min(total, WORKBOOK_ROWS + 1)
        rows = list(sheet.iter_rows(max_row=last, values_only=True))
        sheets[sheet.title] = {
            "rows": total,
            "columns": rows[0] if rows else (),
            "first_rows": rows[1:],
        }
    return sheets


def _read_volume(path: Path) -> tuple[np.ndarray, str]:
    # Decompressing the whole file also verifies the gzip checksum, which nibabel does not.
    image = nib.Nifti1Image.from_bytes(gzip.decompress(path.read_bytes()))
    shape = "x".join(map(str, image.shape))
    spacing = "x".join(f"{size:.3g}" for size in image.header.get_zooms())
    orientation = "".join(axis or "?" for axis in nib.aff2axcodes(image.affine))
    return np.asanyarray(image.dataobj), f"{shape} | {spacing} mm | {orientation}"


def _box_size(mask: np.ndarray) -> list[int]:
    extents = [np.flatnonzero(mask.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))]
    return [int(extent[-1] - extent[0] + 1) for extent in extents]


def inspect_case(folder: Path) -> CaseReport:
    report = CaseReport(folder.name)
    geometries: dict[str, str] = {}
    brain: np.ndarray | None = None
    try:
        report.files = sorted(path.name for path in folder.iterdir())
    except OSError as error:
        report.problems.append(f"cannot list folder: {error.strerror}")
        return report

    for kind in (*SCANS, SEGMENTATION):
        name = f"{folder.name}-{kind}.nii.gz"
        if name not in report.files:
            report.problems.append(f"missing {kind}")
            continue
        try:
            volume, geometries[kind] = _read_volume(folder / name)
        except Exception as error:  # noqa: BLE001 - any broken file is reported, not fatal
            report.problems.append(f"unreadable {kind}: {type(error).__name__}: {error}")
            continue
        if kind == SEGMENTATION:
            report.labels = np.unique(volume).tolist()
            present = set(report.labels)
            report.empty_regions = [r for r, labels in REGIONS.items() if not labels & present]
            if unexpected := sorted(present - LABELS):
                report.problems.append(f"unexpected labels {unexpected[:10]}")
            continue
        mask = volume != 0
        if not mask.any():
            report.problems.append(f"{kind} is all zero")
        if brain is None:
            brain = mask
        elif brain.shape == mask.shape:
            brain |= mask

    if len(set(geometries.values())) > 1:
        report.problems.append(f"files disagree on geometry: {geometries}")
    elif geometries:
        report.geometry = next(iter(geometries.values()))
        if brain is not None and brain.ndim == 3 and brain.any():
            report.brain_box = _box_size(brain)
    return report


def inspect_cases(folders: list[Path], threads: int) -> list[CaseReport]:
    reports = []
    start = time.monotonic()
    pool = ThreadPoolExecutor(threads)
    try:
        for done, report in enumerate(pool.map(inspect_case, folders), 1):
            reports.append(report)
            if done % PROGRESS_EVERY == 0 or done == len(folders):
                left = (time.monotonic() - start) / done * (len(folders) - done)
                print(f"{done}/{len(folders)} cases, {left / 60:.1f} min left", file=sys.stderr)
    finally:
        pool.shutdown(cancel_futures=True)
    return reports


def summarise(folder: DataFolder, reports: list[CaseReport]) -> dict[str, Any]:
    """Aggregate the per-case reports; cases off the commonest geometry become problems."""
    geometries = Counter(r.geometry for r in reports if r.geometry)
    grouped: defaultdict[str, list[str]] = defaultdict(list)
    for report in reports:
        for problem in report.problems:
            grouped[problem].append(report.case)
        if report.geometry and report.geometry != geometries.most_common(1)[0][0]:
            grouped[f"unusual geometry {report.geometry}"].append(report.case)

    boxes = np.array([r.brain_box for r in reports if r.brain_box]).reshape(-1, 3)
    patients = Counter(path.name.rsplit("-", 1)[0] for path in folder.cases)
    return {
        "cases_found": len(folder.cases),
        "cases_inspected": len(reports),
        "patients": len(patients),
        "patients_with_several_scans": {p: n for p, n in patients.items() if n > 1},
        "geometry": dict(geometries),
        "labels": dict(Counter(str(r.labels) for r in reports if r.labels is not None)),
        "empty_regions": {
            region: [r.case for r in reports if region in r.empty_regions] for region in REGIONS
        },
        "brain_box": {
            "min": boxes.min(axis=0).tolist(),
            "median": np.median(boxes, axis=0).tolist(),
            "max": boxes.max(axis=0).tolist(),
            "mean_voxels": int(boxes.prod(axis=1).mean()),
        }
        if len(boxes)
        else None,
        "folder_problems": folder.problems,
        "case_problems": dict(grouped),
    }


def print_summary(summary: dict[str, Any]) -> None:
    repeated = summary["patients_with_several_scans"]
    print(f"cases: {summary['cases_found']} found, {summary['cases_inspected']} inspected")
    print(f"patients: {summary['patients']}, {len(repeated)} with several scans")
    for title in ("geometry", "labels"):
        for value, count in summary[title].items():
            print(f"{title}: {value}: {count} cases")
    empty = {region: len(cases) for region, cases in summary["empty_regions"].items()}
    print(f"cases with an empty region: {empty}")
    print(f"brain box in voxels: {summary['brain_box']}")
    for problem in summary["folder_problems"]:
        print(f"PROBLEM {problem}")
    for problem, cases in summary["case_problems"].items():
        more = ", ..." if len(cases) > 5 else ""
        print(f"PROBLEM {problem}: {len(cases)} cases: {', '.join(cases[:5])}{more}")
