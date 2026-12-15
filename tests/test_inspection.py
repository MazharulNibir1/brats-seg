import gzip
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import openpyxl
import pytest

from brats_seg.cli import main
from brats_seg.data.inspection import SCANS, describe_workbook, inspect_case
from brats_seg.utils.environment import compatibility_warnings, dependency_problems

SHAPE = (12, 10, 8)


def save(path: Path, volume: np.ndarray, spacing: float = 1.0) -> None:
    nib.save(nib.Nifti1Image(volume, np.diag([-spacing, -spacing, spacing, 1])), path)


def make_case(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    scan = np.zeros(SHAPE, np.int16)
    scan[2:9, 1:6, 3:7] = 100
    for kind in SCANS:
        save(folder / f"{name}-{kind}.nii.gz", scan)
    seg = np.zeros(SHAPE, np.uint8)
    seg[3, 2, 3:6] = [1, 2, 3]
    save(folder / f"{name}-seg.nii.gz", seg)
    return folder


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    for name in ("BraTS-GLI-00001-000", "BraTS-GLI-00001-001", "BraTS-GLI-00002-000"):
        make_case(root / "extracted", name)
    book = openpyxl.Workbook()
    book.active.append(["first", "second"])
    for row in range(9):
        book.active.append([f"a{row}", f"b{row}"])
    book.save(root / "mapping.xlsx")
    return root


def run(data_root: Path, *extra: str) -> tuple[int, dict]:
    out = data_root.parent / "out"
    code = main(["inspect", "--data-root", str(data_root), "--out-root", str(out), *extra])
    return code, json.loads((out / "inspect.json").read_text())


def seg_of(folder: Path) -> Path:
    return folder / f"{folder.name}-seg.nii.gz"


def test_clean_data_passes(data_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    before = {p: p.stat().st_mtime_ns for p in data_root.rglob("*")}
    code, report = run(data_root)
    assert code == 0
    summary = report["summary"]
    assert summary["cases_inspected"] == 3
    assert summary["patients_with_several_scans"] == {"BraTS-GLI-00001": 2}
    assert summary["geometry"] == {"12x10x8 | 1x1x1 mm | LPS": 3}
    assert summary["brain_box"]["max"] == [7, 5, 4]
    (sheet,) = next(iter(report["workbooks"].values())).values()
    assert sheet["columns"] == ["first", "second"]
    assert len(sheet["first_rows"]) == 5
    assert "('a4', 'b4')" in capsys.readouterr().out
    assert before == {p: p.stat().st_mtime_ns for p in data_root.rglob("*")}


def test_limit(data_root: Path) -> None:
    _, report = run(data_root, "--limit", "1")
    assert (report["summary"]["cases_found"], report["summary"]["cases_inspected"]) == (3, 1)


def truncate(folder: Path) -> None:
    seg_of(folder).write_bytes(seg_of(folder).read_bytes()[:-20])


def corrupt_checksum(folder: Path) -> None:
    data = bytearray(seg_of(folder).read_bytes())
    data[-8] ^= 1
    seg_of(folder).write_bytes(data)


def not_nifti(folder: Path) -> None:
    seg_of(folder).write_bytes(gzip.compress(b"not a volume"))


def wrong_label(folder: Path) -> None:
    save(seg_of(folder), np.full(SHAPE, 4, np.uint8))


def wrong_shape(folder: Path) -> None:
    save(seg_of(folder), np.zeros((12, 10, 9), np.uint8))


def blank_scan(folder: Path) -> None:
    save(folder / f"{folder.name}-t1c.nii.gz", np.zeros(SHAPE, np.int16))


def other_spacing(folder: Path) -> None:
    for path in folder.iterdir():
        save(path, np.asarray(nib.load(path).dataobj), spacing=2.0)


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda folder: seg_of(folder).unlink(), "missing seg"),
        (truncate, "unreadable seg"),
        (corrupt_checksum, "unreadable seg"),
        (not_nifti, "unreadable seg"),
        (wrong_label, "unexpected labels [4]"),
        (wrong_shape, "files disagree on geometry"),
        (blank_scan, "t1c is all zero"),
        (other_spacing, "unusual geometry 12x10x8 | 2x2x2 mm"),
    ],
)
def test_broken_case_is_reported(data_root: Path, damage, message: str) -> None:
    damage(data_root / "extracted" / "BraTS-GLI-00002-000")
    code, report = run(data_root)
    assert code == 1
    ((problem, cases),) = report["summary"]["case_problems"].items()
    assert problem.startswith(message)
    assert cases == ["BraTS-GLI-00002-000"]


def test_empty_region_is_not_a_problem(tmp_path: Path) -> None:
    folder = make_case(tmp_path, "BraTS-GLI-00003-000")
    save(seg_of(folder), np.full(SHAPE, 2, np.uint8))
    report = inspect_case(folder)
    assert report.empty_regions == ["TC", "ET"]
    assert not report.problems


def test_short_sheet_is_not_padded(tmp_path: Path) -> None:
    book = openpyxl.Workbook()
    book.active.append(["only", "header"])
    book.save(tmp_path / "short.xlsx")
    (sheet,) = describe_workbook(tmp_path / "short.xlsx").values()
    assert sheet == {"rows": 1, "columns": ("only", "header"), "first_rows": []}


def test_folder_problems(data_root: Path) -> None:
    make_case(data_root / "copy", "BraTS-GLI-00002-000")
    make_case(data_root, "BraTS-GLI-odd")
    (data_root / "mapping.xlsx").write_bytes(b"broken")
    code, report = run(data_root)
    text = "\n".join(report["summary"]["folder_problems"])
    assert code == 1
    assert "BraTS-GLI-00002-000 appears in 2 folders" in text
    assert "scans outside" in text
    assert "unreadable mapping.xlsx" in text


def test_refuses_to_write_into_the_data(data_root: Path) -> None:
    inside = str(data_root / "out")
    assert main(["inspect", "--data-root", str(data_root), "--out-root", inside]) == 2
    assert not (data_root / "out").exists()


def test_compatibility_warnings() -> None:
    old = compatibility_warnings(
        (3, 11), {"numpy": "1.26.4", "torch": "2.9.1", "monai": None, "einops": "0.8"}, False
    )
    assert len(old) == 3
    current = {"numpy": "2.5.5", "torch": "2.9.1", "monai": "1.6.2", "einops": "0.8.2"}
    assert compatibility_warnings((3, 12), current, True) == []


def test_dependency_problems_are_named(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("# comment\n\nnumpy>=2\nopenpyxl\n")
    assert dependency_problems(requirements) == []
    requirements.write_text("numpy==1.0\nno-such-package==2\n")
    wrong, absent = dependency_problems(requirements)
    assert wrong.startswith("requirements.txt needs numpy==1.0: found 2")
    assert absent == "requirements.txt needs no-such-package==2: it is missing"
