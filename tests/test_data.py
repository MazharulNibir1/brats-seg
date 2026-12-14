import threading
from collections.abc import Callable

import nibabel as nib
import numpy as np
import pytest
import torch
from conftest import CASES, SHAPE, Dataset, save_volume

from brats_seg.data.dataset import list_cases
from brats_seg.data.loader import prefetch
from brats_seg.data.transforms import deterministic

FIRST, SECOND = CASES[0][0], CASES[1][0]
HEADER = ("BraTS2023", "BraTS2021")
ROWS = [(new, old) for new, old, _ in CASES]
FOLDS = [(old, fold) for _, old, fold in CASES]


def test_mapping_uses_the_workbook_not_the_numbers(dataset: Dataset) -> None:
    cases = list_cases(dataset.root, dataset.folds)
    assert [(case.name, case.fold) for case in cases] == [(new, fold) for new, _, fold in CASES]
    assert cases[0].patient == cases[1].patient == "BraTS-GLI-00001"
    scans = [path.name.rsplit("-", 1)[1] for path in cases[0].images]
    assert scans == ["t2f.nii.gz", "t1c.nii.gz", "t1n.nii.gz", "t2w.nii.gz"]


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda d: d.write_workbook([HEADER, *ROWS[1:]]), f"{FIRST} has 0 rows"),
        (lambda d: d.write_workbook([HEADER, *ROWS, ROWS[0]]), f"{FIRST} has 2 rows"),
        (lambda d: d.write_workbook([HEADER, (FIRST, None), *ROWS[1:]]), "maps to None"),
        (
            lambda d: d.write_workbook([HEADER, (FIRST, CASES[1][1]), *ROWS[1:]]),
            "BraTS2021_00002 is the 2021 ID of 2 cases",
        ),
        (lambda d: d.write_workbook([HEADER, *ROWS], "Other"), "no sheet 'Sheet1'"),
        (lambda d: d.write_workbook([("BraTS2023", "ID"), *ROWS]), "needs one BraTS2023"),
        (lambda d: d.write_folds(FOLDS[1:]), "which has no fold"),
        (lambda d: d.write_folds([*FOLDS, ("BraTS2021_99999", 0)]), "has a fold but no data"),
        (lambda d: d.write_folds([*FOLDS, FOLDS[0]]), "repeats 1 cases"),
        (lambda d: (d.folder(SECOND) / f"{SECOND}-t1n.nii.gz").unlink(), "missing .*-t1n"),
        (lambda d: (d.root / "copy" / FIRST).mkdir(parents=True), "appears in 2 folders"),
        (lambda d: (d.root / "second.xlsx").touch(), "several workbooks"),
        (lambda d: (d.root / "mapping.xlsx").unlink(), "no .xlsx workbook"),
    ],
)
def test_bad_mapping_raises(
    dataset: Dataset, damage: Callable[[Dataset], object], message: str
) -> None:
    damage(dataset)
    with pytest.raises(ValueError, match=message):
        list_cases(dataset.root, dataset.folds)


def load(dataset: Dataset) -> dict[str, torch.Tensor]:
    case = list_cases(dataset.root, dataset.folds)[0]
    return deterministic()({"image": case.images, "label": case.label})


def raw(dataset: Dataset, kind: str) -> np.ndarray:
    return np.asarray(nib.load(dataset.folder(FIRST) / f"{FIRST}-{kind}.nii.gz").dataobj)


def test_channels_keep_the_stored_axes_and_normalise_the_brain_only(dataset: Dataset) -> None:
    rng = np.random.default_rng(0)
    for scan in ("t2f", "t1c", "t1n", "t2w"):
        volume = rng.integers(0, 500, SHAPE).astype(np.int16)
        volume[:4] = 0
        save_volume(dataset.folder(FIRST) / f"{FIRST}-{scan}.nii.gz", volume)
    image = load(dataset)["image"]
    for channel, scan in enumerate(("t2f", "t1c", "t1n", "t2w")):
        expected = raw(dataset, scan).astype(np.float64)
        brain = expected != 0
        expected[brain] = (expected[brain] - expected[brain].mean()) / expected[brain].std()
        np.testing.assert_allclose(image[channel].numpy(), expected, atol=1e-4)


def test_labels_become_tc_wt_et(dataset: Dataset) -> None:
    label = raw(dataset, "seg")
    target = load(dataset)["label"].numpy()
    np.testing.assert_array_equal(target[0], np.isin(label, [1, 3]))
    np.testing.assert_array_equal(target[1], label > 0)
    np.testing.assert_array_equal(target[2], label == 3)


def test_2021_label_is_rejected(dataset: Dataset) -> None:
    save_volume(dataset.folder(FIRST) / f"{FIRST}-seg.nii.gz", np.full(SHAPE, 4, np.uint8))
    with pytest.raises(RuntimeError) as error:
        load(dataset)
    assert "unexpected labels [4" in str(error.value.__cause__)


def test_prefetch_keeps_order_uses_threads_and_raises() -> None:
    names = list(prefetch(lambda i: (i, threading.current_thread().name), range(7), ahead=3))
    assert [i for i, _ in names] == list(range(7))
    assert threading.current_thread().name not in {name for _, name in names}
    assert list(prefetch(str, [1], ahead=3)) == ["1"]
    with pytest.raises(ZeroDivisionError):
        list(prefetch(lambda i: 1 / i, [2, 1, 0], ahead=2))
