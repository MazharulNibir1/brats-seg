import dataclasses
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import Dataset, save_volume

from brats_seg.config import AugmentationConfig, LoaderConfig, RunConfig, load_run_config
from brats_seg.data.dataset import Case, list_cases
from brats_seg.data.inspection import inspect_case
from brats_seg.data.loader import (
    BYTES_PER_VOXEL,
    CachedCases,
    TrainBatches,
    plan_memory,
    training_order,
)
from brats_seg.data.transforms import Sample, brain_box, load_cropped, random_gpu

ROI = 16
AUGMENTATION = AugmentationConfig(flip=0.5, scale=0.1, shift=0.1)
LIMITS = LoaderConfig(0.5, 8, 24, 18.0, 24.0)


@pytest.fixture
def config() -> RunConfig:
    return load_run_config(Path("configs"), debug=True)


@pytest.fixture
def cases(dataset: Dataset) -> list[Case]:
    return list_cases(dataset.root, dataset.folds)


def test_crop_follows_whole_volume_normalisation(cases: list[Case]) -> None:
    rng = np.random.default_rng(0)
    scan = np.zeros((40, 30, 24), np.int16)
    scan[3:38, 2:9, 4:21] = rng.integers(1, 500, (35, 7, 17))
    label = np.zeros(scan.shape, np.uint8)
    label[10:20, 3:8, 6:12] = 3
    for path in cases[0].images:
        save_volume(path, scan)
    save_volume(cases[0].label, label)

    image, cropped = load_cropped(cases[0], ROI)
    assert (image.dtype, cropped.dtype) == (torch.float16, torch.uint8)
    # 35 and 17 voxels of brain stay as they are; 7 are widened to 16 and held inside the volume.
    assert image.shape == (4, 35, 16, 17)
    brain = scan[scan != 0].astype(np.float64)
    expected = np.where(scan != 0, (scan - brain.mean()) / brain.std(), 0)[3:38, :16, 4:21]
    np.testing.assert_allclose(image[2].numpy(), expected, atol=2e-3)
    np.testing.assert_array_equal(cropped.numpy(), label[3:38, :16, 4:21])


def test_box_stays_inside_the_volume_or_fails() -> None:
    image = torch.zeros(4, 20, 20, 20)
    image[1, 18:, 9:11, 0] = 1
    assert brain_box(image, 10) == (slice(10, 20), slice(5, 15), slice(0, 10))
    with pytest.raises(ValueError, match="smaller than the 21 window"):
        brain_box(image, 21)


def test_crops_keep_labels_aligned(cases: list[Case]) -> None:
    samples = [load_cropped(case, ROI) for case in cases[:2]]
    for step in range(20):  # enough to meet every flip
        image, target, brain = random_gpu(samples, AUGMENTATION, ROI, 0, step)
        assert image.shape == (2, 4, ROI, ROI, ROI)
        assert target.shape == (2, 3, ROI, ROI, ROI)
        assert brain.shape == (2, 1, ROI, ROI, ROI)
        for scans, masks, inside in zip(image, target, brain, strict=True):
            # The fixture shows TC in t1n, WT in t2f and ET in t1c as the only bright voxels.
            for scan, mask in zip(scans[[2, 0, 1]], masks, strict=True):
                assert torch.equal(scan > 1, mask.bool())
            assert not inside.all()
            assert (scans[0][~inside[0]]).unique().numel() == 1  # background: only shifted


def test_augmentation_depends_only_on_seed_and_step(cases: list[Case]) -> None:
    torch.manual_seed(0)
    samples = [load_cropped(case, ROI) for case in cases[:2]]
    first = random_gpu(samples, AUGMENTATION, ROI, 0, 7)
    torch.rand(5), np.random.rand(5)
    again = random_gpu(samples, AUGMENTATION, ROI, 0, 7)
    assert all(torch.equal(a, b) for a, b in zip(first, again, strict=True))
    for seed, step in ((1, 7), (0, 8)):
        assert not torch.equal(first[0], random_gpu(samples, AUGMENTATION, ROI, seed, step)[0])


def test_order_covers_every_case_and_resumes_anywhere() -> None:
    order = list(islice(training_order(5, 0, 0), 23))
    assert all(Counter(order[i : i + 5]) == Counter(range(5)) for i in (0, 5, 10, 15))
    assert order[:5] != order[5:10]
    for position in (3, 5, 12):
        assert list(islice(training_order(5, 0, position), 23 - position)) == order[position:]
    assert list(islice(training_order(5, 1, 0), 23)) != order


def test_batches_resume_and_a_failed_load_raises(cases: list[Case], config: RunConfig) -> None:
    training = dataclasses.replace(config.training, batch_size=2)

    def load(case: Case) -> Sample:
        return torch.full((1,), cases.index(case)), torch.zeros(1)

    def run(first: int) -> list[tuple[int, list[int]]]:
        batches = TrainBatches(cases, load, training, config.loader, first, 9)
        assert len(batches) == 9
        return [(step, [int(image) for image, _ in batch]) for step, batch in batches]

    whole = run(0)
    assert [(step, len(batch)) for step, batch in whole] == [(step, 2) for step in range(9)]
    assert run(4) == whole[4:]

    def broken(case: Case) -> Sample:
        if case is cases[3]:
            raise OSError("bad file")
        return load(case)

    with pytest.raises(OSError, match="bad file"):
        list(TrainBatches(cases, broken, training, config.loader, 0, 9))
    with pytest.raises(OSError, match="bad file"):
        CachedCases(broken, cases, 4, 2)


def test_cache_reads_each_kept_case_once(cases: list[Case]) -> None:
    reads: Counter[str] = Counter()

    def load(case: Case) -> Sample:
        reads[case.name] += 1
        return torch.zeros(1), torch.zeros(1)

    cached = CachedCases(load, cases, 2, 2)
    for _ in range(3):
        for case in cases:
            cached(case)
    assert [reads[case.name] for case in cases] == [1, 1, 3, 3, 3]


def test_memory_plan_matches_what_is_kept(cases: list[Case]) -> None:
    boxes = {case.name: inspect_case(case.folder).brain_box or [] for case in cases}
    plan = plan_memory(cases, boxes, ROI, LIMITS)
    kept = [load_cropped(case, ROI) for case in cases[: plan.cached_cases]]
    actual = sum(tensor.nbytes for sample in kept for tensor in sample)
    assert plan.cached_cases == 2
    assert plan.cache_gib * 2**30 == pytest.approx(actual)


def test_memory_limits_on_the_real_dataset_size() -> None:
    cases = [Case(Path(f"BraTS-GLI-{i:05d}-000"), 1) for i in range(860)]
    boxes = {case.name: [138, 174, 136] for case in cases}  # 3.27 million voxels, the mean
    plan = plan_memory(cases, boxes, 128, LIMITS)
    assert plan.cache_gib == pytest.approx(430 * 138 * 174 * 136 * BYTES_PER_VOXEL / 2**30)
    assert 11 < plan.cache_gib < 13
    assert plan.total_gib < 22
    for change in ({"cache_rate": 0.8}, {"max_memory_gib": 16.0}, {"threads": 24}):
        with pytest.raises(ValueError, match="Lower loader.cache_rate"):
            plan_memory(cases, boxes, 128, dataclasses.replace(LIMITS, **change))
    del boxes[cases[5].name]
    with pytest.raises(ValueError, match="no measured brain box for 1 cases"):
        plan_memory(cases, boxes, 128, LIMITS)
