"""Patient-disjoint train, val and test cases, and the public file that records them."""

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from brats_seg.config import SplitConfig
from brats_seg.data.dataset import Case


@dataclass(frozen=True)
class Split:
    """Case names, sorted. `dropped` cases share a patient with a test case and are never used."""

    train: list[str]
    val: list[str]
    test: list[str]
    dropped: list[str]


def make_split(cases: list[Case], config: SplitConfig) -> Split:
    """The same cases and config always give the same split. Raises if any check fails."""
    test = [case for case in cases if case.fold == config.test_fold]
    test_patients = {case.patient for case in test}
    others = [case for case in cases if case.fold != config.test_fold]
    kept = [case for case in others if case.patient not in test_patients]
    patients = sorted({case.patient for case in kept})
    val_count = round(config.val_fraction * len(patients))
    val_patients = set(random.Random(config.seed).sample(patients, val_count))

    groups = {
        "train": [case for case in kept if case.patient not in val_patients],
        "val": [case for case in kept if case.patient in val_patients],
        "test": test,
    }
    counts = (len(test), len(others) - len(kept), len(kept))
    expected = (config.expected_test, config.expected_dropped, config.expected_train_and_val)
    if counts != expected:
        raise ValueError(f"test, dropped, train+val are {counts}, expected {expected}")
    if empty := [name for name, group in groups.items() if not group]:
        raise ValueError(f"no cases for {', '.join(empty)}")
    owners = [patient for group in groups.values() for patient in {case.patient for case in group}]
    if len(owners) != len(set(owners)):
        raise ValueError("a patient is in more than one of train, val and test")
    return Split(
        **{name: sorted(case.name for case in group) for name, group in groups.items()},
        dropped=sorted(case.name for case in others if case.patient in test_patients),
    )


def write_split(split: Split, path: Path) -> None:
    """Refuses to replace a different split, which earlier results may depend on."""
    if path.exists() and read_split(path) != split:
        raise ValueError(f"{path} holds a different split. Move it away to replace it.")
    path.write_text(json.dumps(asdict(split), indent=1) + "\n")


def read_split(path: Path) -> Split:
    return Split(**json.loads(path.read_text()))


def checked_split(cases: list[Case], config: SplitConfig, path: Path) -> Split:
    """The split file. Raises unless it still matches the data."""
    split = read_split(path)
    if split != make_split(cases, config):
        raise ValueError(f"{path} does not match the data and configs/data.yaml")
    return split


def cases_digest(groups: dict[str, list[str]]) -> str:
    """Identifies the case names of each group, in their order."""
    names = json.dumps({group: groups[group] for group in sorted(groups)})
    return hashlib.sha256(names.encode()).hexdigest()


def development_cases(
    cases: list[Case], config: SplitConfig, path: Path
) -> tuple[list[Case], list[Case]]:
    """Train and val cases only. Raises unless the split file still matches the data."""
    split = checked_split(cases, config, path)
    by_name = {case.name: case for case in cases}
    return [by_name[name] for name in split.train], [by_name[name] for name in split.val]
