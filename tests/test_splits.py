import dataclasses
import hashlib
import json
import random
import shutil
from pathlib import Path

import pytest
import yaml
from conftest import CASES, Dataset

from brats_seg import cli
from brats_seg.config import SplitConfig, load_run_config
from brats_seg.data.dataset import Case, list_cases
from brats_seg.data.splits import (
    cases_digest,
    development_cases,
    make_split,
    read_split,
    write_split,
)

CONFIG = SplitConfig(0, 0.34, 0, 2, 1, 2)
TEST = [name for name, _, fold in CASES if fold == 0]


def published_size() -> list[Case]:
    """1251 cases of 1133 patients: 44 pairs across fold 0, 74 pairs outside it (design)."""
    names = [(f"BraTS-GLI-{i:05d}", 0) for i in range(251)]
    names += [(f"BraTS-GLI-{i:05d}", 1 + i % 4) for i in range(251, 1133)]
    cases = [Case(Path(f"{patient}-000"), fold) for patient, fold in names]
    cases += [Case(Path(f"BraTS-GLI-{i:05d}-001"), 2) for i in (*range(44), *range(300, 374))]
    return cases


def test_published_counts_and_patient_disjointness() -> None:
    config = load_run_config(Path("configs")).split
    cases = published_size()
    assert len(cases) == 1251
    split = make_split(cases, config)
    assert (len(split.test), len(split.dropped)) == (251, 44)
    assert len(split.train) + len(split.val) == 956
    assert 80 <= len(split.val) <= 115  # 88 patients, some with two scans
    patients = [
        {name.rsplit("-", 1)[0] for name in group} for group in (split.train, split.val, split.test)
    ]
    assert sum(map(len, patients)) == len(set.union(*patients)) == 1133
    assert {name.rsplit("-", 1)[0] for name in split.dropped} <= patients[2]
    random.Random(1).shuffle(cases)
    assert make_split(cases, config) == split


def test_small_split_and_changed_counts(dataset: Dataset) -> None:
    cases = list_cases(dataset.root, dataset.folds)
    split = make_split(cases, CONFIG)
    assert split.test == TEST
    assert split.dropped == ["BraTS-GLI-00001-001"]
    assert len(split.train) == len(split.val) == 1
    with pytest.raises(ValueError, match="expected"):
        make_split(cases, dataclasses.replace(CONFIG, expected_dropped=0))
    with pytest.raises(ValueError, match="no cases for val"):
        make_split(cases, dataclasses.replace(CONFIG, val_fraction=0.0))


def test_training_needs_a_matching_file(dataset: Dataset, tmp_path: Path) -> None:
    cases = list_cases(dataset.root, dataset.folds)
    path = tmp_path / "splits.json"
    split = make_split(cases, CONFIG)
    write_split(split, path)
    write_split(split, path)
    train, val = development_cases(cases, CONFIG, path)
    assert [case.name for case in train] == split.train
    assert [case.name for case in val] == split.val

    leaked = dataclasses.replace(split, train=[*split.train, TEST[0]], test=TEST[1:])
    with pytest.raises(ValueError, match="different split"):
        write_split(leaked, path)
    path.write_text(json.dumps(dataclasses.asdict(leaked)))
    with pytest.raises(ValueError, match="does not match"):
        development_cases(cases, CONFIG, path)


def test_command_writes_names_only(
    dataset: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs = shutil.copytree("configs", tmp_path / "configs")
    (configs / "splits.json").unlink(missing_ok=True)
    data = yaml.safe_load((configs / "data.yaml").read_text())
    data["split"] = dataclasses.asdict(CONFIG)
    (configs / "data.yaml").write_text(yaml.safe_dump(data))
    monkeypatch.setattr("brats_seg.models.teacher.fetch_folds", lambda *_: dataset.folds)
    roots = ["--data-root", str(dataset.root), "--out-root", str(tmp_path / "out")]
    assert cli.main(["split", "--config-dir", str(configs), *roots]) == 0
    text = (configs / "splits.json").read_text()
    assert str(tmp_path) not in text
    assert "/" not in text
    assert read_split(configs / "splits.json").test == TEST


def test_run_config_rejects_bad_values(tmp_path: Path) -> None:
    configs = shutil.copytree("configs", tmp_path / "configs")
    assert load_run_config(configs, debug=True).distillation.teacher == "tiny"
    base = (configs / "base.yaml").read_text()
    (configs / "base.yaml").write_text(base.replace("1.0e-3", "1e-3"))
    with pytest.raises(TypeError, match="training.learning_rate has the wrong type: '1e-3'"):
        load_run_config(configs)
    (configs / "base.yaml").write_text(base + "split: {}\n")
    with pytest.raises(ValueError, match="repeats"):
        load_run_config(configs)


def test_cases_digest_is_the_one_stored_in_existing_checkpoints() -> None:
    groups = {"val": ["c"], "train": ["b", "a"]}
    names = json.dumps({"train": ["b", "a"], "val": ["c"]})
    assert cases_digest(groups) == hashlib.sha256(names.encode()).hexdigest()
