"""The one test-set evaluation, on tiny synthetic cases with students trained for two steps."""

import csv
import dataclasses
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from scipy import stats

from brats_seg import cli
from brats_seg.config import RUN_FILES, load_run_config, load_teacher_config
from brats_seg.data import synthetic
from brats_seg.data.dataset import list_cases
from brats_seg.data.inspection import inspect_case
from brats_seg.data.splits import make_split, read_split, write_split
from brats_seg.engine import final, trainer
from brats_seg.engine.evaluation import open_teacher_check
from brats_seg.engine.inference import predict_in_brain_box, predict_logits
from brats_seg.engine.summary import ONE_SEED, SEEN, UNSEEN
from brats_seg.utils.jsonlog import lock

ROWS: list[synthetic.Row] = [
    ("BraTS-GLI-00001-000", "BraTS2021_00001", 0),  # the teacher trained on the other scan
    ("BraTS-GLI-00001-001", "BraTS2021_00002", 1),
    ("BraTS-GLI-00002-000", "BraTS2021_00003", 0),  # two test scans of one patient
    ("BraTS-GLI-00002-001", "BraTS2021_00004", 0),
    ("BraTS-GLI-00003-000", "BraTS2021_00005", 0),  # no enhancing tumour
    ("BraTS-GLI-00004-000", "BraTS2021_00006", 0),
    ("BraTS-GLI-00005-000", "BraTS2021_00007", 1),
    ("BraTS-GLI-00006-000", "BraTS2021_00008", 2),
    ("BraTS-GLI-00007-000", "BraTS2021_00009", 3),
]
TEST = [name for name, _, fold in ROWS if fold == 0]
NO_ENHANCING = "BraTS-GLI-00003-000"
CPU = torch.device("cpu")


class ReadsEachRegionFromItsScan(torch.nn.Module):
    """A perfect stand-in teacher on the synthetic cases."""

    def forward(self, scans: torch.Tensor) -> torch.Tensor:
        return scans[:, [2, 0, 1]] * 50 - 1


def perfect_dice(name: str) -> list[float | None]:
    return [1.0, 1.0, None if name == NO_ENHANCING else 1.0]


def write_configs(folder: Path, folds_sha256: str) -> None:
    """The project configs with the debug values written in, as files the command reads."""
    debug = yaml.safe_load(Path("configs/debug.yaml").read_text())
    debug["split"] |= {"expected_test": 5, "expected_dropped": 1, "expected_train_and_val": 3}
    folder.mkdir()
    for name in (*RUN_FILES, "final.yaml", "teacher.yaml"):
        document = yaml.safe_load(Path("configs", name).read_text())
        for section in document.keys() & debug.keys():
            document[section] |= debug[section]
        (folder / name).write_text(yaml.safe_dump(document))
    teacher = yaml.safe_load((folder / "teacher.yaml").read_text())
    teacher["files"]["folds_sha256"] = folds_sha256
    teacher["protocol"]["roi"] = 16
    (folder / "teacher.yaml").write_text(yaml.safe_dump(teacher))


@dataclasses.dataclass(frozen=True)
class Template:
    """Data, configs and outputs with finished runs for seeds 0 and 1 and the teacher check."""

    data: Path
    configs: Path
    out: Path


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    root = tmp_path_factory.mktemp("template").resolve()
    data, configs, out = root / "data", root / "configs", root / "out"
    for name, _, _ in ROWS:
        synthetic.write_case(data / name, enhancing=name != NO_ENHANCING)
    synthetic.write_workbook(
        data / "mapping.xlsx", [("BraTS2021", "BraTS2023")] + [(old, new) for new, old, _ in ROWS]
    )
    out.mkdir()
    folds = out / "brats21_folds.json"
    synthetic.write_folds(folds, [(old, fold) for _, old, fold in ROWS])
    write_configs(configs, hashlib.sha256(folds.read_bytes()).hexdigest())

    config = load_run_config(configs)
    teacher = load_teacher_config(configs / "teacher.yaml")
    cases = list_cases(data, folds)
    split = make_split(cases, config.split)
    write_split(split, configs / "splits.json")
    by_name = {case.name: case for case in cases}
    train, val = ([by_name[n] for n in names] for names in (split.train, split.val))
    boxes = {case.name: inspect_case(case.folder).brain_box or [] for case in train}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trainer, "pick_device", lambda: CPU)
        for seed in (0, 1):
            run = dataclasses.replace(
                config, training=dataclasses.replace(config.training, seed=seed)
            )
            for arm in final.ARMS:
                trainer.run_training(run, teacher.files, arm, "full", train, val, boxes, out)
    log = open_teacher_check(teacher, data, out, CPU)
    for name in TEST:
        log.add(name, {"dice": perfect_dice(name), "soft_dice": perfect_dice(name)})
    log.close()
    return Template(data, configs, out)


class Run:
    def __init__(self, template: Template, tmp_path: Path, seeds: int) -> None:
        self.data = template.data
        self.configs, self.out = tmp_path / "configs", tmp_path / "out"
        shutil.copytree(template.configs, self.configs)
        shutil.copytree(template.out, self.out)
        for seed in range(seeds, 2):
            shutil.rmtree(self.out / "runs" / f"seed{seed}")
        self.folder = self.out / "final"

    def __call__(self, *extra: str) -> int:
        roots = ["--data-root", str(self.data), "--out-root", str(self.out)]
        config = ["--config", str(self.configs / "teacher.yaml")]
        return cli.main(["evaluate", "--final", *config, *roots, *extra])

    def scored(self) -> list[str]:
        lines = (self.folder / "results.jsonl").read_text().splitlines()[1:]
        return [json.loads(line)["case"] for line in lines]

    def results(self) -> dict[str, Any]:
        return json.loads((self.folder / "results.json").read_text())

    def rows(self) -> list[dict[str, str]]:
        with (self.folder / "per_case.csv").open() as file:
            return list(csv.DictReader(file))

    def run_folder(self, seed: int, arm: str) -> Path:
        return self.out / "runs" / f"seed{seed}" / arm


@pytest.fixture
def run(template: Template, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Run:
    monkeypatch.setattr(final, "pick_device", lambda: CPU)
    monkeypatch.setattr(final, "build_teacher", lambda *_: ReadsEachRegionFromItsScan())
    return Run(template, tmp_path, seeds=1)


def independent_differences(rows: list[dict[str, str]], seeds: list[str]) -> np.ndarray:
    """Distilled minus baseline mean Dice per case, averaged over seeds, from the CSV alone."""
    by_case: dict[str, list[float]] = {}
    for row in rows:
        if row["model"] != "teacher":
            sign = 1 if row["model"] == "distill" else -1
            by_case.setdefault(row["case"], []).append(sign * float(row["dice"]))
    return np.array([sum(by_case[name]) / (3 * len(seeds)) for name in TEST])


def test_full_run_with_one_seed(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    assert run() == 0
    assert run.scored() == TEST
    results, rows = run.results(), run.rows()
    assert len(rows) == len(TEST) * 3 * 3
    assert (results["cases"], results["patients"], results["patients_with_several_scans"]) == (
        5,
        4,
        1,
    )
    assert results["groups"] == {SEEN: 1, UNSEEN: 4}
    assert (results["seeds"], results["gpus"], results["note"]) == ([0], ["cpu"], ONE_SEED)
    assert set(results["models"]) == {"teacher", "baseline/0", "distill/0"}
    assert results["parameters"]["baseline/0"] == results["parameters"]["distill/0"]
    for key in ("baseline", "distill"):
        best = run.run_folder(0, key) / "best.ckpt"
        digest = hashlib.sha256(best.read_bytes()).hexdigest()
        assert results["settings"]["students_sha256"][f"{key}/0"] == digest

    # The perfect teacher: an absent region predicted absent scores Dice 1 and HD95 0.
    teacher = [row for row in rows if row["model"] == "teacher"]
    assert {(row["dice"], row["hd95"]) for row in teacher} == {("1.0", "0.0")}
    absent = [row for row in teacher if row["target_empty"] == "True"]
    assert [(row["case"], row["region"]) for row in absent] == [(NO_ENHANCING, "ET")]
    assert results["models"]["teacher"]["all"]["ET"]["absent"] == 1
    assert results["teacher_reproduction"]["difference"] == 0

    differences = independent_differences(rows, ["0"])
    primary = results["distilled_minus_baseline"]["primary"]
    assert primary["mean_difference"] == pytest.approx(differences.mean())
    if differences.any():
        assert primary["p_value"] == pytest.approx(stats.wilcoxon(differences).pvalue)
    secondary = results["distilled_minus_baseline"]["secondary"]
    assert len(secondary) == 6
    assert all(result["p_holm"] >= result["p_value"] for result in secondary.values())
    table = (run.folder / "results.md").read_text()
    assert "**Primary: mean Dice**" in table and ONE_SEED in table
    assert table in capsys.readouterr().out


def test_several_seeds_are_averaged_per_case_first(
    template: Template, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(final, "pick_device", lambda: CPU)
    monkeypatch.setattr(final, "build_teacher", lambda *_: ReadsEachRegionFromItsScan())
    run = Run(template, tmp_path, seeds=2)
    assert run() == 0
    results, rows = run.results(), run.rows()
    assert len(rows) == len(TEST) * 5 * 3
    assert (results["seeds"], results["note"]) == ([0, 1], None)
    tests = results["distilled_minus_baseline"]
    averaged = independent_differences(rows, ["0", "1"])
    assert tests["primary"]["mean_difference"] == pytest.approx(averaged.mean())
    for seed in ("0", "1"):
        one = independent_differences([r for r in rows if r["seed"] in ("", seed)], [seed])
        assert tests["per_seed"][seed]["mean_difference"] == pytest.approx(one.mean())
    assert "Seed 1: mean Dice" in (run.folder / "results.md").read_text()


def test_quick_run_resumes_and_scores_each_case_once(
    run: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("--limit", "2") == 1
    assert "PARTIAL RUN" in capsys.readouterr().out
    assert run.scored() == TEST[:2]
    assert not (run.folder / "results.json").exists()
    results = run.folder / "results.jsonl"
    results.write_text(results.read_text()[:-20])  # killed while writing the second case
    assert run() == 0
    assert "5 to score, 1 already done" in capsys.readouterr().out
    assert run.scored() == TEST


def test_refuses_to_mix_checkpoints(run: Run) -> None:
    assert run("--limit", "1") == 1
    before = (run.folder / "results.jsonl").read_text()
    best = run.run_folder(0, "baseline") / "best.ckpt"
    checkpoint = torch.load(best, weights_only=True)
    for value in checkpoint["state_dict"].values():
        value.add_(1)
    torch.save(checkpoint, best)
    with pytest.raises(ValueError, match="made with different students_sha256"):
        run()
    assert (run.folder / "results.jsonl").read_text() == before


def _unfinish(run: Run) -> None:
    last = run.run_folder(0, "distill") / "last.ckpt"
    checkpoint = torch.load(last, weights_only=True)
    checkpoint["global_step"] = 1
    torch.save(checkpoint, last)


def _other_best(run: Run) -> None:
    best = run.run_folder(0, "baseline") / "best.ckpt"
    checkpoint = torch.load(best, weights_only=True)
    checkpoint["settings"]["training"]["steps"] = 99
    torch.save(checkpoint, best)


def _remove(path: str) -> Any:
    return lambda run: shutil.rmtree(run.out / path)


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        (_unfinish, ValueError, "unfinished: step 1 of 2"),
        (_remove("runs/seed0/distill"), ValueError, "unfinished: step 0"),
        (_remove("runs"), ValueError, "no finished runs"),
        (_other_best, ValueError, "made with other settings"),
        (_remove("teacher_check"), ValueError, "no teacher check results"),
        (
            lambda run: (run.configs / "splits.json").write_text(
                json.dumps(dataclasses.asdict(read_split(run.configs / "splits.json"))).replace(
                    "BraTS-GLI-00005", "BraTS-GLI-0000X"
                )
            ),
            ValueError,
            "does not match",
        ),
    ],
)
def test_refuses_to_start(run: Run, change: Any, error: type[Exception], message: str) -> None:
    change(run)
    with pytest.raises(error, match=message):
        run()
    assert not run.folder.exists()


def test_refuses_to_run_beside_training(run: Run) -> None:
    with (run.out / "train.lock").open("w") as held:
        lock(held)
        with pytest.raises(RuntimeError, match="another run"):
            run()
    assert not run.folder.exists()


def test_stops_if_the_teacher_no_longer_matches_its_check(
    run: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    path = run.out / "teacher_check" / "results.jsonl"
    header, *records = path.read_text().splitlines()
    changed = [json.loads(line) | {"dice": [0.9, 0.9, 0.9]} for line in records[:1]]
    path.write_text("\n".join([header, *map(json.dumps, changed), *records[1:]]) + "\n")
    assert run() == 1
    assert "STOP: the teacher no longer matches" in capsys.readouterr().out
    assert not (run.folder / "results.json").exists()


class Recorder(torch.nn.Module):
    """Records what each window looked like on arrival."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv3d(4, 3, 1)
        self.calls: list[dict[str, Any]] = []

    def forward(self, scans: torch.Tensor) -> torch.Tensor:
        logits = self.conv(scans)
        self.calls.append(
            {
                "shape": tuple(scans.shape),
                "dtype": logits.dtype,
                "fp16_values": torch.equal(scans, scans.half().float()),
            }
        )
        return logits


def test_protocols_go_to_the_right_models() -> None:
    config = load_run_config(Path("configs"), debug=True)
    teacher_config = load_teacher_config(Path("configs/teacher.yaml"))
    teacher_config = dataclasses.replace(
        teacher_config, protocol=dataclasses.replace(teacher_config.protocol, roi=16)
    )
    image = torch.zeros(4, 40, 40, 40)
    image[:, 10:22, 12:24, 5:17] = torch.rand(4, 12, 12, 12) + 0.1  # a 16^3 box once widened

    student = Recorder()
    mask = final.student_segmenter(student, config)(image)
    assert [call["shape"] for call in student.calls] == [(1, 4, 16, 16, 16)]
    assert student.calls[0]["dtype"] == torch.bfloat16 and student.calls[0]["fp16_values"]
    outside = torch.ones_like(mask)
    outside[:, 8:24, 10:26, 3:19] = False
    assert not mask[outside].any()
    with torch.autocast("cpu", torch.bfloat16):
        expected = predict_in_brain_box(
            lambda x: student(x.half().float()).float(), image, config.protocol
        )
    torch.testing.assert_close(mask, expected.sigmoid() >= 0.5)

    teacher = Recorder()
    mask = final.teacher_segmenter(teacher, teacher_config)(image)
    # The whole 40^3 volume, 4 windows per axis, in unrounded fp32.
    assert sum(call["shape"][0] for call in teacher.calls) == 4**3
    assert {call["dtype"] for call in teacher.calls} == {torch.float32}
    assert not all(call["fp16_values"] for call in teacher.calls)
    expected = predict_logits(teacher, image, teacher_config.protocol)
    torch.testing.assert_close(mask, expected.sigmoid() >= 0.5)

    other = dataclasses.replace(config.training, precision="32-true")
    with pytest.raises(ValueError, match="not supported"):
        final.student_segmenter(student, dataclasses.replace(config, training=other))
