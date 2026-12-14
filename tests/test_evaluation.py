import hashlib
import json
import zipfile
from pathlib import Path

import pytest
import torch
import yaml
from conftest import CASES, NO_ENHANCING, Dataset

from brats_seg import cli
from brats_seg.config import load_teacher_config
from brats_seg.engine import evaluation
from brats_seg.engine.inference import predict_logits
from brats_seg.models.teacher import fetch_verified, open_checkpoint

PUBLISHED = Path("configs/teacher.yaml")


class ReadsEachRegionFromItsScan(torch.nn.Module):
    """Perfect only if channels arrive as t2f, t1c, t1n: the fixture hides WT, ET and TC there."""

    def forward(self, scans: torch.Tensor) -> torch.Tensor:
        return scans[:, [2, 0, 1]] * 50 - 1


class Run:
    def __init__(self, dataset: Dataset, tmp_path: Path) -> None:
        release = tmp_path / "release"
        release.mkdir()
        dataset.folds.rename(release / "folds.json")
        with zipfile.ZipFile(release / "teacher.zip", "w") as archive:
            archive.writestr("run/model.pt", "weights")
            archive.writestr("__MACOSX/run/._model.pt", "junk")
        self.config = yaml.safe_load(PUBLISHED.read_text())
        self.config["files"] = {"release": release.as_uri()}
        for key, name in (("archive", "teacher.zip"), ("folds", "folds.json")):
            digest = hashlib.sha256((release / name).read_bytes()).hexdigest()
            self.config["files"] |= {key: name, f"{key}_sha256": digest}
        self.config["protocol"]["roi"] = 16
        self.config["check"] |= {"contrast_cases": 2, "target_dice": 1.0}
        self.data, self.out, self.path = dataset.root, tmp_path / "out", tmp_path / "config.yaml"
        self.results = self.out / "teacher_check" / "results.jsonl"

    def __call__(self, *extra: str) -> int:
        self.path.write_text(yaml.safe_dump(self.config))
        roots = ["--data-root", str(self.data), "--out-root", str(self.out)]
        return cli.main(["evaluate", "--config", str(self.path), *roots, *extra])

    def scored(self) -> list[str]:
        return [json.loads(line)["case"] for line in self.results.read_text().splitlines()[1:]]


@pytest.fixture
def run(dataset: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Run:
    monkeypatch.setattr(evaluation, "load_teacher", lambda _: ReadsEachRegionFromItsScan())
    monkeypatch.setattr(evaluation, "pick_device", lambda: torch.device("cpu"))
    return Run(dataset, tmp_path)


def test_full_run(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    assert run() == 0
    out = capsys.readouterr().out
    assert "VERDICT: PASS" in out
    assert "PARTIAL" not in out
    lines = [line.split() for line in out.splitlines()]
    assert ["fold", "0", "2/2", *["1.0000"] * 4] in lines
    assert ["-", "patient", "also", "in", "training", "folds", "1/1", *["1.0000"] * 4] in lines
    assert ["DIAGNOSTIC:", "training", "folds", "2/2", *["1.0000"] * 4] in lines
    # The other test case has no enhancing tumour, so that region has no score at all.
    assert ["-", "other", "patients", "1/1", "1.0000", "1.0000", "nan", "nan"] in lines
    scored = run.scored()
    assert len(scored) == len(set(scored)) == 4
    assert scored[:2] == [name for name, _, fold in CASES if fold == 0]
    record = json.loads(run.results.read_text().splitlines()[2])
    assert record["case"] == NO_ENHANCING
    assert record["dice"] == [1.0, 1.0, None]
    assert sorted(path.name for path in run.out.rglob("*") if path.is_file()) == [
        "folds.json",
        "results.jsonl",
        "teacher.zip",
    ]


def test_limit_is_not_a_verdict_and_counts_towards_the_full_run(
    run: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("--limit", "1") == 1
    out = capsys.readouterr().out
    assert "PARTIAL RUN, NOT A VERDICT" in out
    assert "\nVERDICT:" not in out
    assert len(run.scored()) == 2
    assert run() == 0
    assert "2 already done" in capsys.readouterr().out
    assert len(run.scored()) == 4


def test_resume_after_being_killed_mid_write(run: Run) -> None:
    assert run() == 0
    complete = run.results.read_text()
    run.results.write_text(complete[:-30])
    assert run() == 0
    assert run.results.read_text() == complete


def test_finished_run_reports_without_the_model(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    assert run() == 0
    monkeypatch.delattr(evaluation, "load_teacher")
    assert run() == 0


@pytest.mark.parametrize(
    ("section", "key", "value", "named"),
    [("protocol", "overlap", 0.6, "protocol"), ("files", "archive_sha256", "0" * 64, "files")],
)
def test_refuses_to_mix_settings_or_checkpoints(
    run: Run, section: str, key: str, value: object, named: str
) -> None:
    run("--limit", "1")
    before = run.results.read_text()
    run.config[section][key] = value
    with pytest.raises(ValueError, match=f"made with different {named}"):
        run()
    assert run.results.read_text() == before


@pytest.mark.parametrize("short", [{"free_disk_gib": 0.5}, {"memory_limit_gib": 4.0}])
def test_refuses_to_start_without_disk_or_memory(
    run: Run, monkeypatch: pytest.MonkeyPatch, short: dict[str, float]
) -> None:
    machine = {"free_disk_gib": 10.0, "memory_limit_gib": 24.0, "warnings": []} | short
    monkeypatch.setattr(cli, "describe_environment", lambda _: machine)
    assert run() == 2
    assert not run.results.exists()


def test_refuses_two_runs_at_once(run: Run) -> None:
    run("--limit", "1")
    first = evaluation.ResultLog(run.out / "other.jsonl", {})
    with pytest.raises(RuntimeError, match="another run"):
        evaluation.ResultLog(run.out / "other.jsonl", {})
    assert first.scores == {}


@pytest.mark.parametrize(
    ("mean", "expected"),
    [
        (0.8854, "PASS"),
        (0.8904, "PASS"),
        (0.8804, "PASS"),
        (0.8905, "EXPLAIN"),
        (0.8954, "EXPLAIN"),
        (0.8754, "EXPLAIN"),
        (0.8955, "STOP"),
        (0.8753, "STOP"),
        (float("nan"), "STOP"),
    ],
)
def test_verdict_thresholds(mean: float, expected: str) -> None:
    check = load_teacher_config(PUBLISHED).check
    assert evaluation.verdict(mean, check).startswith(expected)


def test_window_layout_and_bad_logits() -> None:
    protocol = load_teacher_config(PUBLISHED).protocol
    windows = []

    def model(batch: torch.Tensor) -> torch.Tensor:
        windows.extend(batch[:, 0, 0, 0, 0].tolist())
        return batch[:, :3]

    # Each voxel holds its own position, so the first voxel of a window shows where it starts.
    shape = (240, 240, 155)
    image = torch.arange(240 * 240 * 155, dtype=torch.float32).reshape(1, *shape).expand(4, *shape)
    torch.testing.assert_close(predict_logits(model, image, protocol), image[:3])
    starts = [(int(v) // (240 * 155), int(v) // 155 % 240, int(v) % 155) for v in windows]
    assert starts == [(x, y, z) for x in (0, 64, 112) for y in (0, 64, 112) for z in (0, 27)]
    with pytest.raises(ValueError, match="NaN"):
        predict_logits(lambda batch: batch[:, :3] * torch.nan, image[..., :128], protocol)


def test_wrong_download_is_refused(tmp_path: Path) -> None:
    (tmp_path / "source").write_bytes(b"tampered")
    target = tmp_path / "file"
    with pytest.raises(ValueError, match="expected"):
        fetch_verified((tmp_path / "source").as_uri(), "0" * 64, target)
    assert not target.exists()


def test_archive_needs_one_checkpoint(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "empty.zip", "w"):
        pass
    with pytest.raises(ValueError, match="expected one checkpoint"):
        open_checkpoint(tmp_path / "empty.zip")


def test_unknown_config_key_fails(tmp_path: Path) -> None:
    document = yaml.safe_load(PUBLISHED.read_text())
    document["protocol"]["tta"] = True
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(document))
    with pytest.raises(TypeError, match="tta"):
        load_teacher_config(tmp_path / "bad.yaml")
