import dataclasses
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from brats_seg import cli
from brats_seg.config import RunConfig, load_run_config, load_teacher_config
from brats_seg.data.dataset import list_cases
from brats_seg.data.inspection import inspect_case
from brats_seg.data.splits import make_split
from brats_seg.data.synthetic import write_debug_data
from brats_seg.engine import trainer
from brats_seg.engine.checkpoint import find_resume_point

FILES = load_teacher_config(Path("configs/teacher.yaml")).files
STEPS = 6


class Killed(Exception):
    pass


@pytest.fixture(autouse=True)
def cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trainer, "pick_device", lambda: torch.device("cpu"))


class Runs:
    """Six steps on tiny data, validating every 2 steps and saving at every step."""

    def __init__(self, tmp_path: Path) -> None:
        config = load_run_config(Path("configs"), debug=True)
        training = dataclasses.replace(
            config.training, steps=STEPS, batch_size=2, validate_every=2, warmup_steps=2
        )
        self.config = dataclasses.replace(config, training=training)
        write_debug_data(tmp_path / "data", tmp_path / "folds.json")
        self.cases = list_cases(tmp_path / "data", tmp_path / "folds.json")
        split = make_split(self.cases, config.split)
        self.train = [case for case in self.cases if case.name in split.train]
        self.val = [case for case in self.cases if case.name in split.val]
        self.unused = [c for c in self.cases if c.name in (*split.test, *split.dropped)]
        self.root = tmp_path

    def __call__(
        self, name: str, arm: Any = "baseline", mode: Any = "full", config: RunConfig | None = None
    ) -> Path:
        config = config or self.config
        boxes = {case.name: inspect_case(case.folder).brain_box or [] for case in self.train}
        out = self.root / name
        out.mkdir(exist_ok=True)
        trainer.run_training(config, FILES, arm, mode, self.train, self.val, boxes, out)
        return out / ("pilot" if mode == "pilot" else "runs") / "seed0" / arm


@pytest.fixture
def runs(tmp_path: Path) -> Runs:
    return Runs(tmp_path)


def read(folder: Path, name: str = "last.ckpt") -> dict[str, Any]:
    return torch.load(folder / name, weights_only=True)


def metrics(folder: Path) -> list[dict[str, float]]:
    lines = (folder / "metrics.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines[1:]]


def assert_same_state(left: dict[str, Any], right: dict[str, Any]) -> None:
    assert left["global_step"] == right["global_step"]
    assert left["state_dict"].keys() == right["state_dict"].keys()
    for name, value in left["state_dict"].items():
        assert torch.equal(value, right["state_dict"][name]), name


@pytest.mark.parametrize("arm", ["baseline", "distill"])
def test_debug_command(arm: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATA_ROOT", raising=False)
    command = ["train", "--arm", arm, "--debug", "--out-root", str(tmp_path)]
    assert cli.main(command) == 0
    assert cli.main(command) == 0  # starts again instead of resuming
    folder = tmp_path / "debug" / "runs" / "seed0" / arm
    records = metrics(folder)
    assert [record["step"] for record in records] == [1, 1, 2, 2]
    assert ("loss/distillation" in records[0]) == (arm == "distill")
    files = {path.name.split(".")[0] for path in folder.rglob("*") if path.is_file()}
    assert files == {"last", "best", "metrics", "events", "hparams"}  # no logits are written


def test_needs_a_data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATA_ROOT", raising=False)
    assert cli.main(["train", "--arm", "baseline", "--out-root", str(tmp_path)]) == 2


def test_arms_share_weights_crops_and_augmentation(
    runs: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, list[torch.Tensor]] = {}
    original = trainer.StudentTraining.training_step

    def spy(self: Any, batch: Any, index: int) -> torch.Tensor:
        arm = "distill" if self._teacher else "baseline"
        if index == 0:
            seen[f"{arm} weights"] = [p.detach().clone() for p in self.student.parameters()]
        config = self._config
        crops = trainer.random_gpu(batch[1], config.augmentation, config.protocol.roi, 0, batch[0])
        seen.setdefault(f"{arm} crops", []).extend(crops)
        return original(self, batch, index)

    monkeypatch.setattr(trainer.StudentTraining, "training_step", spy)
    runs("out", "baseline")
    runs("out", "distill")
    for kind in ("weights", "crops"):
        pairs = list(zip(seen[f"baseline {kind}"], seen[f"distill {kind}"], strict=True))
        assert len(pairs) >= STEPS
        assert all(torch.equal(a, b) for a, b in pairs)


def test_alpha_zero_is_the_baseline(runs: Runs) -> None:
    distillation = dataclasses.replace(runs.config.distillation, alpha=0.0)
    config = dataclasses.replace(runs.config, distillation=distillation)
    baseline, zero = runs("out"), runs("out", "distill", config=config)
    assert_same_state(read(baseline), read(zero))
    distilled = read(runs("other", "distill"))["state_dict"]
    assert any(not torch.equal(v, distilled[k]) for k, v in read(baseline)["state_dict"].items())


def kill_at_step(step: int) -> tuple[str, Callable[..., Any]]:
    original = trainer.random_gpu

    def killer(samples: Any, config: Any, size: int, seed: int, number: int) -> Any:
        if number == step:
            raise Killed
        return original(samples, config, size, seed, number)

    return "random_gpu", killer


def kill_in_validation(which: int) -> tuple[str, Callable[..., Any]]:
    original, calls = trainer.predict_logits, iter(range(100))

    def killer(*args: Any) -> torch.Tensor:
        if next(calls) == which:
            raise Killed
        return original(*args)

    return "predict_logits", killer


@pytest.mark.parametrize(
    "kill",
    [
        *(lambda s=s: kill_at_step(s) for s in range(STEPS)),
        lambda: kill_in_validation(1),
        lambda: kill_in_validation(2),  # the final validation, after the last step
    ],
    ids=[*(f"step {s}" for s in range(STEPS)), "validation", "final validation"],
)
def test_resumed_run_matches_uninterrupted(
    runs: Runs, kill: Callable[[], tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    whole = runs("whole", "distill")
    with monkeypatch.context() as patch:
        patch.setattr(trainer, *kill())
        with pytest.raises(Killed):
            runs("stopped", "distill")
    resumed = runs("stopped", "distill")
    for name in ("last.ckpt", "best.ckpt"):
        assert_same_state(read(whole, name), read(resumed, name))
    moments = [read(folder)["optimizer_states"][0]["state"] for folder in (whole, resumed)]
    for key, state in moments[0].items():
        assert all(torch.equal(value, moments[1][key][name]) for name, value in state.items())
    assert metrics(resumed) == metrics(whole)


def test_resume_between_rare_checkpoints_drops_repeated_metrics(
    runs: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = dataclasses.replace(runs.config.training, checkpoint_every=3, validate_every=6)
    config = dataclasses.replace(runs.config, training=training)
    whole = runs("whole", config=config)
    with monkeypatch.context() as patch:
        patch.setattr(trainer, *kill_at_step(5))
        with pytest.raises(Killed):
            runs("stopped", config=config)
    assert len(metrics(runs.root / "stopped/runs/seed0/baseline")) == 5
    resumed = runs("stopped", config=config)
    assert_same_state(read(whole), read(resumed))
    assert metrics(resumed) == metrics(whole)


def test_finished_run_is_left_alone_and_changed_settings_are_refused(
    runs: Runs, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = runs("out")
    before = (folder / "last.ckpt").read_bytes()
    runs("out")
    assert "already finished" in capsys.readouterr().out
    assert (folder / "last.ckpt").read_bytes() == before
    student = dataclasses.replace(runs.config.student, width=16)
    with pytest.raises(ValueError, match="different student"):
        runs("out", config=dataclasses.replace(runs.config, student=student))
    loader = dataclasses.replace(runs.config.loader, cache_rate=0.0)
    runs("out", config=dataclasses.replace(runs.config, loader=loader))  # memory use may change


@pytest.mark.parametrize("arm", ["baseline", "distill"])
def test_pilot_reports_and_is_never_resumed(
    runs: Runs, arm: str, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = runs("out", arm, "pilot")
    assert "PILOT RESULT (not a trained model" in capsys.readouterr().out
    report = json.loads((folder / "pilot.json").read_text())
    assert report["steps_timed"] == 2
    for name in ("steps_per_second", "peak_ram_gib", "projected_full_run_hours", "checkpoints_mb"):
        assert report[name] > 0
    assert 0 <= report["data_wait_fraction"] < 1
    assert ("distillation_to_segmentation_last_1_steps" in report) == (arm == "distill")
    assert read(folder)["global_step"] == 3

    runs("out", arm, "pilot")  # starts again
    real = folder.parents[2] / "runs" / "seed0" / arm
    assert not real.exists()
    real.mkdir(parents=True)
    shutil.copy(folder / "last.ckpt", real)
    with pytest.raises(ValueError, match="different mode"):
        runs("out", arm)
    shutil.copy(folder / "metrics.jsonl", real)
    with pytest.raises(ValueError, match="different mode"):
        runs("out", arm)


def test_test_cases_are_never_read(runs: Runs) -> None:
    assert len(runs.unused) == 2
    for case in runs.unused:
        for path in (*case.images, case.label):
            path.write_bytes(b"unreadable")
    runs("out", "distill")


def test_unreadable_train_case_stops_the_run(runs: Runs) -> None:
    boxes = {case.name: [18, 16, 15] for case in runs.train}
    runs.train[-1].images[2].write_bytes(b"unreadable")
    with pytest.raises(RuntimeError, match="transform"):
        trainer.run_training(
            runs.config, FILES, "baseline", "full", runs.train, runs.val, boxes, runs.root
        )


def test_teacher_is_frozen_and_not_saved(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> None:
    built = []

    def build(*args: Any) -> torch.nn.Module:
        built.append(original(*args))
        return built[0]

    original = trainer.build_teacher
    monkeypatch.setattr(trainer, "build_teacher", build)
    folder = runs("out", "distill")
    assert not built[0].training
    assert all(not p.requires_grad and p.grad is None for p in built[0].parameters())
    checkpoint = read(folder)
    assert all(name.startswith("student.") for name in checkpoint["state_dict"])


def test_out_of_memory_names_the_fallback(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(*_: Any) -> None:
        raise torch.cuda.OutOfMemoryError

    monkeypatch.setattr(trainer, "segmentation_loss", full)
    with pytest.raises(RuntimeError, match="BATCH 2 DOES NOT FIT.*steps 45000.*BOTH arms"):
        runs("out", mode="pilot")


def test_only_one_run_at_a_time(runs: Runs) -> None:
    (runs.root / "out").mkdir()
    with (runs.root / "out" / "train.lock").open("w") as held:
        trainer.lock(held)
        with pytest.raises(RuntimeError, match="another run"):
            runs("out")


def test_learning_rate_schedule() -> None:
    def factor(step: int) -> float:
        return trainer.learning_rate_factor(step, 500, 22500)

    assert factor(0) == pytest.approx(1 / 500)
    assert factor(499) == factor(500) == 1
    assert factor(11500) == pytest.approx(0.5)
    assert factor(22500) == pytest.approx(0)


def test_no_checkpoint_means_start(tmp_path: Path) -> None:
    assert find_resume_point(tmp_path, {}) == (None, 0)
