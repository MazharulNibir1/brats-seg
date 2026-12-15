"""Train one student. The two arms differ only in whether there is a teacher."""

import math
import shutil
import time
import warnings
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

import torch
from pytorch_lightning import Callback, LightningModule, Trainer
from pytorch_lightning.loggers import Logger, TensorBoardLogger

from brats_seg.config import RunConfig, TeacherFiles, TrainingConfig
from brats_seg.data.dataset import Case
from brats_seg.data.inspection import REGIONS
from brats_seg.data.loader import CachedCases, TrainBatches, ValidationCases, plan_memory
from brats_seg.data.splits import cases_digest
from brats_seg.data.transforms import Sample, load_cropped, random_gpu, region_masks
from brats_seg.engine.checkpoint import BEST, LAST, VAL_DICE, Checkpoints, find_resume_point
from brats_seg.engine.inference import pick_device, predict_logits, report_device
from brats_seg.engine.pilot import report_pilot
from brats_seg.engine.tracking import (
    DISTILLATION,
    LOSS,
    SEGMENTATION,
    MetricsLogger,
    Progress,
)
from brats_seg.losses.distillation import bernoulli_kl
from brats_seg.losses.segmentation import segmentation_loss
from brats_seg.metrics.brats import average_dice, region_dice, strict_dice
from brats_seg.models.registry import build_teacher
from brats_seg.models.student import build_student
from brats_seg.utils.efficiency import count_parameters
from brats_seg.utils.jsonlog import JsonLog, lock

type Network = Callable[[torch.Tensor], torch.Tensor]
type Arm = Literal["baseline", "distill"]
type Mode = Literal["full", "pilot", "debug"]


def learning_rate_factor(step: int, warmup: int, steps: int) -> float:
    """Linear warm-up, then half a cosine down to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup)))


class StudentTraining(LightningModule):
    """`teacher` is None in the baseline arm. A teacher adds only the distillation term."""

    def __init__(self, config: RunConfig, student: torch.nn.Module, teacher: Network | None):
        super().__init__()
        self._config = config
        self.student = student
        # Pass a function, not a module: a module would join the checkpoints and leave eval mode.
        self._teacher = teacher
        self._scores: list[tuple[torch.Tensor, torch.Tensor]] = []

    def training_step(self, batch: tuple[int, list[Sample]], _: int) -> torch.Tensor:
        step, samples = batch
        seed, size = self._config.training.seed, self._config.protocol.roi
        image, target, brain = random_gpu(samples, self._config.augmentation, size, seed, step)
        logits = self.student(image).float()
        loss = segmentation_loss(logits, target)
        logged = {SEGMENTATION: loss}
        if self._teacher:
            with torch.no_grad():
                teacher_logits = self._teacher(image).float()
            settings = self._config.distillation
            kl = bernoulli_kl(logits, teacher_logits, brain, settings.temperature)
            distillation = settings.alpha * settings.temperature**2 * kl
            logged[DISTILLATION] = distillation
            loss = loss + distillation
        if not loss.isfinite():
            raise ValueError(f"the loss is not finite at step {step}: {logged}")
        self.log_dict({LOSS: loss, **logged, "step": float(step + 1)})
        return loss

    def validation_step(self, sample: Sample, _: int) -> None:
        image, label = sample
        protocol = self._config.protocol
        logits = predict_logits(lambda x: self.student(x).float(), image.float(), protocol)
        prediction, target = logits.sigmoid() >= protocol.threshold, region_masks(label)
        self._scores.append((strict_dice(prediction, target), region_dice(prediction, target)))

    def on_validation_epoch_end(self) -> None:
        strict, present = (torch.stack(scores) for scores in zip(*self._scores, strict=True))
        self._scores.clear()
        *regions, mean = average_dice(strict)
        self.log_dict(
            {f"val/dice_{name}": dice for name, dice in zip(REGIONS, regions, strict=True)}
            | {
                VAL_DICE: mean,
                "val/dice_mean_without_empty": average_dice(present)[-1],
                "step": float(self.global_step),
            }
        )

    def configure_optimizers(self) -> Any:
        training = self._config.training
        optimizer = torch.optim.AdamW(
            self.student.parameters(),
            lr=training.learning_rate,
            weight_decay=training.weight_decay,
        )
        factor = partial(learning_rate_factor, warmup=training.warmup_steps, steps=training.steps)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def run_settings(
    config: RunConfig,
    files: TeacherFiles,
    arm: Arm,
    mode: Mode,
    cases: dict[str, list[Case]],
    device: torch.device,
) -> dict[str, Any]:
    """Everything that shapes the result. A run only resumes if all of it is unchanged."""
    return {
        "mode": mode,
        "arm": arm,
        "cases_sha256": cases_digest(
            {group: [case.name for case in cases[group]] for group in cases}
        ),
        "student": asdict(config.student),
        "training": asdict(config.training),
        "augmentation": asdict(config.augmentation),
        "protocol": asdict(config.protocol),
        "distillation": asdict(config.distillation) if arm == "distill" else None,
        "teacher_sha256": files.archive_sha256 if arm == "distill" else None,
        "device": device.type,
    } | {name: version(name) for name in ("torch", "monai", "pytorch-lightning")}


def run_training(
    config: RunConfig,
    files: TeacherFiles,
    arm: Arm,
    mode: Mode,
    train: list[Case],
    val: list[Case],
    boxes: dict[str, list[int]],
    out_root: Path,
) -> None:
    """Start or resume one run. A pilot or debug run always starts again, in its own folder."""
    memory = plan_memory(train, boxes, config.protocol.roi, config.loader)
    print(
        f"memory estimate: {memory.cached_cases} of {len(train)} train cases cached in "
        f"{memory.cache_gib:.1f} GiB, {memory.total_gib:.1f} GiB in total"
    )
    device = pick_device()
    report_device(device)
    settings = run_settings(config, files, arm, mode, {"train": train, "val": val}, device)
    runs = out_root / ("pilot" if mode == "pilot" else "runs")
    folder = runs / f"seed{config.training.seed}" / arm
    steps = config.pilot.steps if mode == "pilot" else config.training.steps

    with (out_root / "train.lock").open("w") as machine:
        lock(machine)  # two runs at once would not fit in memory
        with closing(JsonLog(folder / "metrics.jsonl", settings, fresh=mode != "full")) as log:
            if mode != "full":
                shutil.rmtree(folder / "tensorboard", ignore_errors=True)
                for name in (LAST, BEST):
                    (folder / name).unlink(missing_ok=True)
            checkpoint, first = find_resume_point(folder, settings)
            if first == steps:
                print(f"already finished: {steps} steps in {folder}")
                return
            log.keep(lambda record: record["step"] <= first)
            print(f"{mode} run, {arm}, seed {config.training.seed}: steps {first} to {steps}")

            torch.manual_seed(config.training.seed)
            student = build_student(config.student.width)
            parameters = count_parameters(student)
            # Weights and two AdamW moments, for the last and best files and one being written.
            print(f"disk estimate: up to {3 * 3 * 4 * parameters / 2**30:.2f} GiB of checkpoints")
            teacher = None
            if arm == "distill":
                network = build_teacher(config.distillation.teacher, files, out_root)
                teacher = network.to(device).__call__

            load = partial(load_cropped, minimum=config.protocol.roi)
            start = time.monotonic()
            cached = CachedCases(load, train, memory.cached_cases, config.loader.threads)
            cache_seconds = time.monotonic() - start
            batches = TrainBatches(train, cached, config.training, config.loader, first, steps)
            progress = Progress(
                batches, first, steps, config.training.log_every, config.pilot.skip_steps
            )
            _fit(
                StudentTraining(config, student, teacher),
                batches,
                ValidationCases(val, load, config.loader.threads),
                config.training,
                steps if mode == "pilot" else config.training.validate_every,
                [progress, Checkpoints(folder, config.training.checkpoint_every, settings)],
                [
                    MetricsLogger(log),
                    TensorBoardLogger(folder, "tensorboard", version="", purge_step=first + 1),
                ],
                checkpoint,
                device,
            )
    if mode == "pilot":
        report_pilot(config, arm, progress, cache_seconds, memory, folder)
    print(f"finished: {folder}")


def _fit(
    model: StudentTraining,
    batches: TrainBatches,
    validation: ValidationCases,
    training: TrainingConfig,
    validate_every: int,
    callbacks: list[Callback],
    loggers: list[Logger],
    checkpoint: Path | None,
    device: torch.device,
) -> None:
    trainer = Trainer(
        accelerator=device.type,
        devices=1,
        precision=training.precision,  # type: ignore[arg-type]
        max_steps=len(batches),
        val_check_interval=validate_every,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        gradient_clip_val=training.gradient_clip,
        log_every_n_steps=training.log_every,
        benchmark=True,
        logger=loggers,
        callbacks=callbacks,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    # Lightning cannot see that TrainBatches already starts at the right step.
    warnings.filterwarnings("ignore", message="You're resuming from a checkpoint that ended")
    try:
        trainer.fit(model, batches, validation, ckpt_path=checkpoint, weights_only=True)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError(
            f"BATCH {training.batch_size} DOES NOT FIT in GPU memory. The fallback in the design "
            "is batch_size 2 with steps 45000 in configs/base.yaml, for BOTH arms."
        ) from error
