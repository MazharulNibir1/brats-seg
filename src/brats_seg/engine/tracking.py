"""Write training metrics, print progress, and measure speed."""

import time
from typing import Any

from pytorch_lightning import Callback, LightningModule, Trainer
from pytorch_lightning.loggers.logger import Logger

from brats_seg.data.loader import TrainBatches
from brats_seg.utils.jsonlog import JsonLog

LOSS, SEGMENTATION, DISTILLATION = "loss/total", "loss/segmentation", "loss/distillation"


class MetricsLogger(Logger):
    """Sends Lightning's metrics to a JSON-lines file."""

    name, version = None, None

    def __init__(self, log: JsonLog) -> None:
        super().__init__()
        self._log = log

    def log_hyperparams(self, *args: Any, **kwargs: Any) -> None:
        """The log's first line already holds the settings."""

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self._log.write({"step": step, **metrics})


class Progress(Callback):
    """Times training steps after the first `skip`, and validation separately."""

    def __init__(
        self, batches: TrainBatches, first: int, steps: int, every: int, skip: int
    ) -> None:
        self._batches, self._steps, self._every = batches, steps, every
        self._start_at = first + skip
        self._began = self._waited = self._validation_began = 0.0
        self.steps = 0
        self.training_seconds = self.wait_seconds = self.validation_seconds = 0.0
        self.losses: dict[str, list[float]] = {}

    def _restart_clock(self) -> None:
        self._began, self._waited = time.perf_counter(), self._batches.wait_seconds

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._restart_clock()

    def on_train_batch_end(self, trainer: Trainer, *_: Any) -> None:
        step = trainer.global_step
        if step > self._start_at:
            self.steps += 1
            self.training_seconds += time.perf_counter() - self._began
            self.wait_seconds += self._batches.wait_seconds - self._waited
        losses = {
            name: value.item()
            for name, value in trainer.callback_metrics.items()
            if name.startswith("loss/")
        }
        for name, value in losses.items():
            self.losses.setdefault(name, []).append(value)
        if step % self._every == 0 and self.steps:
            rate = self.steps / self.training_seconds
            values = "  ".join(f"{name} {value:.4f}" for name, value in losses.items())
            print(
                f"step {step}/{self._steps}  {values}  {rate:.2f} steps/s  "
                f"{self.wait_seconds / self.training_seconds:.0%} waiting for data  "
                f"{(self._steps - step) / rate / 3600:.1f} h left",
                flush=True,
            )
        self._restart_clock()

    def on_validation_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._validation_began = time.perf_counter()

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.validation_seconds = time.perf_counter() - self._validation_began
        scores = "  ".join(
            f"{name.removeprefix('val/')} {value.item():.4f}"
            for name, value in trainer.callback_metrics.items()
            if name.startswith("val/")
        )
        print(f"step {trainer.global_step} validation  {scores}", flush=True)
        self._restart_clock()
