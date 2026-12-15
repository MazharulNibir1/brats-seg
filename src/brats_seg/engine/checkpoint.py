"""Keep the last and the best checkpoint of a run, and find where to resume."""

import hashlib
import os
from pathlib import Path
from typing import Any

import torch
from monai.networks.nets import SegResNet
from pytorch_lightning import Callback, LightningModule, Trainer

from brats_seg.models.student import build_student

LAST, BEST = "last.ckpt", "best.ckpt"
VAL_DICE = "val/dice_mean"


class Checkpoints(Callback):
    """Saves `last` every `every` steps and after each validation, and `best` by val mean Dice."""

    def __init__(self, folder: Path, every: int, settings: dict[str, Any]) -> None:
        self._folder, self._every, self._settings = folder, every, settings
        self._best = -1.0

    def state_dict(self) -> dict[str, Any]:
        return {"best": self._best}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._best = state_dict["best"]

    def on_save_checkpoint(
        self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        checkpoint["settings"] = self._settings

    def _save(self, trainer: Trainer, name: str) -> None:
        partial = self._folder / f"{name}.part"
        trainer.save_checkpoint(partial, weights_only=False)
        os.replace(partial, self._folder / name)  # a killed run never leaves a broken file

    def on_train_batch_end(self, trainer: Trainer, *_: Any) -> None:
        step = trainer.global_step
        validates_next = step % int(trainer.val_check_interval) == 0
        # Before a validation, wait for it: a run stopped during the final one must repeat it.
        if (step == trainer.max_steps or step % self._every == 0) and not validates_next:
            self._save(trainer, LAST)

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        score = trainer.callback_metrics[VAL_DICE].item()
        if score > self._best:
            self._best = score
            self._save(trainer, BEST)
        self._save(trainer, LAST)


def find_resume_point(folder: Path, settings: dict[str, Any]) -> tuple[Path | None, int]:
    """The last checkpoint and its step, or (None, 0). Raises if other settings made it."""
    path = folder / LAST
    if not path.exists():
        return None, 0
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    made_with = checkpoint["settings"]
    if changed := [k for k in settings | made_with if settings.get(k) != made_with.get(k)]:
        raise ValueError(f"{path} was made with different {', '.join(changed)}")
    return path, checkpoint["global_step"]


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_student(path: Path) -> tuple[SegResNet, dict[str, Any]]:
    """A trained student, in eval mode on the CPU, and the settings of the run that made it."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    student = build_student(settings["student"]["width"])
    prefix = "student."
    state = checkpoint["state_dict"]
    student.load_state_dict({name.removeprefix(prefix): state[name] for name in state})
    return student.eval(), settings
