"""Find a frozen teacher by the name used in the config."""

from pathlib import Path

from torch import nn

from brats_seg.config import TeacherFiles
from brats_seg.models.student import build_student
from brats_seg.models.teacher import fetch_archive, load_teacher, open_checkpoint


def build_teacher(name: str, files: TeacherFiles, folder: Path) -> nn.Module:
    """`folder` holds the downloaded archive. "tiny" is an untrained stand-in for --debug."""
    if name == "swin_unetr":
        return load_teacher(open_checkpoint(fetch_archive(files, folder)))
    if name == "tiny":
        return build_student(4).requires_grad_(False).eval()
    raise ValueError(f"unknown teacher {name!r}")
