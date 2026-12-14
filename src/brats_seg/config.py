"""YAML files to typed configs. Unknown or missing keys fail."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TeacherFiles:
    release: str
    archive: str
    archive_sha256: str
    folds: str
    folds_sha256: str


@dataclass(frozen=True)
class Protocol:
    """Sliding-window inference. `roi` is the edge length of the cubic window."""

    roi: int
    overlap: float
    blending: str
    threshold: float
    window_batch: int


@dataclass(frozen=True)
class TeacherCheck:
    fold: int
    target_dice: float
    pass_within: float
    explain_within: float
    contrast_cases: int
    contrast_seed: int


@dataclass(frozen=True)
class TeacherConfig:
    files: TeacherFiles
    protocol: Protocol
    check: TeacherCheck


def load_teacher_config(path: Path) -> TeacherConfig:
    sections = {"files": TeacherFiles, "protocol": Protocol, "check": TeacherCheck}
    document = yaml.safe_load(path.read_text())
    if document.keys() != sections.keys():
        raise ValueError(f"{path} must have exactly the sections {list(sections)}")
    return TeacherConfig(**{name: kind(**document[name]) for name, kind in sections.items()})
