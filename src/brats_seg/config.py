"""YAML files to typed configs. Unknown keys, missing keys and wrong types fail."""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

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


@dataclass(frozen=True)
class SplitConfig:
    """The expected case counts make a changed dataset or fold file fail."""

    test_fold: int
    val_fraction: float
    seed: int
    expected_test: int
    expected_dropped: int
    expected_train_and_val: int


@dataclass(frozen=True)
class LoaderConfig:
    """Memory and speed only: none of these values changes what a run learns."""

    cache_rate: float
    threads: int
    cases_ahead: int
    max_cache_gib: float
    max_memory_gib: float


@dataclass(frozen=True)
class StudentConfig:
    width: int


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    batch_size: int
    steps: int
    learning_rate: float
    weight_decay: float
    warmup_steps: int
    gradient_clip: float
    precision: str
    validate_every: int
    checkpoint_every: int
    log_every: int


@dataclass(frozen=True)
class AugmentationConfig:
    """`flip` is a probability per axis; `scale` and `shift` are the largest change either way."""

    flip: float
    scale: float
    shift: float


@dataclass(frozen=True)
class DistillationConfig:
    teacher: str
    temperature: float
    alpha: float


@dataclass(frozen=True)
class PilotConfig:
    """`skip_steps` are run first but not timed."""

    steps: int
    skip_steps: int


@dataclass(frozen=True)
class RunConfig:
    """`protocol.roi` is also the size of the training crops."""

    split: SplitConfig
    loader: LoaderConfig
    student: StudentConfig
    training: TrainingConfig
    augmentation: AugmentationConfig
    protocol: Protocol
    distillation: DistillationConfig
    pilot: PilotConfig


@dataclass(frozen=True)
class StatisticsConfig:
    """`alpha` also sets the bootstrap interval: 0.05 gives 95%."""

    alpha: float
    resamples: int
    seed: int


@dataclass(frozen=True)
class ReportConfig:
    """`teacher_within`: largest change in the teacher's mean Dice since the teacher check."""

    teacher_within: float
    worst_cases: int


@dataclass(frozen=True)
class FinalConfig:
    statistics: StatisticsConfig
    report: ReportConfig


@dataclass(frozen=True)
class PrecisionCheck:
    """fp16 ships only if it loses at most `max_dice_loss` val mean Dice in every region."""

    max_dice_loss: float


@dataclass(frozen=True)
class ParityCheck:
    """`max_dice_gap`: largest 1 - mean Dice between browser and PyTorch masks, per region."""

    max_dice_gap: float


@dataclass(frozen=True)
class ExportConfig:
    precision: PrecisionCheck
    parity: ParityCheck


@dataclass(frozen=True)
class ExplanationSettings:
    """`max_rank_correlation`: the sanity check fails if any map keeps at least this Spearman
    correlation once the weights are randomised. `percentile` of the attributions maps to 255."""

    steps: int
    max_rank_correlation: float
    random_seed: int
    percentile: float


@dataclass(frozen=True)
class ExplainConfig:
    explain: ExplanationSettings


RUN_FILES = ("data.yaml", "student.yaml", "base.yaml", "distill.yaml")


def _build[Section](kind: type[Section], values: Any, where: str) -> Section:
    if not isinstance(values, dict):
        raise TypeError(f"{where} must hold named values")
    section = kind(**values)
    for field in fields(kind):  # type: ignore[arg-type]
        value = values[field.name]
        allowed = (int, float) if field.type is float else field.type
        # YAML reads 1e-3 as text (it needs 1.0e-3), and bool is a kind of int.
        if not isinstance(value, allowed) or isinstance(value, bool):  # type: ignore[arg-type]
            raise TypeError(f"{where}.{field.name} has the wrong type: {value!r}")
    return section


def _load[Config](
    config: type[Config], documents: list[Path], overrides: Path | None = None
) -> Config:
    """Each section of `config` must be in exactly one of the files. `overrides` replaces values."""
    sections: dict[str, Any] = {}
    for path in documents:
        document = yaml.safe_load(path.read_text())
        if repeated := sections.keys() & document.keys():
            raise ValueError(f"{path} repeats {sorted(repeated)}")
        sections |= document
    if overrides:
        for name, values in yaml.safe_load(overrides.read_text()).items():
            sections[name] = sections.get(name, {}) | values
    kinds = {field.name: field.type for field in fields(config)}  # type: ignore[arg-type]
    if sections.keys() != kinds.keys():
        names = ", ".join(map(str, documents))
        raise ValueError(f"{names} must have exactly the sections {list(kinds)}")
    return config(**{name: _build(kind, sections[name], name) for name, kind in kinds.items()})  # type: ignore[arg-type]


def load_teacher_config(path: Path) -> TeacherConfig:
    return _load(TeacherConfig, [path])


def load_final_config(path: Path) -> FinalConfig:
    return _load(FinalConfig, [path])


def load_export_config(path: Path) -> ExportConfig:
    return _load(ExportConfig, [path])


def load_explain_config(path: Path) -> ExplainConfig:
    return _load(ExplainConfig, [path])


def load_run_config(folder: Path, debug: bool = False) -> RunConfig:
    overrides = folder / "debug.yaml" if debug else None
    return _load(RunConfig, [folder / name for name in RUN_FILES], overrides)
