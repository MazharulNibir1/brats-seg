"""Turn a short run into the measurements that replace the design's time and memory estimates."""

import json
import platform
import resource
import shutil
from pathlib import Path
from statistics import fmean

import torch

from brats_seg.config import RunConfig
from brats_seg.data.loader import MemoryPlan
from brats_seg.engine.checkpoint import BEST, LAST
from brats_seg.engine.tracking import DISTILLATION, SEGMENTATION, Progress


def peak_ram_gib() -> float:
    unit = 1 if platform.system() == "Darwin" else 1024  # macOS reports bytes, Linux KiB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 2**30


def report_pilot(
    config: RunConfig,
    arm: str,
    progress: Progress,
    cache_seconds: float,
    memory: MemoryPlan,
    folder: Path,
) -> None:
    """Print the measurements and write them to pilot.json."""
    training = config.training
    rate = progress.steps / progress.training_seconds
    validations = training.steps // training.validate_every
    seconds = cache_seconds + training.steps / rate + validations * progress.validation_seconds
    tail = config.pilot.skip_steps  # the same number of steps at the start and at the end
    report: dict[str, float | str | None] = {
        "arm": arm,
        "batch_size": training.batch_size,
        "steps_timed": progress.steps,
        "steps_per_second": rate,
        "data_wait_fraction": progress.wait_seconds / progress.training_seconds,
        "cache_fill_seconds": cache_seconds,
        "validation_seconds": progress.validation_seconds,
        "peak_ram_gib": peak_ram_gib(),
        "predicted_ram_gib": memory.total_gib,
        "peak_gpu_allocated_gib": None,
        "peak_gpu_reserved_gib": None,
    }
    if torch.cuda.is_available():
        report["peak_gpu_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        report["peak_gpu_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    for name in (SEGMENTATION, DISTILLATION):
        if values := progress.losses.get(name):
            report[f"{name}_first_{tail}_steps"] = fmean(values[:tail])
            report[f"{name}_last_{tail}_steps"] = fmean(values[-tail:])
    if arm == "distill":
        for part in (f"first_{tail}_steps", f"last_{tail}_steps"):
            distillation, label = (report[f"{n}_{part}"] for n in (DISTILLATION, SEGMENTATION))
            assert isinstance(distillation, float) and isinstance(label, float)
            report[f"distillation_to_segmentation_{part}"] = distillation / label
    report |= {
        "projected_full_run_hours": seconds / 3600,
        "checkpoints_mb": sum((folder / name).stat().st_size for name in (LAST, BEST)) / 1e6,
        "free_disk_gib": shutil.disk_usage(folder).free / 2**30,
    }
    (folder / "pilot.json").write_text(json.dumps(report, indent=1) + "\n")
    print("\n== PILOT RESULT (not a trained model; a full run never resumes from it)")
    for name, value in report.items():
        print(f"{name}: {value:.4g}" if isinstance(value, float) else f"{name}: {value}")
