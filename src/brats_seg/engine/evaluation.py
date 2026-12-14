"""Reproduce the teacher's published Dice, case by case, so that a stopped run can resume."""

import fcntl
import json
import math
import os
import random
import time
from collections.abc import Callable
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch

from brats_seg.config import Protocol, TeacherCheck, TeacherConfig
from brats_seg.data.dataset import Case, list_cases
from brats_seg.data.inspection import REGIONS
from brats_seg.data.loader import prefetch
from brats_seg.data.transforms import deterministic
from brats_seg.engine.inference import pick_device, predict_logits
from brats_seg.metrics.brats import average_dice, region_dice
from brats_seg.models.teacher import fetch_verified, load_teacher, open_checkpoint

CASES_AHEAD = 3  # about 0.6 GB each while loading
MIN_GPU_GIB = 16

type Scores = dict[str, list[float | None]]


class ResultLog:
    """One JSON line per case, after a first line that records the settings."""

    def __init__(self, path: Path, settings: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a+")
        try:
            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another run is already writing to {path}") from None
        self._file.seek(0)
        text = self._file.read()
        complete = text[: text.rfind("\n") + 1]  # a stopped run can leave half a line
        self._file.truncate(len(complete.encode()))
        lines = [json.loads(line) for line in complete.splitlines()]
        if not lines:
            self._write(settings)
        elif changed := [k for k in settings | lines[0] if settings.get(k) != lines[0].get(k)]:
            raise ValueError(
                f"{path} was made with different {', '.join(changed)}. "
                "Restore those settings, or move the file away to start again."
            )
        self.scores: dict[str, Scores] = {line.pop("case"): line for line in lines[1:]}

    def _write(self, record: dict[str, Any]) -> None:
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()
        os.fsync(self._file.fileno())

    def add(self, case: str, scores: Scores) -> None:
        self._write({"case": case, **scores})
        self.scores[case] = scores


def select_cases(cases: list[Case], check: TeacherCheck) -> tuple[list[Case], list[Case]]:
    """The teacher's unseen fold, and a seeded sample of the cases it was trained on."""
    test = [case for case in cases if case.fold == check.fold]
    seen = [case for case in cases if case.fold != check.fold]
    return test, random.Random(check.contrast_seed).sample(seen, check.contrast_cases)


def score_case(
    model: Callable[[torch.Tensor], torch.Tensor],
    image: torch.Tensor,
    target: torch.Tensor,
    protocol: Protocol,
) -> Scores:
    probability = predict_logits(model, image, protocol).sigmoid()
    scores = {
        "dice": region_dice(probability >= protocol.threshold, target),
        "soft_dice": region_dice(probability, target),
    }
    return {
        name: [None if math.isnan(value) else value for value in dice.tolist()]
        for name, dice in scores.items()
    }


def verdict(mean_dice: float, check: TeacherCheck) -> str:
    gap = round(abs(mean_dice - check.target_dice), 6)  # keeps 0.8904 - 0.8854 at 0.005
    if gap <= check.pass_within:
        return "PASS"
    if gap <= check.explain_within:
        return "EXPLAIN the gap before continuing"
    return (
        "STOP. Check, in order: mapping, channel order, label conversion, axis order, "
        "overlap, precision"
    )


def print_report(
    cases: list[Case], test: list[Case], contrast: list[Case], log: ResultLog, check: TeacherCheck
) -> bool:
    """Print every table; return whether the published score was reproduced."""
    trained_patients = {case.patient for case in cases if case.fold != check.fold}
    groups = {
        f"fold {check.fold}": test,
        "- patient also in training folds": [c for c in test if c.patient in trained_patients],
        "- other patients": [c for c in test if c.patient not in trained_patients],
        "DIAGNOSTIC: training folds": contrast,
    }

    def table(title: str, metric: str) -> float:
        print(f"\n{title}\n{'':34}{'cases':>9}" + "".join(f"{r:>8}" for r in (*REGIONS, "mean")))
        means = []
        for name, group in groups.items():
            rows = [log.scores[c.name][metric] for c in group if c.name in log.scores]
            scores = torch.tensor(
                [[torch.nan if value is None else value for value in row] for row in rows]
            ).reshape(-1, len(REGIONS))
            averages = average_dice(scores)
            means.append(averages[-1])
            count = f"{len(rows)}/{len(group)}"
            print(f"{name:34}{count:>9}" + "".join(f"{value:8.4f}" for value in averages))
        print(
            f"contrast minus fold {check.fold}: {means[3] - means[0]:+.4f} (expected clearly above 0)"
        )
        return means[0]

    mean = table("Dice at threshold (the protocol in the design)", "dice")
    soft = table(
        "DIAGNOSTIC: Dice on raw probabilities (what the original code computed)", "soft_dice"
    )
    print(
        f"\npublished {check.target_dice}: difference {mean - check.target_dice:+.4f} at threshold,"
    )
    print(f"{soft - check.target_dice:+.4f} on raw probabilities (diagnostic only)")
    if any(case.name not in log.scores for case in (*test, *contrast)):
        print("PARTIAL RUN, NOT A VERDICT: run again without --limit to finish")
        return False
    result = verdict(mean, check)
    print(f"VERDICT: {result}")
    return result == "PASS"


def check_teacher(
    config: TeacherConfig, data_root: Path, out_root: Path, limit: int | None
) -> bool:
    """Score the cases that have no result yet, then report. `limit` applies to each group."""
    files, check = config.files, config.check
    device = pick_device()
    print(f"device: {device.type}")
    if device.type == "cuda":
        free, total = (size / 2**30 for size in torch.cuda.mem_get_info())
        print(f"{torch.cuda.get_device_name()}: {free:.1f} of {total:.1f} GiB free")
        if free < MIN_GPU_GIB:
            print(f"WARNING less than {MIN_GPU_GIB} GiB free: is another process using the GPU?")
    else:
        print("WARNING no CUDA GPU: the full run needs one")

    folds = fetch_verified(
        f"{files.release}/{files.folds}", files.folds_sha256, out_root / files.folds
    )
    cases = list_cases(data_root, folds)
    test, contrast = select_cases(cases, check)
    log = ResultLog(
        out_root / "teacher_check" / "results.jsonl",
        asdict(config)
        | {"data_root": str(data_root), "device": device.type, "precision": "fp32"}
        | {name: version(name) for name in ("torch", "monai")},
    )
    wanted = [*test[:limit], *contrast[:limit]]
    todo = [case for case in wanted if case.name not in log.scores]
    print(
        f"{len(cases)} cases mapped; {len(wanted)} to score, {len(wanted) - len(todo)} already done"
    )

    if todo:
        archive = fetch_verified(
            f"{files.release}/{files.archive}", files.archive_sha256, out_root / files.archive
        )
        model = load_teacher(open_checkpoint(archive)).to(device)
        transform = deterministic()
        samples = prefetch(
            lambda case: transform({"image": case.images, "label": case.label}), todo, CASES_AHEAD
        )
        start = time.monotonic()
        for done, (case, sample) in enumerate(zip(todo, samples, strict=True), 1):
            image, target = (sample[key].as_tensor().to(device) for key in ("image", "label"))
            scores = score_case(model, image, target, config.protocol)
            log.add(case.name, scores)
            seconds = (time.monotonic() - start) / done
            dice = " ".join("  none" if d is None else f"{d:.4f}" for d in scores["dice"])
            print(
                f"{done}/{len(todo)} {case.name} {'/'.join(REGIONS)} {dice}  "
                f"{seconds:.1f} s/case, {seconds * (len(todo) - done) / 60:.0f} min left",
                flush=True,
            )
    return print_report(cases, test, contrast, log, check)
