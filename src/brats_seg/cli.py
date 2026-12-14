"""Command line entry point: python -m brats_seg.cli <command>."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from brats_seg.utils.environment import describe_environment

INSTALL_HINT = "Install as shown in requirements-pod.txt, then rerun."
MIN_DISK_GIB = 1  # the teacher archive is 0.23 GB
MIN_MEMORY_GIB = 8  # model, CUDA libraries and three prefetched cases


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def _start(args: argparse.Namespace) -> dict[str, Any] | None:
    """Resolve and check both roots, then describe the machine. None if the run cannot start."""
    args.data_root, args.out_root = args.data_root.resolve(), args.out_root.resolve()
    if not args.data_root.is_dir():
        print(f"data root is not a folder: {args.data_root}", file=sys.stderr)
        return None
    if args.data_root in (args.out_root, *args.out_root.parents):
        print("the output folder must be outside the data root", file=sys.stderr)
        return None
    args.out_root.mkdir(parents=True, exist_ok=True)
    environment = describe_environment(args.out_root)
    print("== environment")
    for name, value in environment.items():
        if name != "warnings":
            print(f"{name}: {value}")
    for warning in environment["warnings"]:
        print(f"WARNING {warning}")
    return environment


def _run_evaluate(args: argparse.Namespace) -> int:
    """Return 0 if the published score was reproduced, 1 if not, 2 if the run could not start."""
    environment = _start(args)
    if environment is None:
        return 2
    memory = environment["memory_limit_gib"]
    if environment["free_disk_gib"] < MIN_DISK_GIB or (memory and memory < MIN_MEMORY_GIB):
        print(f"needs {MIN_DISK_GIB} GiB disk and {MIN_MEMORY_GIB} GiB RAM", file=sys.stderr)
        return 2
    try:
        from brats_seg.config import load_teacher_config
        from brats_seg.engine.evaluation import check_teacher
    except ImportError as error:
        print(f"{error}. {INSTALL_HINT}", file=sys.stderr)
        return 2
    config = load_teacher_config(args.config)
    return int(not check_teacher(config, args.data_root, args.out_root, args.limit))


def _run_split(args: argparse.Namespace) -> int:
    """Return 0 if the split file is correct and in place, 2 if the run could not start."""
    if _start(args) is None:
        return 2
    try:
        from brats_seg.config import load_run_config, load_teacher_config
        from brats_seg.data.dataset import list_cases
        from brats_seg.data.splits import make_split, write_split
        from brats_seg.models.teacher import fetch_folds
    except ImportError as error:
        print(f"{error}. {INSTALL_HINT}", file=sys.stderr)
        return 2
    folds = fetch_folds(load_teacher_config(args.config_dir / "teacher.yaml").files, args.out_root)
    split = make_split(list_cases(args.data_root, folds), load_run_config(args.config_dir).split)
    path = args.config_dir / "splits.json"
    write_split(split, path)
    for name, cases in asdict(split).items():
        print(f"{name}: {len(cases)} cases")
    print(f"== no patient is in more than one of train, val and test; written to {path}")
    return 0


def _run_inspect(args: argparse.Namespace) -> int:
    """Return 0 if the data is clean, 1 if problems were found, 2 if the run could not start."""
    environment = _start(args)
    if environment is None:
        return 2
    try:
        from brats_seg.data import inspection
    except ImportError as error:
        print(f"{error}. {INSTALL_HINT}", file=sys.stderr)
        return 2

    folder = inspection.scan_folder(args.data_root)
    workbooks = {}
    for path in folder.workbooks:
        print(f"== workbook {path.name}")
        try:
            workbooks[str(path)] = sheets = inspection.describe_workbook(path)
        except Exception as error:  # noqa: BLE001 - the case checks must still run
            folder.problems.append(f"unreadable {path.name}: {type(error).__name__}: {error}")
            continue
        for title, sheet in sheets.items():
            print(f"sheet {title!r}: {sheet['rows']} rows\n  columns: {sheet['columns']}")
            for row in sheet["first_rows"]:
                print(f"  {row}")

    reports = inspection.inspect_cases(folder.cases[: args.limit], args.threads)
    summary = inspection.summarise(folder, reports)
    print("== data")
    inspection.print_summary(summary)

    report_path = args.out_root / "inspect.json"
    document = {
        "environment": environment,
        "data_root": str(args.data_root),
        "workbooks": workbooks,
        "summary": summary,
        "cases": [asdict(report) for report in reports],
    }
    report_path.write_text(json.dumps(document, indent=1, default=str))
    failed = bool(summary["folder_problems"] or summary["case_problems"])
    print(f"== {'PROBLEMS FOUND' if failed else 'no problems'}; full report: {report_path}")
    return int(failed)


def _add_root(parser: argparse.ArgumentParser, flag: str, variable: str, text: str) -> None:
    default = os.environ.get(variable)
    parser.add_argument(
        flag,
        type=Path,
        default=default,
        required=not default,
        help=f"{text} (default: ${variable})",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="brats_seg.cli")
    commands = parser.add_subparsers(required=True)
    inspect = commands.add_parser("inspect", help="check the raw data and print versions")
    _add_root(inspect, "--data-root", "DATA_ROOT", "folder holding the workbook and the cases")
    _add_root(inspect, "--out-root", "OUT_ROOT", "folder for inspect.json")
    inspect.add_argument("--limit", type=_positive, help="inspect only the first N cases")
    inspect.add_argument("--threads", type=_positive, default=8)
    inspect.set_defaults(run=_run_inspect)

    evaluate = commands.add_parser("evaluate", help="reproduce the teacher's published Dice")
    _add_root(evaluate, "--data-root", "DATA_ROOT", "folder holding the workbook and the cases")
    _add_root(evaluate, "--out-root", "OUT_ROOT", "folder for the teacher files and the results")
    evaluate.add_argument("--config", type=Path, default=Path("configs/teacher.yaml"))
    evaluate.add_argument(
        "--limit", type=_positive, help="quick run: only the first N test and N contrast cases"
    )
    evaluate.set_defaults(run=_run_evaluate)

    split = commands.add_parser(
        "split", help="write the patient-disjoint train, val and test cases"
    )
    _add_root(split, "--data-root", "DATA_ROOT", "folder holding the workbook and the cases")
    _add_root(split, "--out-root", "OUT_ROOT", "folder for the teacher's fold file")
    split.add_argument("--config-dir", type=Path, default=Path("configs"))
    split.set_defaults(run=_run_split)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
