"""Command line entry point: python -m brats_seg.cli <command>."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal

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
    """Return 0 if the published score was reproduced, or with --final if the evaluation is
    complete and the teacher still matches; 1 if not; 2 if the run could not start."""
    environment = _start(args)
    if environment is None:
        return 2
    memory = environment["memory_limit_gib"]
    if environment["free_disk_gib"] < MIN_DISK_GIB or (memory and memory < MIN_MEMORY_GIB):
        print(f"needs {MIN_DISK_GIB} GiB disk and {MIN_MEMORY_GIB} GiB RAM", file=sys.stderr)
        return 2
    try:
        from brats_seg.config import load_final_config, load_run_config, load_teacher_config
        from brats_seg.engine.evaluation import check_teacher
        from brats_seg.engine.final import run_final
    except ImportError as error:
        print(f"{error}. {INSTALL_HINT}", file=sys.stderr)
        return 2
    config = load_teacher_config(args.config)
    if not args.final:
        return int(not check_teacher(config, args.data_root, args.out_root, args.limit))
    folder = args.config.parent
    run_config, final = load_run_config(folder), load_final_config(folder / "final.yaml")
    splits = folder / "splits.json"
    return int(
        not run_final(run_config, config, final, splits, args.data_root, args.out_root, args.limit)
    )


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


def _prepare_debug(args: argparse.Namespace) -> None:
    """Point the arguments at a new synthetic dataset and run `inspect` and `split` on it."""
    from brats_seg.config import load_run_config
    from brats_seg.data.dataset import list_cases
    from brats_seg.data.splits import make_split, write_split
    from brats_seg.data.synthetic import write_debug_data

    args.out_root = args.out_root / "debug"
    args.data_root = args.out_root / "data"
    args.folds, args.splits = args.out_root / "folds.json", args.out_root / "splits.json"
    shutil.rmtree(args.data_root, ignore_errors=True)
    write_debug_data(args.data_root, args.folds)
    args.limit, args.threads = None, 2
    _run_inspect(args)
    config = load_run_config(args.config_dir, debug=True)
    args.splits.unlink(missing_ok=True)
    write_split(make_split(list_cases(args.data_root, args.folds), config.split), args.splits)


def _run_train(args: argparse.Namespace) -> int:
    """Return 0 if the run finished, 2 if it could not start. Any failure during it raises."""
    if args.data_root is None and not args.debug:
        print("give --data-root or set $DATA_ROOT", file=sys.stderr)
        return 2
    try:
        from brats_seg.config import load_run_config, load_teacher_config
        from brats_seg.data.dataset import list_cases
        from brats_seg.data.splits import development_cases
        from brats_seg.engine.trainer import run_training
        from brats_seg.models.teacher import fetch_folds

        if args.debug:
            _prepare_debug(args)
    except ImportError as error:
        print(f"{error}. {INSTALL_HINT}", file=sys.stderr)
        return 2
    environment = _start(args)
    if environment is None:
        return 2
    if environment["free_disk_gib"] < MIN_DISK_GIB:
        print(f"needs {MIN_DISK_GIB} GiB of free disk", file=sys.stderr)
        return 2
    report = args.out_root / "inspect.json"
    if not report.exists():
        print(f"run `inspect` first: {report} holds the brain boxes", file=sys.stderr)
        return 2

    config = load_run_config(args.config_dir, args.debug)
    if memory := environment["memory_limit_gib"]:
        limit = min(memory, config.loader.max_memory_gib)
        config = replace(config, loader=replace(config.loader, max_memory_gib=limit))
    files = load_teacher_config(args.config_dir / "teacher.yaml").files
    folds = args.folds if args.debug else fetch_folds(files, args.out_root)
    splits = args.splits if args.debug else args.config_dir / "splits.json"
    train, val = development_cases(list_cases(args.data_root, folds), config.split, splits)
    print(f"{len(train)} train and {len(val)} val cases; the split file matches the data")
    boxes = {case["case"]: case["brain_box"] for case in json.loads(report.read_text())["cases"]}
    mode: Literal["full", "pilot", "debug"] = (
        "pilot" if args.pilot else "debug" if args.debug else "full"
    )
    run_training(config, files, args.arm, mode, train, val, boxes, args.out_root)
    return 0


def _run_export(args: argparse.Namespace) -> int:
    """Return 0 if both files were written and match PyTorch, 2 if the run could not start."""
    try:
        from brats_seg.export.onnx_export import export_checkpoint
    except ImportError as error:
        print(f"{error}. {INSTALL_HINT}", file=sys.stderr)
        return 2
    description = export_checkpoint(args.checkpoint, args.out)
    for precision, model in description["models"].items():
        size = (args.out / model["file"]).stat().st_size / 1e6
        print(f"{precision}: {model['file']}, {size:.1f} MB, error {model['relative_error']:.1e}")
    print(f"== written to {args.out}, with student.json")
    return 0


def _run_precision(args: argparse.Namespace) -> int:
    """Return 0 after printing the val comparison, 2 if the run could not start."""
    if _start(args) is None:
        return 2
    try:
        from brats_seg.config import load_export_config, load_run_config, load_teacher_config
        from brats_seg.data.dataset import list_cases
        from brats_seg.data.splits import development_cases
        from brats_seg.engine.inference import pick_device, report_device
        from brats_seg.export.parity import compare_precision
        from brats_seg.models.teacher import fetch_folds
    except ImportError as error:
        print(f"{error}. {INSTALL_HINT}", file=sys.stderr)
        return 2
    device = pick_device()
    report_device(device)
    folds = fetch_folds(load_teacher_config(args.config_dir / "teacher.yaml").files, args.out_root)
    split = load_run_config(args.config_dir).split
    _, val = development_cases(
        list_cases(args.data_root, folds), split, args.config_dir / "splits.json"
    )
    check = load_export_config(args.config_dir / "export.yaml").precision
    result = compare_precision(args.checkpoint, val[: args.limit], device, check.max_dice_loss)
    (args.out_root / "precision.md").write_text(result)
    print(f"== paste this back; also in {args.out_root / 'precision.md'}\n{result}")
    return 0


def _run_parity(args: argparse.Namespace) -> int:
    """Return 0 if the browser's masks match PyTorch's, 1 if not, 2 if the run could not start."""
    try:
        from brats_seg.config import load_export_config
        from brats_seg.data.dataset import Case
        from brats_seg.engine.inference import pick_device
        from brats_seg.export.parity import compare_browser
    except ImportError as error:
        print(f"{error}. {INSTALL_HINT}", file=sys.stderr)
        return 2
    names = json.loads((args.config_dir / "parity_cases.json").read_text())["parity"]
    cases = [Case(args.cases / name, fold=0) for name in names]
    check = load_export_config(args.config_dir / "export.yaml").parity
    result, passed = compare_browser(
        args.checkpoint, cases, args.browser, pick_device(), check.max_dice_gap
    )
    (args.browser / "parity.md").write_text(result)
    print(f"{result}== also in {args.browser / 'parity.md'}")
    return int(not passed)


def _run_explain(args: argparse.Namespace) -> int:
    """Return 0 if the maps passed the randomisation check, 1 if not, 2 if the run could not
    start. The maps are written either way."""
    try:
        from brats_seg.config import load_explain_config
        from brats_seg.engine.inference import pick_device, report_device
        from brats_seg.xai.explain import explain_case
    except ImportError as error:
        print(f"{error}. {INSTALL_HINT}", file=sys.stderr)
        return 2
    folder = args.case
    if folder is None:
        sample = json.loads((args.config_dir / "parity_cases.json").read_text())["sample"]
        folder = Path("data/parity") / sample
    out = args.out or Path("web/samples/explain") / folder.name
    device = pick_device()
    report_device(device)
    settings = load_explain_config(args.config_dir / "explain.yaml").explain
    summary, passed = explain_case(args.checkpoint, folder, out, settings, device)
    print(json.dumps(summary["regions"], indent=1))
    print(f"== sanity check {'passed' if passed else 'FAILED'}; written to {out}")
    return int(not passed)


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


def _add_root(
    parser: argparse.ArgumentParser, flag: str, variable: str, text: str, *, optional: bool = False
) -> None:
    default = os.environ.get(variable)
    parser.add_argument(
        flag,
        type=Path,
        default=default,
        required=not default and not optional,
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

    evaluate = commands.add_parser(
        "evaluate", help="reproduce the teacher's published Dice, or with --final test everything"
    )
    _add_root(evaluate, "--data-root", "DATA_ROOT", "folder holding the workbook and the cases")
    _add_root(evaluate, "--out-root", "OUT_ROOT", "folder for the teacher files and the results")
    evaluate.add_argument("--config", type=Path, default=Path("configs/teacher.yaml"))
    evaluate.add_argument(
        "--limit",
        type=_positive,
        help="quick run: only the first N test and N contrast cases (with --final: N test cases)",
    )
    evaluate.add_argument(
        "--final",
        action="store_true",
        help="the one test-set evaluation of the teacher and every finished student; reads the "
        "other configs beside --config",
    )
    evaluate.set_defaults(run=_run_evaluate)

    split = commands.add_parser(
        "split", help="write the patient-disjoint train, val and test cases"
    )
    _add_root(split, "--data-root", "DATA_ROOT", "folder holding the workbook and the cases")
    _add_root(split, "--out-root", "OUT_ROOT", "folder for the teacher's fold file")
    split.add_argument("--config-dir", type=Path, default=Path("configs"))
    split.set_defaults(run=_run_split)

    train = commands.add_parser("train", help="train one student; run again to resume")
    _add_root(
        train,
        "--data-root",
        "DATA_ROOT",
        "folder holding the workbook and the cases",
        optional=True,
    )
    _add_root(train, "--out-root", "OUT_ROOT", "folder with inspect.json, for all outputs")
    train.add_argument("--arm", choices=("baseline", "distill"), required=True)
    train.add_argument("--config-dir", type=Path, default=Path("configs"))
    train.add_argument("--pilot", action="store_true", help="short run that measures speed")
    train.add_argument(
        "--debug", action="store_true", help="tiny synthetic data and teacher; needs no data root"
    )
    train.set_defaults(run=_run_train)

    export = commands.add_parser("export", help="write the browser's ONNX files from a student")
    export.add_argument("--checkpoint", type=Path, required=True, help="a best.ckpt")
    export.add_argument("--out", type=Path, default=Path("web/models"))
    export.set_defaults(run=_run_export)

    precision = commands.add_parser(
        "precision", help="val Dice of a student in fp32 and fp16, to choose the shipped file"
    )
    _add_root(precision, "--data-root", "DATA_ROOT", "folder holding the workbook and the cases")
    _add_root(precision, "--out-root", "OUT_ROOT", "folder with the teacher's fold file")
    precision.add_argument("--checkpoint", type=Path, required=True, help="a best.ckpt")
    precision.add_argument("--config-dir", type=Path, default=Path("configs"))
    precision.add_argument("--limit", type=_positive, help="quick run: the first N val cases")
    precision.set_defaults(run=_run_precision)

    parity = commands.add_parser(
        "parity", help="compare the masks the browser wrote with PyTorch's, on the parity cases"
    )
    parity.add_argument("--checkpoint", type=Path, required=True, help="the exported best.ckpt")
    parity.add_argument("--cases", type=Path, default=Path("data/parity"))
    parity.add_argument(
        "--browser", type=Path, required=True, help="folder the parity page wrote to"
    )
    parity.add_argument("--config-dir", type=Path, default=Path("configs"))
    parity.set_defaults(run=_run_parity)

    explain = commands.add_parser(
        "explain", help="precompute the demo's explanation maps for one sample case"
    )
    explain.add_argument("--checkpoint", type=Path, required=True, help="the exported best.ckpt")
    explain.add_argument(
        "--case", type=Path, help="case folder (default: data/parity/<the sample case>)"
    )
    explain.add_argument(
        "--out", type=Path, help="output folder (default: web/samples/explain/<case name>)"
    )
    explain.add_argument("--config-dir", type=Path, default=Path("configs"))
    explain.set_defaults(run=_run_explain)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
