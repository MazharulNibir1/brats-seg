"""Command line entry point: python -m brats_seg.cli <command>."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from brats_seg.utils.environment import describe_environment


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def _run_inspect(args: argparse.Namespace) -> int:
    """Return 0 if the data is clean, 1 if problems were found, 2 if the run could not start."""
    data_root, out_root = args.data_root.resolve(), args.out_root.resolve()
    if not data_root.is_dir():
        print(f"data root is not a folder: {data_root}", file=sys.stderr)
        return 2
    if data_root in (out_root, *out_root.parents):
        print("the output folder must be outside the data root", file=sys.stderr)
        return 2
    out_root.mkdir(parents=True, exist_ok=True)
    environment = describe_environment(out_root)
    print("== environment")
    for name, value in environment.items():
        if name != "warnings":
            print(f"{name}: {value}")
    for warning in environment["warnings"]:
        print(f"WARNING {warning}")

    try:
        from brats_seg.data import inspection
    except ImportError as error:
        print(f"{error}. Install as shown in requirements-pod.txt, then rerun.", file=sys.stderr)
        return 2

    folder = inspection.scan_folder(data_root)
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

    report_path = out_root / "inspect.json"
    document = {
        "environment": environment,
        "data_root": str(data_root),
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
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
