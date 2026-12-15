"""Describe the machine. Standard library only, so it runs before any dependency is installed."""

from __future__ import annotations

import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = ("numpy", "torch", "monai", "einops", "nibabel", "openpyxl")
CGROUP_MEMORY_LIMITS = (
    Path("/sys/fs/cgroup/memory.max"),  # cgroup v2
    Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),  # cgroup v1
)


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _memory_limit_gib() -> float | None:
    for path in CGROUP_MEMORY_LIMITS:
        if path.exists() and (text := path.read_text().strip()).isdigit():
            return round(int(text) / 2**30, 1)
    return None


def compatibility_warnings(
    python: tuple[int, int], versions: dict[str, str | None], numpy_has_core: bool
) -> list[str]:
    found = []
    if python < (3, 12):
        found.append(
            f"Python {python[0]}.{python[1]} is below the 3.12 that pyproject.toml requires: "
            "`pip install .` will refuse"
        )
    if not numpy_has_core:
        found.append(
            f"NumPy {versions['numpy']} has no np._core: models/teacher.py will fail, "
            "it needs NumPy 2.0 or later"
        )
    missing = [name for name in ("torch", "monai", "einops") if versions[name] is None]
    if missing:
        found.append(f"models/teacher.py also needs: {', '.join(missing)}")
    return found


def dependency_problems(requirements: Path) -> list[str]:
    """Pinned packages that are absent or differ, and any dependency of theirs that is unmet.

    Needed because the pod installs with --no-deps, where pip itself does not report either.
    """
    try:
        from packaging.requirements import Requirement
    except ImportError:
        return ["packaging is missing"]
    lines = [line.strip() for line in requirements.read_text().splitlines()]
    pins = [Requirement(line) for line in lines if line and not line.startswith("#")]
    needed = [(requirements.name, pin) for pin in pins]
    for pin in pins:
        if _version(pin.name):
            needed += [(pin.name, Requirement(text)) for text in metadata.requires(pin.name) or []]
    problems = []
    for owner, need in needed:
        if need.marker and not need.marker.evaluate({"extra": ""}):
            continue
        found = _version(need.name)
        if found is None or not need.specifier.contains(found, prereleases=True):
            state = f"found {found}" if found else "it is missing"
            problems.append(f"{owner} needs {need.name}{need.specifier}: {state}")
    return problems


def describe_environment(storage: Path) -> dict[str, Any]:
    """`storage` is any existing folder on the disk to measure."""
    try:
        import numpy

        numpy_has_core = hasattr(numpy, "_core")
    except ImportError:
        numpy_has_core = False
    versions = {name: _version(name) for name in PACKAGES}
    return {
        "python": platform.python_version(),
        **versions,
        "memory_limit_gib": _memory_limit_gib(),
        "free_disk_gib": round(shutil.disk_usage(storage).free / 2**30, 1),
        "warnings": compatibility_warnings(sys.version_info[:2], versions, numpy_has_core),
    }


if __name__ == "__main__":  # python -m brats_seg.utils.environment requirements-pod.txt
    unmet = dependency_problems(Path(sys.argv[1]))
    print("\n".join(unmet) or "every package and dependency is present")
    raise SystemExit(bool(unmet))
