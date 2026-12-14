"""A JSON-lines file that survives a killed process and refuses to mix different settings."""

import fcntl
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any


def lock(file: IO[str]) -> None:
    """Hold the file until this process ends. Raises if another process holds it."""
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f"another run is already using {file.name}") from None


class JsonLog:
    """One record per line, after a first line that holds the settings."""

    def __init__(self, path: Path, settings: dict[str, Any], *, fresh: bool = False) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._settings = settings
        self._file = path.open("a+")
        lock(self._file)
        self._file.seek(0)
        text = "" if fresh else self._file.read()
        complete = text[: text.rfind("\n") + 1]  # a stopped run can leave half a line
        self._file.truncate(len(complete.encode()))
        lines = [json.loads(line) for line in complete.splitlines()]
        if not lines:
            self.write(settings)
        elif changed := [k for k in settings | lines[0] if settings.get(k) != lines[0].get(k)]:
            raise ValueError(
                f"{path} was made with different {', '.join(changed)}. "
                "Restore those settings, or move the file away to start again."
            )
        self.records: list[dict[str, Any]] = lines[1:]

    def write(self, record: dict[str, Any]) -> None:
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()
        os.fsync(self._file.fileno())

    def close(self) -> None:
        self._file.close()

    def keep(self, wanted: Callable[[dict[str, Any]], bool]) -> None:
        """Delete the records read at the start that are not wanted."""
        self.records = [record for record in self.records if wanted(record)]
        self._file.truncate(0)
        for record in (self._settings, *self.records):
            self.write(record)
