"""One line of JSON for every request, so you can see later what happened (Notebook 2)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock


class TraceFile:
    """Writes one JSON object per line. Several requests can write at the same time."""

    def __init__(self, path: str | Path):
        """Create the folder of the file if it does not exist."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    def write(self, **values) -> None:
        """Add one line with the time and the given values."""
        line = {"time": datetime.now(UTC).isoformat(timespec="seconds"), **values}
        with self._lock, self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")

    def read(self) -> list[dict]:
        """All lines of the file, the oldest first."""
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]
