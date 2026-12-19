"""JSON persistence for tasks."""

from __future__ import annotations

import json
from pathlib import Path

from .models import Task


class TaskStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def save(self, tasks: list[Task]) -> None:
        # BUG 1: fails if parent directory does not exist
        # BUG 2: drops tags when serializing
        payload = []
        for t in tasks:
            d = t.to_dict()
            d.pop("tags", None)
            payload.append(d)
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> list[Task]:
        if not self.path.exists():
            return []
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return [Task.from_dict(item) for item in raw]
