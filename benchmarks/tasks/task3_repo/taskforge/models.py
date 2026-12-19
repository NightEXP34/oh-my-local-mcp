"""Task data model."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    PENDING = "pending"
    DONE = "done"


@dataclass
class Task:
    id: str
    title: str
    priority: int = 1
    status: TaskStatus = TaskStatus.PENDING
    dependencies: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    created_at: float = 0.0
    ttl_seconds: float | None = None

    def is_expired(self, now: float) -> bool:
        if self.ttl_seconds is None:
            return False
        # BUG: uses strictly less-than in wrong direction or fails boundary
        return (now - self.created_at) > self.ttl_seconds and self.status == TaskStatus.DONE

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "priority": self.priority,
            "status": self.status.value,
            "dependencies": list(self.dependencies),
            "tags": list(self.tags),
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        return cls(
            id=str(data["id"]),
            title=str(data["title"]),
            priority=int(data.get("priority", 1)),
            status=TaskStatus(data.get("status", "pending")),
            dependencies=list(data.get("dependencies", [])),
            tags=list(data.get("tags", [])),
            created_at=float(data.get("created_at", 0.0)),
            ttl_seconds=float(data["ttl_seconds"]) if data.get("ttl_seconds") is not None else None,
        )
