"""Dependency-aware priority DAG task scheduler."""

from __future__ import annotations

from .models import Task, TaskStatus


class CycleError(ValueError):
    """Raised when adding a task creates a dependency cycle."""


class TaskScheduler:
    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}

    def add_task(self, task: Task) -> None:
        # BUG 1: Only checks direct 2-node cycles, misses self-cycles and 3+ node cycles (A->B->C->A)
        for dep_id in task.dependencies:
            dep = self._tasks.get(dep_id)
            if dep and task.id in dep.dependencies:
                raise CycleError(f"Cycle detected between {task.id} and {dep_id}")
        self._tasks[task.id] = task

    def get_task(self, task_id: str) -> Task | None:
        return self._tasks.get(task_id)

    def all_tasks(self) -> list[Task]:
        return list(self._tasks.values())

    def mark_done(self, task_id: str) -> None:
        if task_id not in self._tasks:
            raise KeyError(f"Unknown task: {task_id}")
        self._tasks[task_id].status = TaskStatus.DONE

    def ready_tasks(self, now: float | None = None) -> list[Task]:
        """
        Return pending, non-expired tasks whose dependencies all exist and are DONE.
        Must be ordered by highest priority first, breaking ties by earliest created_at, then id.
        """
        ready: list[Task] = []
        for task in self._tasks.values():
            if task.status != TaskStatus.PENDING:
                continue
            if now is not None and task.is_expired(now):
                continue
            deps_ok = all(
                (dep_id in self._tasks and self._tasks[dep_id].status == TaskStatus.DONE)
                for dep_id in task.dependencies
            )
            if deps_ok:
                ready.append(task)
        # BUG 2: Sorts ascending by priority instead of highest priority first
        ready.sort(key=lambda t: (t.priority, t.created_at, t.id))
        return ready
