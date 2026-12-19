"""Public starter tests for taskforge."""

from __future__ import annotations

from pathlib import Path
import pytest

from taskforge import CycleError, Task, TaskScheduler, TaskStatus, TaskStore, filter_tasks


def test_ready_tasks_priority_and_dependencies() -> None:
    sched = TaskScheduler()
    sched.add_task(Task(id="a", title="low", priority=1, created_at=1.0))
    sched.add_task(Task(id="b", title="high", priority=10, created_at=2.0))
    sched.add_task(Task(id="c", title="blocked", priority=20, dependencies=["b"], created_at=0.5))

    ready = sched.ready_tasks()
    assert [t.id for t in ready] == ["b", "a"]

    sched.mark_done("b")
    ready2 = sched.ready_tasks()
    assert [t.id for t in ready2] == ["c", "a"]


def test_cycle_detection_three_nodes() -> None:
    sched = TaskScheduler()
    sched.add_task(Task(id="a", title="A", dependencies=["b"]))
    sched.add_task(Task(id="b", title="B", dependencies=["c"]))
    with pytest.raises(CycleError):
        sched.add_task(Task(id="c", title="C", dependencies=["a"]))


def test_store_roundtrip_creates_dirs_and_preserves_tags(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "nested" / "tasks.json")
    t = Task(id="t1", title="Deploy", priority=5, tags=["ops", "prod"], dependencies=["t0"])
    store.save([t])
    loaded = store.load()
    assert len(loaded) == 1
    assert loaded[0].tags == ["ops", "prod"]
    assert loaded[0].dependencies == ["t0"]


def test_ttl_expiration_filters_pending_tasks() -> None:
    sched = TaskScheduler()
    sched.add_task(Task(id="fresh", title="Fresh", created_at=100.0, ttl_seconds=50.0))
    sched.add_task(Task(id="stale", title="Stale", created_at=10.0, ttl_seconds=20.0))
    ready = sched.ready_tasks(now=120.0)
    assert [t.id for t in ready] == ["fresh"]


def test_query_engine_basic() -> None:
    tasks = [
        Task(id="1", title="A", priority=2, tags=["api", "v2"], created_at=30.0),
        Task(id="2", title="B", priority=8, tags=["api", "v2"], created_at=10.0),
        Task(id="3", title="C", priority=9, status=TaskStatus.DONE, tags=["api", "v2"], created_at=5.0),
    ]
    res = filter_tasks(tasks, "status=pending tag=api tag=v2 min_priority=2 sort=priority limit=1")
    assert [t.id for t in res] == ["2"]


def test_query_engine_invalid_raises() -> None:
    with pytest.raises(ValueError):
        filter_tasks([], "badtoken")
