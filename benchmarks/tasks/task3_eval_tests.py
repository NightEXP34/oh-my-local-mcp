"""Independent 14-test evaluation suite for Benchmark Task 3 (taskforge)."""

from __future__ import annotations

from pathlib import Path
import pytest

from taskforge import CycleError, Task, TaskScheduler, TaskStatus, TaskStore, filter_tasks


def test_01_priority_descending_and_tiebreak() -> None:
    sched = TaskScheduler()
    sched.add_task(Task(id="b", title="mid-late", priority=5, created_at=20.0))
    sched.add_task(Task(id="a", title="mid-early", priority=5, created_at=10.0))
    sched.add_task(Task(id="c", title="high", priority=9, created_at=50.0))
    sched.add_task(Task(id="d", title="low", priority=1, created_at=1.0))
    assert [t.id for t in sched.ready_tasks()] == ["c", "a", "b", "d"]


def test_02_tiebreak_by_id_when_same_priority_and_time() -> None:
    sched = TaskScheduler()
    sched.add_task(Task(id="z", title="Z", priority=5, created_at=10.0))
    sched.add_task(Task(id="m", title="M", priority=5, created_at=10.0))
    assert [t.id for t in sched.ready_tasks()] == ["m", "z"]


def test_03_dependency_unblocking() -> None:
    sched = TaskScheduler()
    sched.add_task(Task(id="t1", title="First", priority=1))
    sched.add_task(Task(id="t2", title="Second", priority=10, dependencies=["t1"]))
    assert [t.id for t in sched.ready_tasks()] == ["t1"]
    sched.mark_done("t1")
    assert [t.id for t in sched.ready_tasks()] == ["t2"]


def test_04_missing_dependency_stays_blocked() -> None:
    sched = TaskScheduler()
    sched.add_task(Task(id="orphan", title="Waiting", dependencies=["nonexistent"]))
    assert sched.ready_tasks() == []


def test_05_self_cycle_rejected() -> None:
    sched = TaskScheduler()
    with pytest.raises(CycleError):
        sched.add_task(Task(id="self", title="Loop", dependencies=["self"]))


def test_06_three_node_cycle_rejected_without_corrupting_state() -> None:
    sched = TaskScheduler()
    sched.add_task(Task(id="a", title="A", dependencies=["b"]))
    sched.add_task(Task(id="b", title="B", dependencies=["c"]))
    with pytest.raises(CycleError):
        sched.add_task(Task(id="c", title="C", dependencies=["a"]))
    # Rejected task must NOT have been inserted
    assert sched.get_task("c") is None


def test_07_four_node_cycle_rejected() -> None:
    sched = TaskScheduler()
    sched.add_task(Task(id="n1", title="1", dependencies=["n2"]))
    sched.add_task(Task(id="n2", title="2", dependencies=["n3"]))
    sched.add_task(Task(id="n3", title="3", dependencies=["n4"]))
    with pytest.raises(CycleError):
        sched.add_task(Task(id="n4", title="4", dependencies=["n1"]))


def test_08_ttl_expiration_pending_and_boundary() -> None:
    t_pending = Task(id="p", title="P", created_at=100.0, ttl_seconds=10.0)
    assert t_pending.is_expired(105.0) is False
    assert t_pending.is_expired(110.0) is False  # boundary: not strictly past ttl
    assert t_pending.is_expired(110.1) is True

    sched = TaskScheduler()
    sched.add_task(t_pending)
    sched.add_task(Task(id="no_ttl", title="Forever", created_at=0.0, ttl_seconds=None))
    assert [t.id for t in sched.ready_tasks(now=200.0)] == ["no_ttl"]


def test_09_store_creates_nested_dirs_and_roundtrips_all_fields(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "deep" / "nested" / "db.json")
    tasks = [
        Task(
            id="x1",
            title="Build",
            priority=7,
            status=TaskStatus.DONE,
            dependencies=["x0"],
            tags=["ci", "release"],
            created_at=123.5,
            ttl_seconds=60.0,
        ),
        Task(id="x2", title="Ship", priority=3, tags=[], dependencies=["x1"], created_at=124.0),
    ]
    store.save(tasks)
    loaded = store.load()
    assert len(loaded) == 2
    assert loaded[0].to_dict() == tasks[0].to_dict()
    assert loaded[1].to_dict() == tasks[1].to_dict()


def test_10_query_status_tags_and_min_priority() -> None:
    tasks = [
        Task(id="1", title="A", priority=2, tags=["api", "v2"], created_at=30.0),
        Task(id="2", title="B", priority=8, tags=["api", "v2", "urgent"], created_at=10.0),
        Task(id="3", title="C", priority=9, status=TaskStatus.DONE, tags=["api", "v2"], created_at=5.0),
        Task(id="4", title="D", priority=10, tags=["api"], created_at=1.0),
    ]
    res = filter_tasks(tasks, "status=pending tag=api tag=v2 min_priority=5")
    assert [t.id for t in res] == ["2"]


def test_11_query_sort_and_limit() -> None:
    tasks = [
        Task(id="a", title="A", priority=3, created_at=50.0),
        Task(id="b", title="B", priority=9, created_at=40.0),
        Task(id="c", title="C", priority=6, created_at=10.0),
    ]
    assert [t.id for t in filter_tasks(tasks, "sort=priority limit=2")] == ["b", "c"]
    assert [t.id for t in filter_tasks(tasks, "sort=created_at limit=2")] == ["c", "b"]


def test_12_query_include_expired_flag() -> None:
    tasks = [
        Task(id="old", title="Old", created_at=0.0, ttl_seconds=10.0),
        Task(id="new", title="New", created_at=95.0, ttl_seconds=20.0),
    ]
    assert [t.id for t in filter_tasks(tasks, "", now=100.0)] == ["new"]
    assert [t.id for t in filter_tasks(tasks, "include_expired=true", now=100.0)] == ["old", "new"]


def test_13_query_invalid_inputs_raise_value_error() -> None:
    for bad in ("notakeyval", "unknown_key=1", "status=bogus", "min_priority=abc", "limit=0", "limit=-2", "sort=title", "include_expired=maybe"):
        with pytest.raises(ValueError, match=".*"):
            filter_tasks([], bad)


def test_14_mark_done_unknown_raises_key_error() -> None:
    sched = TaskScheduler()
    with pytest.raises(KeyError):
        sched.mark_done("missing")
