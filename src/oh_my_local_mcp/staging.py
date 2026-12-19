"""Zero-Double-Write staging layer: staged sandbox runs applied later via local_agent_apply."""

from __future__ import annotations

import hashlib
import shutil
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StagedRun:
    run_id: str
    source_path: Path | None
    temp_root: Path
    workspace: Path
    created: list[str]
    modified: list[str]
    deleted: list[str]
    baseline_hashes: dict[str, str]
    created_at: float


@dataclass
class ApplyResult:
    run_id: str
    target_path: Path
    applied_created: list[str]
    applied_modified: list[str]
    applied_deleted: list[str]
    conflicts: list[str]
    ok: bool
    message: str


def _sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class StagedRunManager:
    """
    Keeps finished sandbox runs alive (zero double-write) so the orchestrator can
    apply them into the real workspace exactly once via `apply()` / `local_agent_apply`,
    or drop them via `discard()` / `local_agent_discard`.
    """

    def __init__(self, max_runs: int = 10) -> None:
        self.max_runs = max_runs
        self._runs: OrderedDict[str, StagedRun] = OrderedDict()

    def register(
        self,
        source_path: Path | None,
        temp_root: Path,
        workspace: Path,
        created: list[str],
        modified: list[str],
        deleted: list[str],
        baseline_hashes: dict[str, str],
    ) -> StagedRun:
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        run = StagedRun(
            run_id=run_id,
            source_path=source_path,
            temp_root=temp_root,
            workspace=workspace,
            created=list(created),
            modified=list(modified),
            deleted=list(deleted),
            baseline_hashes=dict(baseline_hashes),
            created_at=time.time(),
        )
        self._runs[run_id] = run
        while len(self._runs) > self.max_runs:
            oldest_id, oldest = next(iter(self._runs.items()))
            del self._runs[oldest_id]
            shutil.rmtree(oldest.temp_root, ignore_errors=True)
        return run

    def apply(self, run_id: str, target_path: str | None = None, force: bool = False) -> ApplyResult:
        run = self._runs.get(run_id)
        if run is None:
            return ApplyResult(
                run_id=run_id,
                target_path=Path("."),
                applied_created=[],
                applied_modified=[],
                applied_deleted=[],
                conflicts=[],
                ok=False,
                message=f"Unknown or expired run_id: {run_id}",
            )

        if target_path is not None:
            dest = Path(target_path).expanduser().resolve()
        elif run.source_path is not None:
            dest = run.source_path.parent if run.source_path.is_file() else run.source_path
        else:
            return ApplyResult(
                run_id=run_id,
                target_path=Path("."),
                applied_created=[],
                applied_modified=[],
                applied_deleted=[],
                conflicts=[],
                ok=False,
                message="No source workspace recorded for this run; provide `target_path` explicitly.",
            )

        # Conflict check: ensure files we modified/deleted still match the sandbox baseline.
        conflicts: list[str] = []
        if not force:
            for rel in run.modified + run.deleted:
                current = dest / rel
                baseline = run.baseline_hashes.get(rel)
                if not current.exists():
                    conflicts.append(f"{rel}: file is missing in the target workspace (expected baseline)")
                    continue
                if baseline is not None and _sha256_of(current) != baseline:
                    conflicts.append(f"{rel}: file was modified externally since the sandbox baseline")

        if conflicts:
            return ApplyResult(
                run_id=run_id,
                target_path=dest,
                applied_created=[],
                applied_modified=[],
                applied_deleted=[],
                conflicts=conflicts,
                ok=False,
                message=(
                    f"Apply aborted: {len(conflicts)} conflict(s) detected in {dest}. "
                    "No files were changed. Re-run the task or use force=True to overwrite."
                ),
            )

        # Apply created + modified files.
        for rel in run.created + run.modified:
            src = run.workspace / rel
            dst = dest / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        # Apply deletions.
        for rel in run.deleted:
            dst = dest / rel
            if dst.exists():
                dst.unlink()

        # Consume the run and clean up the temp sandbox.
        self._runs.pop(run_id, None)
        shutil.rmtree(run.temp_root, ignore_errors=True)

        applied = []
        if run.created:
            applied.append(f"created {len(run.created)}")
        if run.modified:
            applied.append(f"modified {len(run.modified)}")
        if run.deleted:
            applied.append(f"deleted {len(run.deleted)}")
        summary = ", ".join(applied) if applied else "no changes"
        return ApplyResult(
            run_id=run_id,
            target_path=dest,
            applied_created=list(run.created),
            applied_modified=list(run.modified),
            applied_deleted=list(run.deleted),
            conflicts=[],
            ok=True,
            message=f"Applied {summary} to {dest}.",
        )

    def discard(self, run_id: str | None = None) -> str:
        if run_id is not None:
            run = self._runs.pop(run_id, None)
            if run is None:
                return f"Unknown or expired run_id: {run_id}"
            shutil.rmtree(run.temp_root, ignore_errors=True)
            return f"Discarded staged run '{run_id}' and removed its temp sandbox."
        count = len(self._runs)
        for run in self._runs.values():
            shutil.rmtree(run.temp_root, ignore_errors=True)
        self._runs.clear()
        return f"Discarded all {count} staged run(s) and removed their temp sandboxes."

    def list_staged(self) -> list[dict[str, Any]]:
        now = time.time()
        result: list[dict[str, Any]] = []
        for run in self._runs.values():
            result.append(
                {
                    "run_id": run.run_id,
                    "source_path": str(run.source_path) if run.source_path else None,
                    "created": list(run.created),
                    "modified": list(run.modified),
                    "deleted": list(run.deleted),
                    "age_seconds": round(now - run.created_at, 1),
                }
            )
        return result