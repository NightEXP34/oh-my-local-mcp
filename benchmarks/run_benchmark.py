"""
Reproducible Head-to-Head Benchmark Harness:
Compares `oh-my-local-mcp` against top public local-LLM MCP servers and a raw OpenAI baseline
on the exact same local LLM endpoint, model, tasks, and automated objective verifiers.

Usage:
  uv run python benchmarks/run_benchmark.py --trials 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
TASK3_TEMPLATE = BENCH_DIR / "tasks" / "task3_repo"
TASK3_EVAL_TESTS = BENCH_DIR / "tasks" / "task3_eval_tests.py"
COMPETITORS_DIR = Path(os.getenv("BENCH_COMPETITORS_DIR", "/tmp/oh-my-local-mcp-bench-repos"))
RESULTS_DIR = BENCH_DIR / "results"
PYTEST_BIN = str(REPO_ROOT / ".venv" / "bin" / "pytest")

sys.path.insert(0, str(BENCH_DIR))
from verifiers import (  # noqa: E402
    VerifyOutcome,
    apply_markdown_file_blocks,
    extract_html,
    verify_task1_breakout,
    verify_task2_voxel3d,
    verify_task3_repo,
)

# ---------------------------------------------------------------------------
# Task Definitions (shared identically across all systems)
# ---------------------------------------------------------------------------

TASK1_SPEC = """Create a complete, self-contained single-file HTML5 Canvas Breakout (Brick Breaker) game.
Requirements:
- Single HTML file with inline <style> and <script> (ZERO external CDN scripts or stylesheets).
- HTML5 <canvas> using Canvas 2D context and requestAnimationFrame loop.
- Paddle controlled by both keyboard (ArrowLeft/ArrowRight or A/D) and mouse movement.
- Ball physics with wall bounce, paddle bounce, and multi-row colored brick grid collision.
- Visible HUD showing score and lives (starting at 3).
- Working Pause toggle (Space or P key) and Restart button.
- Clear Win and Game Over states.
- Must have zero JavaScript syntax errors."""

TASK2_SPEC = """Create a complete, self-contained single-file HTML5 3D Voxel Builder application.
Requirements:
- Single HTML file with inline <style> and <script> (ZERO external CDN libraries such as Three.js).
- Pure Canvas 2D 3D projection math (Math.sin/Math.cos rotation + painter's depth sorting) or raw WebGL with depth test.
- Starter 3D voxel structure of at least 8 colored cubes rendered on load.
- Interactive camera orbit/rotation (mouse drag or buttons) and zoom controls.
- Working Add voxel and Remove/Delete voxel controls.
- Color palette with at least 4 distinct hex colors (e.g. #ef4444, #3b82f6, #22c55e, #eab308).
- Clear/Reset button and live voxel count display.
- Must have zero JavaScript syntax errors."""

TASK3_SPEC = """Fix all bugs and implement the missing query engine in the `taskforge` Python repository so all tests pass:
1. `taskforge/models.py`: Fix `Task.is_expired(now)` so pending tasks expire strictly when `(now - created_at) > ttl_seconds` (not only DONE tasks, and exact boundary `== ttl_seconds` is not expired).
2. `taskforge/store.py`: Fix `TaskStore.save()` to auto-create missing parent directories (`mkdir(parents=True, exist_ok=True)`) and preserve all fields including `tags` and `dependencies`.
3. `taskforge/scheduler.py`:
   - Fix `TaskScheduler.add_task()` cycle detection to detect self-cycles and arbitrary N-node cycles (e.g. A->B->C->A) via DFS/BFS WITHOUT mutating `self._tasks` if a cycle is detected.
   - Fix `TaskScheduler.ready_tasks()` sorting to order by highest `priority` first (`-t.priority`), breaking ties by earliest `created_at` ascending, then `id` ascending.
4. `taskforge/query.py`: Implement `filter_tasks(tasks, query="", *, now=None)` supporting space-separated `key=value` tokens:
   - `status=pending|done`
   - `tag=<name>` (repeatable; task must contain ALL specified tags)
   - `min_priority=<int>`
   - `include_expired=true|false` (default false when `now` is provided)
   - `sort=priority|created_at` (priority descending with tie-break created_at/id; created_at ascending)
   - `limit=<positive int>` (must be >= 1)
   - Raise `ValueError` on malformed tokens (missing '='), unknown keys, or invalid values."""

HTML_NODE_VERIFY_CMD = (
    'python3 -c "'
    "import pathlib, re, subprocess, sys; "
    "files = sorted(pathlib.Path('.').glob('*.html')); "
    "assert files, 'No .html file created'; "
    "html = files[0].read_text(encoding='utf-8'); "
    "scripts = re.findall(r'<script[^>]*>(.*?)</script>', html, re.S|re.I); "
    "assert scripts, 'No <script> tag'; "
    "pathlib.Path('/tmp/_bench_check.js').write_text('\\n;\\n'.join(scripts), encoding='utf-8'); "
    "r = subprocess.run(['node', '--check', '/tmp/_bench_check.js'], capture_output=True, text=True); "
    "sys.exit(r.returncode if r.returncode == 0 else (print(r.stderr) or 1))"
    '"'
)


def _read_task3_bundle(repo_dir: Path) -> tuple[str, list[str]]:
    rel_files = [
        "taskforge/__init__.py",
        "taskforge/models.py",
        "taskforge/store.py",
        "taskforge/scheduler.py",
        "taskforge/query.py",
        "tests/test_public.py",
    ]
    parts: list[str] = []
    abs_paths: list[str] = []
    for rel in rel_files:
        p = repo_dir / rel
        abs_paths.append(str(p))
        parts.append(f"### FILE: {rel}\n```python\n{p.read_text(encoding='utf-8')}\n```")
    return "\n\n".join(parts), abs_paths


def _est_tokens(text: str) -> int:
    return max(0, (len(text) + 3) // 4)


@dataclass
class TrialRecord:
    system: str
    task_id: str
    trial: int
    passed: bool
    score: float
    checks_passed: int
    checks_total: int
    elapsed_seconds: float
    orchestrator_in_tokens_est: int
    orchestrator_out_tokens_est: int
    error: str
    verifier_details: dict[str, Any]


# ---------------------------------------------------------------------------
# System Adapters (all invoking real MCP stdio servers or raw OpenAI API)
# ---------------------------------------------------------------------------

async def _call_mcp_tool(
    params: StdioServerParameters,
    tool_name: str,
    arguments: dict[str, Any],
    timeout_s: float = 240.0,
) -> tuple[str, bool]:
    async def _run() -> tuple[str, bool]:
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                res = await s.call_tool(tool_name, arguments)
                is_err = bool(getattr(res, "is_error", getattr(res, "isError", False)))
                chunks = [getattr(c, "text", str(c)) for c in (res.content or [])]
                return "\n".join(chunks), is_err

    return await asyncio.wait_for(_run(), timeout=timeout_s)


def _extract_pal_content(raw_mcp_text: str) -> str:
    """PAL wraps responses in JSON {"status": ..., "content": ...}."""
    try:
        obj = json.loads(raw_mcp_text)
        if isinstance(obj, dict) and isinstance(obj.get("content"), str):
            return obj["content"]
    except json.JSONDecodeError:
        pass
    return raw_mcp_text


def _extract_vieforge_content(raw_mcp_text: str, db_path: Path, job_id: str) -> str:
    """VieForge stores batch item results in SQLite and returns summary JSON."""
    import sqlite3

    try:
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        # Inspect tables dynamically to pull item output cleanly
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for tbl in tables:
            cols = [r[1] for r in cur.execute(f"PRAGMA table_info({tbl})").fetchall()]
            if "output_json" in cols:
                rows = cur.execute(
                    f"SELECT output_json FROM {tbl} WHERE job_id LIKE ? ORDER BY rowid DESC LIMIT 1",
                    (f"%{job_id}%",),
                ).fetchall()
                if rows and rows[0][0]:
                    parsed = json.loads(rows[0][0])
                    if isinstance(parsed, dict):
                        for k in ("html", "code", "output", "files", "answer"):
                            if k in parsed and parsed[k]:
                                val = parsed[k]
                                return val if isinstance(val, str) else json.dumps(val)
                    return str(rows[0][0])
        conn.close()
    except Exception:
        pass
    return raw_mcp_text


async def run_trial(
    *,
    system: str,
    task_id: str,
    trial: int,
    base_url: str,
    model_id: str,
) -> TrialRecord:
    t0 = time.monotonic()
    work_dir = Path(tempfile.mkdtemp(prefix=f"bench-{system}-{task_id}-t{trial}-"))
    orch_in_text = ""
    orch_out_text = ""
    err_msg = ""

    try:
        # Prepare workspace for Task 3
        task3_repo_copy: Path | None = None
        if task_id == "task3_complex":
            task3_repo_copy = work_dir / "task3_repo"
            shutil.copytree(TASK3_TEMPLATE, task3_repo_copy)

        # Build task prompt
        if task_id == "task1_breakout":
            base_prompt = TASK1_SPEC
            chat_prompt = (
                TASK1_SPEC
                + "\n\nWrite the complete working implementation in full (do not summarize or omit code). "
                + "Return ONLY the complete HTML document inside a single ```html ... ``` code block."
            )
        elif task_id == "task2_voxel3d":
            base_prompt = TASK2_SPEC
            chat_prompt = (
                TASK2_SPEC
                + "\n\nWrite the complete working implementation in full (do not summarize or omit code). "
                + "Return ONLY the complete HTML document inside a single ```html ... ``` code block."
            )
        else:
            assert task3_repo_copy is not None
            bundle_md, task3_abs_paths = _read_task3_bundle(task3_repo_copy)
            base_prompt = TASK3_SPEC
            chat_prompt_with_files = (
                TASK3_SPEC
                + "\n\nWrite the complete working implementation in full (do not summarize or omit code). "
                + "Return every modified file in full using this exact format:\n"
                + "### FILE: taskforge/models.py\n```python\n<complete file>\n```\n\n"
                + "## Repository Files\n\n"
                + bundle_md
            )
            chat_prompt_file_refs = (
                TASK3_SPEC
                + "\n\nWrite the complete working implementation in full (do not summarize or omit code). "
                + "Return every modified file in full using this exact format:\n"
                + "### FILE: taskforge/models.py\n```python\n<complete file>\n```"
            )

        # ------------------------------------------------------------------
        # Dispatch by system
        # ------------------------------------------------------------------
        if system == "oh-my-local-mcp":
            params = StdioServerParameters(
                command=str(REPO_ROOT / ".venv" / "bin" / "oh-my-local-mcp"),
                args=[],
                env={
                    **os.environ,
                    "LOCAL_LLM_BASE_URL": base_url,
                    "LOCAL_LLM_MODEL": model_id,
                    "LOCAL_LLM_TIMEOUT": "180",
                },
            )
            if task_id in ("task1_breakout", "task2_voxel3d"):
                fname = "breakout.html" if task_id == "task1_breakout" else "voxel3d.html"
                args = {
                    "task": f"{base_prompt}\n\nWrite the complete HTML file to `{fname}` and verify it passes the check.",
                    "verify_command": HTML_NODE_VERIFY_CMD,
                    "reasoning_effort": "low",
                    "max_turns": 8,
                    "max_tokens": 8192,
                    "include_full_files": True,
                }
            else:
                args = {
                    "task": base_prompt,
                    "workspace_path": str(task3_repo_copy),
                    "verify_command": f"{PYTEST_BIN} -q",
                    "reasoning_effort": "medium",
                    "max_turns": 12,
                    "max_tokens": 4096,
                    "include_full_files": True,
                }
            orch_in_text = json.dumps(args)
            orch_out_text, is_err = await _call_mcp_tool(params, "local_agent_run", args, timeout_s=240.0)
            if is_err:
                err_msg = f"MCP tool error: {orch_out_text[:300]}"

        elif system == "pal-mcp-server":
            params = StdioServerParameters(
                command=str(COMPETITORS_DIR / "pal-mcp-server" / ".venv" / "bin" / "python"),
                args=[str(COMPETITORS_DIR / "pal-mcp-server" / "server.py")],
                env={
                    **os.environ,
                    "CUSTOM_API_URL": f"{base_url.rstrip('/')}/v1",
                    "CUSTOM_API_KEY": "local",
                    "CUSTOM_MODEL_NAME": model_id,
                    "DEFAULT_MODEL": model_id,
                    "CUSTOM_MODELS_CONFIG_PATH": str(COMPETITORS_DIR / "pal_custom_models.json"),
                    "DISABLED_TOOLS": "clink,apilookup,challenge,consensus,planner,precommit,secaudit,docgen,tracer",
                    "LOG_LEVEL": "ERROR",
                },
            )
            if task_id == "task3_complex":
                # Use PAL's native absolute_file_paths feature so it saves orchestrator context too!
                args = {
                    "prompt": chat_prompt_file_refs,
                    "model": model_id,
                    "working_directory_absolute_path": str(task3_repo_copy),
                    "absolute_file_paths": task3_abs_paths,
                    "temperature": 0.2,
                }
            else:
                args = {
                    "prompt": chat_prompt,
                    "model": model_id,
                    "working_directory_absolute_path": str(work_dir),
                    "temperature": 0.2,
                }
            orch_in_text = json.dumps(args)
            raw_out, is_err = await _call_mcp_tool(params, "chat", args, timeout_s=240.0)
            orch_out_text = _extract_pal_content(raw_out)
            if is_err or '"status":"error"' in raw_out[:120]:
                err_msg = f"PAL error: {raw_out[:300]}"

        elif system == "local-delegate":
            params = StdioServerParameters(
                command=str(COMPETITORS_DIR / "local-delegate" / ".venv" / "bin" / "local-delegate-mcp"),
                args=[],
                env={
                    **os.environ,
                    "LOCAL_DELEGATE_BASE_URL": f"{base_url.rstrip('/')}/v1",
                    "LOCAL_DELEGATE_BACKEND_KIND": "other",
                    "LOCAL_DELEGATE_MODEL_MECHANICAL": model_id,
                    "LOCAL_DELEGATE_MODEL_LONG": model_id,
                    "LOCAL_DELEGATE_MODEL_CODE": model_id,
                    "LOCAL_DELEGATE_TIMEOUT": "180",
                    "LOCAL_DELEGATE_MAX_TOKENS": "8192",
                },
            )
            if task_id == "task3_complex":
                args = {
                    "task": (
                        TASK3_SPEC
                        + "\nWrite the complete working implementation in full. "
                        + "Return every modified file in full using `### FILE: <path>` followed by a ```python code block."
                    ),
                    "input": bundle_md,
                    "output_format": "markdown",
                    "model": model_id,
                }
            else:
                args = {
                    "task": chat_prompt,
                    "input": "Generate the complete self-contained HTML file.",
                    "output_format": "html",
                    "model": model_id,
                }
            orch_in_text = json.dumps(args)
            orch_out_text, is_err = await _call_mcp_tool(params, "local_delegate", args, timeout_s=300.0)
            if is_err:
                err_msg = f"local-delegate error: {orch_out_text[:300]}"

        elif system == "vieforge":
            db_path = work_dir / "vieforge_state.db"
            job_id = f"{task_id}_t{trial}"
            params = StdioServerParameters(
                command=str(COMPETITORS_DIR / "vieforge" / ".venv" / "bin" / "python"),
                args=[str(COMPETITORS_DIR / "vieforge" / "scripts" / "mcp_server.py")],
                env={
                    **os.environ,
                    "TIERFORGE_LLM_BASE_URL": f"{base_url.rstrip('/')}/v1",
                    "TIERFORGE_LLM_MODEL": model_id,
                    "TIERFORGE_STATE_DB": str(db_path),
                    "TIERFORGE_LLM_TIMEOUT": "270",
                },
            )
            if task_id == "task3_complex":
                items = json.dumps([{"id": "1", "text": chat_prompt_with_files}])
                sys_p = (
                    "Return valid JSON with a single key `output` whose string value contains every modified "
                    "file using `### FILE: <path>` followed by a ```python code block."
                )
            else:
                items = json.dumps([{"id": "1", "text": chat_prompt}])
                sys_p = (
                    "Return valid JSON with a single key `output` whose string value is the complete "
                    "self-contained HTML document."
                )
            args = {
                "job_id": job_id,
                "items_json": items,
                "system_prompt": sys_p,
                "required_keys_csv": "output",
                "model": model_id,
                "mock": False,
                "db_path": str(db_path),
                "project_id": "bench",
                "max_chars_per_item": 40000,
            }
            orch_in_text = json.dumps(args)
            raw_out, is_err = await _call_mcp_tool(params, "run_local_batch", args, timeout_s=300.0)
            orch_out_text = _extract_vieforge_content(raw_out, db_path, job_id)
            if is_err or '"failed": 1' in raw_out or '"failed":1' in raw_out:
                err_msg = f"vieforge error: {raw_out[:350]}"

        elif system == "direct-openai":
            prompt_payload = chat_prompt_with_files if task_id == "task3_complex" else chat_prompt
            req_body = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt_payload}],
                "temperature": 0.2,
                "max_tokens": 8192,
                "reasoning_effort": "low" if task_id != "task3_complex" else "medium",
            }
            orch_in_text = prompt_payload
            async with httpx.AsyncClient(timeout=240.0) as hc:
                r = await hc.post(f"{base_url.rstrip('/')}/v1/chat/completions", json=req_body)
                r.raise_for_status()
                data = r.json()
                orch_out_text = (data["choices"][0]["message"].get("content") or "")
        else:
            raise ValueError(f"Unknown system: {system}")

        # ------------------------------------------------------------------
        # Objective Verification
        # ------------------------------------------------------------------
        if task_id == "task1_breakout":
            outcome = verify_task1_breakout(orch_out_text)
        elif task_id == "task2_voxel3d":
            outcome = verify_task2_voxel3d(orch_out_text)
        else:
            assert task3_repo_copy is not None
            written = apply_markdown_file_blocks(task3_repo_copy, orch_out_text)
            outcome = verify_task3_repo(task3_repo_copy, TASK3_EVAL_TESTS, PYTEST_BIN)
            outcome.details["files_extracted"] = written

    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        total = 14 if task_id == "task3_complex" else 10
        outcome = VerifyOutcome(passed=False, score=0.0, checks_passed=0, checks_total=total, details={"exception": err_msg})
    finally:
        elapsed = round(time.monotonic() - t0, 2)
        shutil.rmtree(work_dir, ignore_errors=True)

    return TrialRecord(
        system=system,
        task_id=task_id,
        trial=trial,
        passed=outcome.passed,
        score=outcome.score,
        checks_passed=outcome.checks_passed,
        checks_total=outcome.checks_total,
        elapsed_seconds=elapsed,
        orchestrator_in_tokens_est=_est_tokens(orch_in_text),
        orchestrator_out_tokens_est=_est_tokens(orch_out_text),
        error=err_msg,
        verifier_details=outcome.details,
    )


def summarize_results(records: list[TrialRecord], meta: dict[str, Any]) -> str:
    systems = list(dict.fromkeys(r.system for r in records))
    tasks = list(dict.fromkeys(r.task_id for r in records))

    lines = [
        "# Head-to-Head Benchmark Results",
        "",
        f"- Date (UTC): `{meta['timestamp_utc']}`",
        f"- Local Model: `{meta['model_id']}` (endpoint `{meta['base_url']}`, context `{meta.get('context_length', 'unknown')}`)",
        f"- Trials per task per system: `{meta['trials']}` (uniform across all systems, total runs: `{len(records)}`)",
        "- Methodology: every system ran over its real MCP stdio server (plus a raw OpenAI single-shot baseline) against the exact same local LLM endpoint, tasks, and automated objective verifiers (`node --check` + feature checks for Tasks 1 & 2; an independent 14-test hidden `pytest` suite for Task 3).",
        "",
        "## Overall Summary (All 3 Tasks Combined)",
        "",
        "| System | Pass Rate | Avg Score | Mean Latency (s) | Avg Orch Input Tok | Avg Orch Output Tok |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for sys_name in systems:
        rs = [r for r in records if r.system == sys_name]
        pass_rate = 100.0 * sum(1 for r in rs if r.passed) / len(rs)
        avg_score = 100.0 * statistics.mean(r.score for r in rs)
        mean_lat = statistics.mean(r.elapsed_seconds for r in rs)
        std_lat = statistics.stdev(r.elapsed_seconds for r in rs) if len(rs) > 1 else 0.0
        avg_in = int(round(statistics.mean(r.orchestrator_in_tokens_est for r in rs)))
        avg_out = int(round(statistics.mean(r.orchestrator_out_tokens_est for r in rs)))
        lines.append(
            f"| `{sys_name}` | {pass_rate:.1f}% ({sum(1 for r in rs if r.passed)}/{len(rs)}) | "
            f"{avg_score:.1f}% | {mean_lat:.1f} ± {std_lat:.1f} | {avg_in} | {avg_out} |"
        )

    for task_id in tasks:
        lines.extend(["", f"## Task Breakdown: `{task_id}`", ""])
        lines.append("| System | Pass Rate | Avg Checks | Mean Latency (s) | Avg Orch In Tok | Errors |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for sys_name in systems:
            rs = [r for r in records if r.system == sys_name and r.task_id == task_id]
            if not rs:
                continue
            pass_cnt = sum(1 for r in rs if r.passed)
            avg_chk = statistics.mean(r.checks_passed for r in rs)
            tot_chk = rs[0].checks_total
            mean_lat = statistics.mean(r.elapsed_seconds for r in rs)
            std_lat = statistics.stdev(r.elapsed_seconds for r in rs) if len(rs) > 1 else 0.0
            avg_in = int(round(statistics.mean(r.orchestrator_in_tokens_est for r in rs)))
            err_cnt = sum(1 for r in rs if r.error)
            lines.append(
                f"| `{sys_name}` | {100.0 * pass_cnt / len(rs):.1f}% ({pass_cnt}/{len(rs)}) | "
                f"{avg_chk:.1f}/{tot_chk} | {mean_lat:.1f} ± {std_lat:.1f} | {avg_in} | {err_cnt} |"
            )

    return "\n".join(lines) + "\n"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen4-35b-a3b-iq4_xs")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["oh-my-local-mcp", "pal-mcp-server", "local-delegate", "vieforge", "direct-openai"],
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["task1_breakout", "task2_voxel3d", "task3_complex"],
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Replace matching (system, task_id) records in existing results.json instead of overwriting all.",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / "results.json"
    out_md = BENCH_DIR / "BENCHMARK.md"

    # Fetch model context info from /health
    ctx_len = "unknown"
    try:
        async with httpx.AsyncClient(timeout=5.0) as hc:
            h = (await hc.get(f"{args.base_url.rstrip('/')}/health")).json()
            ctx_len = h.get("max_context", "unknown")
    except Exception:
        pass

    records: list[TrialRecord] = []
    if args.merge and out_json.is_file():
        existing = json.loads(out_json.read_text(encoding="utf-8"))
        replace_pairs = {(s, t) for s in args.systems for t in args.tasks}
        for item in existing.get("trials", []):
            if (item["system"], item["task_id"]) not in replace_pairs:
                records.append(TrialRecord(**item))

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_url": args.base_url,
        "model_id": args.model,
        "context_length": ctx_len,
        "trials": args.trials,
        "systems": ["oh-my-local-mcp", "pal-mcp-server", "local-delegate", "vieforge", "direct-openai"],
        "tasks": ["task1_breakout", "task2_voxel3d", "task3_complex"],
    }

    total_runs = len(args.systems) * len(args.tasks) * args.trials
    done = 0

    for task_id in args.tasks:
        for sys_name in args.systems:
            for trial in range(1, args.trials + 1):
                done += 1
                print(
                    f"[{done}/{total_runs}] task={task_id} system={sys_name} trial={trial}/{args.trials} ...",
                    flush=True,
                )
                rec = await run_trial(
                    system=sys_name,
                    task_id=task_id,
                    trial=trial,
                    base_url=args.base_url,
                    model_id=args.model,
                )
                records.append(rec)
                print(
                    f"   -> passed={rec.passed} score={rec.checks_passed}/{rec.checks_total} "
                    f"time={rec.elapsed_seconds}s orch_in={rec.orchestrator_in_tokens_est} "
                    f"err={rec.error[:80] if rec.error else 'none'}",
                    flush=True,
                )
                # Keep canonical ordering before persisting
                sys_order = {s: i for i, s in enumerate(meta["systems"])}
                task_order = {t: i for i, t in enumerate(meta["tasks"])}
                records.sort(key=lambda r: (task_order.get(r.task_id, 99), sys_order.get(r.system, 99), r.trial))
                out_json.write_text(
                    json.dumps({"meta": meta, "trials": [asdict(r) for r in records]}, indent=2),
                    encoding="utf-8",
                )

    report_md = summarize_results(records, meta)
    out_md.write_text(report_md, encoding="utf-8")
    print("\n=== BENCHMARK COMPLETE ===", flush=True)
    print(report_md, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
