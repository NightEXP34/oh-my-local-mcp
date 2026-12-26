"""Unit tests for SandboxIDE isolation, built-in IDE tools, diffing, and command runner."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from oh_my_local_mcp.sandbox import CommandResult, SandboxIDE


def test_sandbox_isolation_and_ignore_dirs(tmp_path: Path) -> None:
    src = tmp_path / "repo"
    src.mkdir()
    (src / "app.py").write_text("x = 1\n", encoding="utf-8")
    (src / ".git").mkdir()
    (src / ".git" / "config").write_text("secret\n", encoding="utf-8")
    (src / "__pycache__").mkdir()
    (src / "__pycache__" / "app.cpython-314.pyc").write_bytes(b"\x00\x01")

    sb = SandboxIDE(source_path=str(src))
    try:
        listing = sb.list_files()
        assert "app.py" in listing
        assert ".git" not in listing
        assert "__pycache__" not in listing

        # Mutate inside sandbox; source must remain untouched
        res = sb.edit_file("app.py", "x = 1", "x = 42")
        assert "Edited app.py" in res
        assert (src / "app.py").read_text(encoding="utf-8") == "x = 1\n"

        sb.write_file("new_mod.py", "def hi():\n    return 'ok'\n")
        diff = sb.compute_diff(include_full_files=True)
        assert diff.modified == ["app.py"]
        assert diff.created == ["new_mod.py"]
        assert diff.deleted == []
        assert "-x = 1" in diff.unified_diff
        assert "+x = 42" in diff.unified_diff
        assert "new_mod.py" in diff.file_contents
    finally:
        sb.cleanup()
        assert not sb.workspace.exists()


def test_sandbox_path_jail(tmp_path: Path) -> None:
    sb = SandboxIDE()
    try:
        with pytest.raises(ValueError, match="escapes the sandbox"):
            sb.read_file("../outside.txt")
        with pytest.raises(ValueError, match="escapes the sandbox"):
            sb.write_file("/etc/evil.txt", "nope")
        with pytest.raises(ValueError, match="escapes the sandbox"):
            sb.delete_file("../../etc/hosts")
    finally:
        sb.cleanup()


def test_ide_tools_read_edit_grep_delete() -> None:
    sb = SandboxIDE()
    try:
        sb.write_file("src/calc.py", "def add(a, b):\n    return a + b\n\ndef mul(a, b):\n    return a * b\n")
        numbered = sb.read_file("src/calc.py", start_line=1, end_line=3)
        assert "   1 | def add(a, b):" in numbered
        assert "   2 |     return a + b" in numbered

        # Ambiguous edit rejected without replace_all
        err = sb.edit_file("src/calc.py", "return", "RET")
        assert "matched 2 times" in err

        ok = sb.edit_file("src/calc.py", "return a + b", "return int(a) + int(b)")
        assert "Edited src/calc.py" in ok

        grep_out = sb.grep_search(r"def \w+", file_glob="*.py")
        assert "src/calc.py:1: def add(a, b):" in grep_out
        assert "src/calc.py:4: def mul(a, b):" in grep_out

        del_out = sb.delete_file("src/calc.py")
        assert "Deleted src/calc.py" in del_out
        assert "not found" in sb.read_file("src/calc.py").lower()
    finally:
        sb.cleanup()


async def test_sandbox_run_command_and_timeout() -> None:
    sb = SandboxIDE()
    try:
        ok = await sb.run_command("python3 -c 'print(2 + 3)'")
        assert ok.exit_code == 0
        assert ok.stdout.strip() == "5"
        assert not ok.timed_out

        bad = await sb.run_command("python3 -c 'import sys; sys.exit(3)'")
        assert bad.exit_code == 3

        timed = await sb.run_command("python3 -c 'import time; time.sleep(5)'", timeout_seconds=1)
        assert timed.timed_out is True
    finally:
        sb.cleanup()


def test_atomic_multi_edit_success() -> None:
    sb = SandboxIDE()
    try:
        sb.write_file(
            "mod.py",
            "a = 1\nb = 2\nc = 3\nd = 4\n",
        )
        res = sb.edit_file(
            "mod.py",
            edits=[
                {"old_text": "a = 1", "new_text": "a = 10"},
                {"old_text": "b = 2", "new_text": "b = 20"},
                {"old_text": "c = 3", "new_text": "c = 30"},
            ],
        )
        assert "applied 3 edit(s)" in res
        assert "3 replacement(s)" in res
        assert sb.read_file("mod.py").find("a = 10") != -1
        assert "b = 20" in sb.read_file("mod.py")
        assert "c = 30" in sb.read_file("mod.py")
    finally:
        sb.cleanup()


def test_atomic_multi_edit_rollback_on_failure() -> None:
    sb = SandboxIDE()
    try:
        original = "a = 1\nb = 2\nc = 3\n"
        sb.write_file("mod.py", original)
        res = sb.edit_file(
            "mod.py",
            edits=[
                {"old_text": "a = 1", "new_text": "a = 10"},
                {"old_text": "NOT_PRESENT", "new_text": "x"},
                {"old_text": "c = 3", "new_text": "c = 30"},
            ],
        )
        assert res.startswith("Error:")
        assert "#1" in res
        # File must remain unchanged (atomic rollback).
        assert sb.read_file("mod.py").find("a = 10") == -1
        assert "a = 1" in sb.read_file("mod.py")
    finally:
        sb.cleanup()


def test_ancestor_init_auto_include(tmp_path: Path) -> None:
    src = tmp_path / "repo"
    (src / "pkg" / "sub").mkdir(parents=True)
    (src / "__init__.py").write_text("# root\n", encoding="utf-8")
    (src / "pkg" / "__init__.py").write_text("# pkg\n", encoding="utf-8")
    (src / "pkg" / "sub" / "__init__.py").write_text("# sub\n", encoding="utf-8")
    (src / "pkg" / "sub" / "mod.py").write_text("x = 1\n", encoding="utf-8")

    sb = SandboxIDE(source_path=str(src), include_paths=["pkg/sub/mod.py"])
    try:
        listing = sb.list_files()
        assert "pkg/sub/mod.py" in listing
        assert "__init__.py" in listing
        assert "pkg/__init__.py" in listing
        assert "pkg/sub/__init__.py" in listing
    finally:
        sb.cleanup()


async def test_run_command_pythonpath_prepends_workspace() -> None:
    sb = SandboxIDE()
    try:
        res = await sb.run_command("python3 -c \"import os; print(os.environ['PYTHONPATH'])\"")
        assert res.exit_code == 0
        first = res.stdout.strip().split(os.pathsep)[0]
        assert first == str(sb.workspace)
    finally:
        sb.cleanup()


def test_baseline_meta_no_bytes_and_cow_backup(tmp_path: Path) -> None:
    src = tmp_path / "repo"
    src.mkdir()
    (src / "a.py").write_text("x = 1\n", encoding="utf-8")

    sb = SandboxIDE(source_path=str(src))
    try:
        meta = sb._baseline_meta["a.py"]
        assert isinstance(meta, tuple) and len(meta) == 3
        assert isinstance(meta[0], int) and isinstance(meta[1], int) and isinstance(meta[2], str)
        assert not isinstance(meta[2], bytes)

        sb.edit_file("a.py", "x = 1", "x = 42")
        # External mutation of the source file must not affect the diff baseline.
        (src / "a.py").write_text("x = 999\n", encoding="utf-8")
        diff = sb.compute_diff()
        assert diff.modified == ["a.py"]
        assert "-x = 1" in diff.unified_diff
        assert "+x = 42" in diff.unified_diff
        assert "999" not in diff.unified_diff
    finally:
        sb.cleanup()


def test_git_aware_staging(tmp_path: Path) -> None:
    import subprocess

    src = tmp_path / "repo"
    src.mkdir()
    (src / "keep.py").write_text("keep = 1\n", encoding="utf-8")
    (src / "ignored.log").write_text("noise\n", encoding="utf-8")
    (src / ".gitignore").write_text("*.log\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=src, check=True)

    sb = SandboxIDE(source_path=str(src))
    try:
        listing = sb.list_files()
        assert "keep.py" in listing
        assert "ignored.log" not in listing
    finally:
        sb.cleanup()

    # Non-git folder with a dummy .git dir must fall back to full copy.
    src2 = tmp_path / "repo2"
    (src2 / ".git").mkdir(parents=True)
    (src2 / "dummy.txt").write_text("d\n", encoding="utf-8")
    sb2 = SandboxIDE(source_path=str(src2))
    try:
        assert "dummy.txt" in sb2.list_files()
    finally:
        sb2.cleanup()


def test_grep_search_format(tmp_path: Path) -> None:
    sb = SandboxIDE()
    try:
        sb.write_file("src/calc.py", "def add(a, b):\n    return a + b\n")
        out = sb.grep_search(r"def \w+", file_glob="*.py")
        assert out == "src/calc.py:1: def add(a, b):"

        import oh_my_local_mcp.sandbox as mod
        orig = mod._RG_BIN
        mod._RG_BIN = None
        try:
            out2 = sb.grep_search(r"def \w+", file_glob="*.py")
        finally:
            mod._RG_BIN = orig
        assert out2 == out
    finally:
        sb.cleanup()


def test_command_result_format_preserves_failures() -> None:
    stdout = ("PASSED test_ok_" + "x" * 60 + "\n") * 250 + "=== FAILURES ===\nTraceback: boom\n"
    res = CommandResult(command="pytest", exit_code=1, stdout=stdout, stderr="")
    out = res.format(max_chars=12_000)
    assert "=== FAILURES ===" in out
    assert "Traceback: boom" in out


def test_compute_diff_stat_summary(tmp_path: Path) -> None:
    src = tmp_path / "repo"
    src.mkdir()
    (src / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")

    sb = SandboxIDE(source_path=str(src))
    try:
        sb.edit_file("a.py", "x = 1", "x = 42")
        sb.write_file("b.py", "new = True\n")
        diff = sb.compute_diff()
        assert "a.py | +1 -1" in diff.stat_summary
        assert "b.py | +1 -0" in diff.stat_summary
        assert "2 file(s) changed" in diff.stat_summary
        assert "2 insertion(s)(+)" in diff.stat_summary
        assert "1 deletion(s)(-)" in diff.stat_summary
    finally:
        sb.cleanup()
