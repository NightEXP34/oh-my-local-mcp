"""Unit tests for SandboxIDE isolation, built-in IDE tools, diffing, and command runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from oh_my_local_mcp.sandbox import SandboxIDE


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
