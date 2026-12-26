"""Isolated Sandboxed IDE environment for local LLM coding agents."""

from __future__ import annotations

import asyncio
import difflib
import fnmatch
import hashlib
import os
import re
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_RG_BIN = shutil.which("rg")


DEFAULT_IGNORE_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        "dist",
        "build",
        "target",
        ".next",
        ".nuxt",
        ".cache",
        ".idea",
        ".vscode",
    }
)


@dataclass
class CommandResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False

    def format(self, max_chars: int = 12_000) -> str:
        parts = [f"exit_code: {self.exit_code}"]
        if self.timed_out:
            parts.append("status: TIMED OUT")
        stdout = self.stdout
        if self.exit_code != 0 and len(stdout) > max_chars:
            idx = -1
            for marker in ("=== FAILURES ===", "=== ERRORS ===", "FAIL:"):
                pos = stdout.find(marker)
                if pos > 0 and (idx == -1 or pos < idx):
                    idx = pos
            if idx > 0:
                stdout = stdout[:600] + "\n...\n" + stdout[idx:]
        if stdout.strip():
            parts.append(f"stdout:\n{stdout}")
        if self.stderr.strip():
            parts.append(f"stderr:\n{self.stderr}")
        if not self.stdout.strip() and not self.stderr.strip():
            parts.append("(no output)")
        joined = "\n".join(parts)
        if len(joined) > max_chars:
            half = max_chars // 2
            joined = (
                joined[:half]
                + f"\n... [TRUNCATED {len(joined) - max_chars} chars] ...\n"
                + joined[-half:]
            )
        return joined


@dataclass
class SandboxDiff:
    created: list[str]
    modified: list[str]
    deleted: list[str]
    unified_diff: str
    file_contents: dict[str, str]
    stat_summary: str = ""


class SandboxIDE:
    """
    Isolated temporary workspace with built-in IDE tools for a local LLM.

    Never mutates the original source workspace. Copies the target workspace (or selected paths)
    into a temporary directory, jails all file operations to that directory, runs commands inside
    it, and computes exact unified diffs at the end.
    """

    def __init__(
        self,
        *,
        source_path: str | None = None,
        include_paths: list[str] | None = None,
        max_file_bytes: int = 512_000,
        max_output_chars: int = 12_000,
        default_command_timeout: int = 45,
        keep_sandbox: bool = False,
    ) -> None:
        self.source_path = Path(source_path).expanduser().resolve() if source_path else None
        self.include_paths = include_paths
        self.max_file_bytes = max_file_bytes
        self.max_output_chars = max_output_chars
        self.default_command_timeout = default_command_timeout
        self.keep_sandbox = keep_sandbox

        self._temp_root = Path(tempfile.mkdtemp(prefix="oh-my-local-mcp-"))
        self.workspace = self._temp_root / "workspace"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self._extra_path_bins: list[str] = []
        self._baseline_meta: dict[str, tuple[int, int, str]] = {}
        self._baseline_backup = self._temp_root / ".baseline_orig"

        self._stage_source()
        self._snapshot_baseline()

    def _stage_source(self) -> None:
        if not self.source_path:
            return
        if not self.source_path.exists():
            raise FileNotFoundError(f"Workspace path does not exist: {self.source_path}")

        if self.source_path.is_file():
            shutil.copy2(self.source_path, self.workspace / self.source_path.name)
            return

        # Expose source project's .venv/bin and node_modules/.bin via PATH (read-only) so tests run.
        for bin_rel in (".venv/bin", "venv/bin", "node_modules/.bin"):
            candidate = self.source_path / bin_rel
            if candidate.is_dir():
                self._extra_path_bins.append(str(candidate))

        if self.include_paths:
            for rel in self.include_paths:
                src = (self.source_path / rel).resolve()
                try:
                    src.relative_to(self.source_path)
                except ValueError as exc:
                    raise ValueError(f"include_path escapes workspace: {rel}") from exc
                if not src.exists():
                    continue
                dst = self.workspace / rel
                if src.is_dir():
                    self._copy_tree(src, dst)
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                # P0.6a: auto-include ancestor __init__.py files so staged packages stay importable.
                self._include_ancestor_init(rel)
        else:
            staged = False
            if (self.source_path / ".git").exists() and shutil.which("git"):
                try:
                    proc = subprocess.run(
                        [
                            "git",
                            "-C",
                            str(self.source_path),
                            "ls-files",
                            "--cached",
                            "--others",
                            "--exclude-standard",
                            "-z",
                        ],
                        capture_output=True,
                        timeout=10,
                        check=False,
                    )
                except (OSError, subprocess.SubprocessError):
                    proc = None
                if proc is not None and proc.returncode == 0:
                    for rel in proc.stdout.decode("utf-8", errors="replace").split("\0"):
                        if not rel:
                            continue
                        parts = rel.split("/")
                        if any(part in DEFAULT_IGNORE_DIRS for part in parts):
                            continue
                        src = self.source_path / rel
                        if src.is_symlink() or not src.is_file():
                            continue
                        dst = self.workspace / rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            shutil.copy2(src, dst)
                        except OSError:
                            continue
                    staged = True
            if not staged:
                self._copy_tree(self.source_path, self.workspace)

    def _include_ancestor_init(self, rel: str) -> None:
        """Copy ancestor __init__.py files from source into the workspace (P0.6a)."""
        if not self.source_path:
            return
        rel_path = Path(rel)
        # Walk parent directories of rel up to (but excluding) the workspace root.
        parents = list(rel_path.parents)
        # parents includes the path itself for dirs; skip the rel itself if it's a file.
        for parent in parents:
            if parent == Path("."):
                break
            init_src = self.source_path / parent / "__init__.py"
            init_dst = self.workspace / parent / "__init__.py"
            if init_src.is_file() and not init_dst.exists():
                init_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(init_src, init_dst)

    def _copy_tree(self, src_dir: Path, dst_dir: Path) -> None:
        dst_dir.mkdir(parents=True, exist_ok=True)
        for root, dirs, files in os.walk(src_dir):
            dirs[:] = [d for d in dirs if d not in DEFAULT_IGNORE_DIRS]
            rel_root = Path(root).relative_to(src_dir)
            target_dir = dst_dir / rel_root
            target_dir.mkdir(parents=True, exist_ok=True)
            for fname in files:
                src_file = Path(root) / fname
                if src_file.is_symlink():
                    continue
                dst_file = target_dir / fname
                try:
                    shutil.copy2(src_file, dst_file)
                except OSError:
                    continue

    def _iter_workspace_files(self) -> list[Path]:
        result: list[Path] = []
        for root, dirs, files in os.walk(self.workspace):
            dirs[:] = sorted(d for d in dirs if d not in DEFAULT_IGNORE_DIRS)
            for fname in sorted(files):
                p = Path(root) / fname
                if not p.is_symlink():
                    result.append(p)
        return result

    def _snapshot_baseline(self) -> None:
        self._baseline_meta.clear()
        for p in self._iter_workspace_files():
            rel = p.relative_to(self.workspace).as_posix()
            try:
                st = p.stat()
                with p.open("rb") as f:
                    sha = hashlib.file_digest(f, "sha256").hexdigest()
            except OSError:
                continue
            self._baseline_meta[rel] = (st.st_size, st.st_mtime_ns, sha)

    def _backup_original(self, target: Path) -> None:
        rel = target.relative_to(self.workspace).as_posix()
        if rel not in self._baseline_meta:
            return
        backup = self._baseline_backup / rel
        if backup.exists() or not target.is_file():
            return
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, backup)

    def _read_baseline_bytes(self, rel: str) -> bytes:
        backup = self._baseline_backup / rel
        if backup.is_file():
            return backup.read_bytes()
        if self.source_path is None:
            return b""
        if self.source_path.is_file() and rel == self.source_path.name:
            return self.source_path.read_bytes()
        if self.source_path.is_dir():
            src = self.source_path / rel
            if src.is_file():
                return src.read_bytes()
        return b""

    def _resolve(self, rel_path: str) -> Path:
        raw = rel_path.strip()
        if not raw:
            return self.workspace
        candidate = Path(raw)
        if candidate.is_absolute():
            # Allow paths that already point inside self.workspace, reject anything outside.
            resolved = candidate.resolve()
        else:
            resolved = (self.workspace / candidate).resolve()
        try:
            resolved.relative_to(self.workspace)
        except ValueError as exc:
            raise ValueError(f"Path '{rel_path}' escapes the sandbox workspace.") from exc
        return resolved

    # ------------------------------------------------------------------
    # Built-in IDE Tools
    # ------------------------------------------------------------------

    def list_files(self, path: str = ".", max_depth: int = 4) -> str:
        target = self._resolve(path)
        if not target.exists():
            return f"Error: Path not found: {path}"
        if target.is_file():
            return target.relative_to(self.workspace).as_posix()

        lines: list[str] = []
        base_depth = len(target.parts)
        for root, dirs, files in os.walk(target):
            root_path = Path(root)
            depth = len(root_path.parts) - base_depth
            dirs[:] = sorted(d for d in dirs if d not in DEFAULT_IGNORE_DIRS)
            if depth >= max_depth:
                dirs[:] = []
            rel_dir = root_path.relative_to(self.workspace).as_posix()
            if rel_dir != ".":
                lines.append(f"{rel_dir}/")
            for fname in sorted(files):
                rel_file = (root_path / fname).relative_to(self.workspace).as_posix()
                lines.append(rel_file)
            if len(lines) >= 300:
                lines.append("... [truncated at 300 entries]")
                break
        return "\n".join(lines) if lines else "(empty workspace)"

    def read_file(self, path: str, start_line: int = 1, end_line: int = 250) -> str:
        target = self._resolve(path)
        if not target.is_file():
            return f"Error: File not found: {path}"
        raw = target.read_bytes()
        if b"\x00" in raw[:8192]:
            return f"Error: '{path}' appears to be a binary file ({len(raw)} bytes)."
        if len(raw) > self.max_file_bytes:
            raw = raw[: self.max_file_bytes]
        text = raw.decode("utf-8", errors="replace")
        all_lines = text.splitlines()
        total = len(all_lines)
        start = max(1, start_line)
        end = min(total, max(start, end_line))
        if total == 0:
            return f"{path} (0 lines, empty file)"
        numbered = [f"{i:4d} | {all_lines[i - 1]}" for i in range(start, end + 1)]
        header = f"File: {path} (showing lines {start}-{end} of {total})"
        return header + "\n" + "\n".join(numbered)

    def write_file(self, path: str, content: str) -> str:
        target = self._resolve(path)
        self._backup_original(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        line_count = len(content.splitlines())
        rel = target.relative_to(self.workspace).as_posix()
        return f"Wrote {rel} ({line_count} lines, {len(content.encode('utf-8'))} bytes)."

    def edit_file(
        self,
        path: str,
        old_text: str = "",
        new_text: str = "",
        replace_all: bool = False,
        edits: list[dict[str, Any]] | None = None,
    ) -> str:
        target = self._resolve(path)
        if not target.is_file():
            return f"Error: File not found: {path}"
        self._backup_original(target)
        content = target.read_text(encoding="utf-8", errors="replace")
        rel = target.relative_to(self.workspace).as_posix()

        if edits is not None:
            # P0.5: atomic multi-edit — validate all edits in memory, write once.
            if not edits:
                return "Error: edits list is empty."
            updated = content
            total_replacements = 0
            for idx, edit in enumerate(edits):
                e_old = edit.get("old_text", "")
                e_new = edit.get("new_text", "")
                e_replace_all = bool(edit.get("replace_all", False))
                if not e_old:
                    return f"Error: edit #{idx} has empty old_text; no changes were applied."
                count = updated.count(e_old)
                if count == 0:
                    return (
                        f"Error: edit #{idx} old_text not found in {path}; "
                        "no changes were applied."
                    )
                if count > 1 and not e_replace_all:
                    return (
                        f"Error: edit #{idx} old_text matched {count} times in {path}; "
                        "no changes were applied. Provide more context or set replace_all=true."
                    )
                if e_replace_all:
                    updated = updated.replace(e_old, e_new)
                    total_replacements += count
                else:
                    updated = updated.replace(e_old, e_new, 1)
                    total_replacements += 1
            target.write_text(updated, encoding="utf-8")
            return (
                f"Edited {rel}: applied {len(edits)} edit(s) "
                f"({total_replacements} replacement(s))."
            )

        if not old_text:
            return "Error: old_text must not be empty."
        count = content.count(old_text)
        if count == 0:
            return (
                f"Error: old_text not found in {path}. "
                "Use read_file to inspect exact lines and whitespace before editing."
            )
        if count > 1 and not replace_all:
            return (
                f"Error: old_text matched {count} times in {path}. "
                "Provide more surrounding context to make it unique, or set replace_all=true."
            )
        updated = content.replace(old_text, new_text) if replace_all else content.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        replaced = count if replace_all else 1
        return f"Edited {rel}: replaced {replaced} occurrence(s)."

    def delete_file(self, path: str) -> str:
        target = self._resolve(path)
        if not target.exists():
            return f"Error: File not found: {path}"
        if target.is_dir():
            return f"Error: '{path}' is a directory; delete_file only removes files."
        rel = target.relative_to(self.workspace).as_posix()
        self._backup_original(target)
        target.unlink()
        return f"Deleted {rel}."

    def grep_search(
        self,
        pattern: str,
        path: str = ".",
        file_glob: str | None = None,
        max_results: int = 60,
    ) -> str:
        target = self._resolve(path)
        if not target.exists():
            return f"Error: Path not found: {path}"
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return f"Error: Invalid regex '{pattern}': {exc}"

        if _RG_BIN is not None:
            rg_out = self._grep_with_rg(pattern, target, file_glob, max_results)
            if rg_out is not None:
                return rg_out

        files_to_search = [target] if target.is_file() else [
            p for p in self._iter_workspace_files() if target in p.parents or p == target
        ]

        matches: list[str] = []
        for fpath in files_to_search:
            rel = fpath.relative_to(self.workspace).as_posix()
            if file_glob and not fnmatch.fnmatch(fpath.name, file_glob) and not fnmatch.fnmatch(rel, file_glob):
                continue
            try:
                raw = fpath.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:4096] or len(raw) > self.max_file_bytes:
                continue
            text = raw.decode("utf-8", errors="replace")
            for idx, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel}:{idx}: {line.rstrip()}")
                    if len(matches) >= max_results:
                        matches.append(f"... [truncated at {max_results} matches]")
                        return "\n".join(matches)
        return "\n".join(matches) if matches else f"No matches for '{pattern}'."

    def _grep_with_rg(
        self,
        pattern: str,
        target: Path,
        file_glob: str | None,
        max_results: int,
    ) -> str | None:
        """Run ripgrep; return formatted output, or None to fall back to pure Python."""
        cmd = [
            _RG_BIN,
            "--line-number",
            "--no-heading",
            "--color=never",
            "--with-filename",
            "--no-ignore",
            "--hidden",
            "--max-filesize",
            str(self.max_file_bytes),
        ]
        for d in sorted(DEFAULT_IGNORE_DIRS):
            cmd.extend(["-g", f"!{d}/**"])
        if file_glob:
            cmd.extend(["-g", file_glob])
        cmd += ["--sort", "path", "--", pattern, str(target)]
        try:
            proc = subprocess.run(cmd, capture_output=True, cwd=str(self.workspace), timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode == 2:
            return None
        lines = proc.stdout.decode("utf-8", errors="replace").splitlines()
        matches: list[str] = []
        truncated = False
        for line in lines:
            rel, _, rest = line.partition(":")
            lineno, _, text = rest.partition(":")
            if not lineno.isdigit():
                continue
            try:
                rel = Path(rel).resolve().relative_to(self.workspace).as_posix()
            except ValueError:
                pass
            matches.append(f"{rel}:{lineno}: {text.rstrip()}")
            if len(matches) >= max_results:
                truncated = True
                break
        if truncated:
            matches.append(f"... [truncated at {max_results} matches]")
        return "\n".join(matches) if matches else f"No matches for '{pattern}'."

    async def run_command(self, command: str, timeout_seconds: int | None = None) -> CommandResult:
        timeout = timeout_seconds or self.default_command_timeout
        env = os.environ.copy()
        if self._extra_path_bins:
            env["PATH"] = os.pathsep.join(self._extra_path_bins + [env.get("PATH", "")])
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        # P0.6b: ensure sandbox workspace packages shadow any editable-install .pth entries.
        # P0.1: also prepend workspace/src so src/-layout editable installs are shadowed too.
        pythonpath_parts: list[str] = []
        src_dir = self.workspace / "src"
        if src_dir.is_dir():
            pythonpath_parts.append(str(src_dir))
        pythonpath_parts.append(str(self.workspace))
        existing_pythonpath = env.get("PYTHONPATH", "")
        if existing_pythonpath:
            pythonpath_parts.append(existing_pythonpath)
        env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(self.workspace),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout_b, stderr_b = await proc.communicate()

        return CommandResult(
            command=command,
            exit_code=proc.returncode if proc.returncode is not None else -1,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
        )

    # ------------------------------------------------------------------
    # Diff & Cleanup
    # ------------------------------------------------------------------

    def compute_diff(self, include_full_files: bool = False) -> SandboxDiff:
        current_keys: set[str] = set()
        modified: list[str] = []
        for p in self._iter_workspace_files():
            rel = p.relative_to(self.workspace).as_posix()
            current_keys.add(rel)
            base = self._baseline_meta.get(rel)
            if base is None:
                continue
            base_size, base_mtime_ns, base_sha = base
            try:
                st = p.stat()
            except OSError:
                continue
            if (st.st_size, st.st_mtime_ns) == (base_size, base_mtime_ns):
                if (self._baseline_backup / rel).exists():
                    pass
                else:
                    continue
            try:
                with p.open("rb") as f:
                    sha = hashlib.file_digest(f, "sha256").hexdigest()
            except OSError:
                continue
            if sha != base_sha:
                modified.append(rel)
        modified.sort()

        baseline_keys = set(self._baseline_meta.keys())
        created = sorted(current_keys - baseline_keys)
        deleted = sorted(baseline_keys - current_keys)

        diff_chunks: list[str] = []
        file_contents: dict[str, str] = {}
        stat_lines: list[str] = []
        total_insertions = 0
        total_deletions = 0

        for rel in created + modified + deleted:
            old_bytes = self._read_baseline_bytes(rel)
            new_path = self.workspace / rel
            new_bytes = new_path.read_bytes() if new_path.is_file() else b""
            if b"\x00" in old_bytes[:4096] or b"\x00" in new_bytes[:4096]:
                diff_chunks.append(f"Binary file {rel} changed ({len(old_bytes)} -> {len(new_bytes)} bytes)")
                continue

            old_text = old_bytes.decode("utf-8", errors="replace")
            new_text = new_bytes.decode("utf-8", errors="replace")

            if include_full_files and rel in (created + modified):
                file_contents[rel] = new_text

            fromfile = "/dev/null" if rel in created else f"a/{rel}"
            tofile = "/dev/null" if rel in deleted else f"b/{rel}"
            lines = list(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=fromfile,
                    tofile=tofile,
                )
            )
            if lines:
                header = f"diff --git a/{rel} b/{rel}\n"
                diff_chunks.append(header + "".join(lines).rstrip("\n"))

            # P0.1: compact git-stat-like summary line.
            insertions = sum(1 for ln in lines if ln.startswith("+") and not ln.startswith("+++"))
            deletions = sum(1 for ln in lines if ln.startswith("-") and not ln.startswith("---"))
            total_insertions += insertions
            total_deletions += deletions
            stat_lines.append(f"{rel} | +{insertions} -{deletions}")

        changed_count = len(created) + len(modified) + len(deleted)
        stat_lines.append(
            f"{changed_count} file(s) changed, {total_insertions} insertion(s)(+), "
            f"{total_deletions} deletion(s)(-)"
        )

        return SandboxDiff(
            created=created,
            modified=modified,
            deleted=deleted,
            unified_diff="\n\n".join(diff_chunks),
            file_contents=file_contents,
            stat_summary="\n".join(stat_lines),
        )

    def baseline_hashes(self, paths: list[str] | set[str] | None = None) -> dict[str, str]:
        """SHA-256 hashes of the baseline snapshot, keyed by workspace-relative path."""
        return {
            rel: sha
            for rel, (_, _, sha) in self._baseline_meta.items()
            if paths is None or rel in paths
        }

    def detach_temp_root(self) -> Path:
        """Prevent cleanup() from deleting the temp root and return it (for staged runs)."""
        self.keep_sandbox = True
        return self._temp_root

    def cleanup(self) -> None:
        if not self.keep_sandbox and self._temp_root.exists():
            shutil.rmtree(self._temp_root, ignore_errors=True)
