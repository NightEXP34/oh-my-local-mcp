"""Objective automated verifiers for all 3 benchmark tasks."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class VerifyOutcome:
    passed: bool
    score: float  # 0.0 .. 1.0
    checks_passed: int
    checks_total: int
    details: dict[str, Any]


def extract_html(raw_text: str) -> str:
    """Extract a single self-contained HTML document from raw model/tool output."""
    text = raw_text
    # If output is an oh-my-local-mcp report with Full File Contents, isolate that section
    # so diff lines prefixed with '+' inside Unified Diff are never matched first.
    if "### Full File Contents" in text:
        text = text.split("### Full File Contents", 1)[1]
        if "### Execution Trace" in text:
            text = text.split("### Execution Trace", 1)[0]

    # Prefer fenced ```html ... ``` block
    m = re.search(r"```html\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Fallback: locate <!DOCTYPE html> ... </html> or <html ... </html>
    m2 = re.search(r"(<!DOCTYPE\s+html.*?</html>|<html\b.*?</html>)", text, re.DOTALL | re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    # Fallback: largest fenced block containing <canvas
    for blk in re.findall(r"```[a-zA-Z]*\s*\n(.*?)```", text, re.DOTALL):
        if "<canvas" in blk.lower():
            return blk.strip()
    return text.strip()


def _check_js_syntax_with_node(html: str) -> tuple[bool, str, int]:
    """Extract all inline <script> blocks and run `node --check` on them."""
    scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, re.DOTALL | re.IGNORECASE)
    combined = "\n;\n".join(s.strip() for s in scripts if s.strip())
    if not combined:
        return False, "No inline <script> block found.", 0

    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
        f.write(combined)
        tmp_js = Path(f.name)
    try:
        proc = subprocess.run(
            ["node", "--check", str(tmp_js)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            return True, "ok", len(combined)
        return False, (proc.stderr or proc.stdout).strip()[:400], len(combined)
    except Exception as exc:
        return False, str(exc), len(combined)
    finally:
        tmp_js.unlink(missing_ok=True)


def verify_task1_breakout(html_text: str) -> VerifyOutcome:
    """Objective verifier for Task 1: Single-file HTML5 Canvas Breakout game."""
    html = extract_html(html_text)
    lower = html.lower()
    js_ok, js_msg, js_len = _check_js_syntax_with_node(html)

    has_external_cdn = bool(
        re.search(r"<(?:script|link)\b[^>]+(?:src|href)=[\"']https?://", html, re.IGNORECASE)
    )

    checks = {
        "valid_html_structure": ("<html" in lower or "<!doctype html" in lower) and "</html>" in lower and "<canvas" in lower,
        "self_contained_no_cdn": not has_external_cdn,
        "js_syntax_valid_node_check": js_ok,
        "canvas_2d_and_raf_loop": ("getcontext" in lower and "2d" in lower and "requestanimationframe" in lower),
        "keyboard_and_mouse_input": ("keydown" in lower and ("mousemove" in lower or "pointermove" in lower)),
        "paddle_ball_bricks_logic": ("paddle" in lower and "ball" in lower and "brick" in lower),
        "score_and_lives_hud": ("score" in lower and ("lives" in lower or "life" in lower)),
        "pause_and_restart": ("pause" in lower and ("restart" in lower or "reset" in lower)),
        "win_or_gameover_state": ("game over" in lower or "gameover" in lower or "win" in lower),
        "nontrivial_js_size": js_len >= 1500,
    }
    passed_cnt = sum(1 for v in checks.values() if v)
    total = len(checks)
    # Must have valid HTML, zero external CDN, passing node --check, and >= 8/10 checks
    hard_ok = checks["valid_html_structure"] and checks["self_contained_no_cdn"] and checks["js_syntax_valid_node_check"]
    passed = hard_ok and passed_cnt >= 8
    return VerifyOutcome(
        passed=passed,
        score=round(passed_cnt / total, 4),
        checks_passed=passed_cnt,
        checks_total=total,
        details={"checks": checks, "js_len": js_len, "js_error": "" if js_ok else js_msg},
    )


def verify_task2_voxel3d(html_text: str) -> VerifyOutcome:
    """Objective verifier for Task 2: Single-file HTML5 3D Voxel Builder (zero external CDN)."""
    html = extract_html(html_text)
    lower = html.lower()
    js_ok, js_msg, js_len = _check_js_syntax_with_node(html)

    has_external_cdn = bool(
        re.search(r"<(?:script|link)\b[^>]+(?:src|href)=[\"']https?://", html, re.IGNORECASE)
    )
    has_3d_math = (
        ("math.sin" in lower and "math.cos" in lower)
        or ("webgl" in lower and ("gl_position" in lower or "vertexshader" in lower))
    )
    has_depth_sort = (
        ".sort(" in lower
        or "depth_test" in lower
        or "zsort" in lower
        or "depth" in lower
    )
    hex_colors = set(re.findall(r"#[0-9a-f]{6}\b", lower))

    checks = {
        "valid_html_structure": ("<html" in lower or "<!doctype html" in lower) and "</html>" in lower and "<canvas" in lower,
        "self_contained_no_cdn": not has_external_cdn,
        "js_syntax_valid_node_check": js_ok,
        "3d_projection_math": has_3d_math,
        "depth_sorting_or_zbuffer": has_depth_sort,
        "camera_orbit_and_zoom": (("rotate" in lower or "yaw" in lower or "angle" in lower or "orbit" in lower) and ("zoom" in lower or "wheel" in lower or "scale" in lower)),
        "add_and_remove_voxels": (("add" in lower or "place" in lower) and ("remove" in lower or "delete" in lower or "erase" in lower)),
        "color_palette_4plus": len(hex_colors) >= 4,
        "clear_reset_and_count": (("clear" in lower or "reset" in lower) and ("count" in lower or ".size" in lower or ".length" in lower)),
        "nontrivial_js_size": js_len >= 1800,
    }
    passed_cnt = sum(1 for v in checks.values() if v)
    total = len(checks)
    hard_ok = checks["valid_html_structure"] and checks["self_contained_no_cdn"] and checks["js_syntax_valid_node_check"]
    passed = hard_ok and passed_cnt >= 8
    return VerifyOutcome(
        passed=passed,
        score=round(passed_cnt / total, 4),
        checks_passed=passed_cnt,
        checks_total=total,
        details={"checks": checks, "js_len": js_len, "hex_colors": len(hex_colors), "js_error": "" if js_ok else js_msg},
    )


def apply_markdown_file_blocks(target_dir: Path, raw_text: str) -> list[str]:
    """
    Parse `### FILE: path/to/file.py` followed by a fenced code block (or `#### `path`` from
    oh-my-local-mcp full files output) and write them into target_dir.
    """
    text = raw_text
    if "### Full File Contents" in text:
        text = text.split("### Full File Contents", 1)[1]
        if "### Execution Trace" in text:
            text = text.split("### Execution Trace", 1)[0]

    written: list[str] = []
    patterns = [
        re.compile(
            r"(?:^|\n)#{2,4}\s+(?:FILE:\s*)?`?([A-Za-z0-9_./-]+\.py)`?\s*\n```[a-zA-Z0-9_-]*\n(.*?)```",
            re.DOTALL,
        ),
    ]
    for pat in patterns:
        for rel_path, content in pat.findall(text):
            rel_path = rel_path.strip().lstrip("./")
            if rel_path.startswith("/") or ".." in rel_path.split("/"):
                continue
            dst = (target_dir / rel_path).resolve()
            try:
                dst.relative_to(target_dir.resolve())
            except ValueError:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
            written.append(rel_path)
    return written


def verify_task3_repo(
    candidate_repo_dir: Path,
    eval_tests_path: Path,
    pytest_bin: str,
) -> VerifyOutcome:
    """Run the independent 14-test evaluation suite against candidate_repo_dir."""
    eval_copy = Path(tempfile.mkdtemp(prefix="task3-eval-"))
    try:
        shutil.copytree(candidate_repo_dir, eval_copy / "repo", dirs_exist_ok=True)
        work = eval_copy / "repo"
        shutil.copy2(eval_tests_path, work / "tests" / "test_eval_hidden.py")
        proc = subprocess.run(
            [pytest_bin, "-v", "--tb=short", "tests/test_eval_hidden.py"],
            cwd=str(work),
            capture_output=True,
            text=True,
            timeout=30,
            env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(work), "PYTHONDONTWRITEBYTECODE": "1"},
        )
        out = proc.stdout + "\n" + proc.stderr
        passed_m = re.search(r"(\d+)\s+passed", out)
        failed_m = re.search(r"(\d+)\s+failed", out)
        error_m = re.search(r"(\d+)\s+error", out)
        n_passed = int(passed_m.group(1)) if passed_m else 0
        n_failed = int(failed_m.group(1)) if failed_m else 0
        n_error = int(error_m.group(1)) if error_m else 0
        total = 14
        return VerifyOutcome(
            passed=(proc.returncode == 0 and n_passed == total),
            score=round(n_passed / total, 4),
            checks_passed=n_passed,
            checks_total=total,
            details={
                "exit_code": proc.returncode,
                "passed": n_passed,
                "failed": n_failed,
                "errors": n_error,
                "output_tail": out[-1200:],
            },
        )
    finally:
        shutil.rmtree(eval_copy, ignore_errors=True)
