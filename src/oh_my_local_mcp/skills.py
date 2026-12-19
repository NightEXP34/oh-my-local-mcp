"""Host-harness skill discovery and direct disk loader for oh-my-local-mcp workers."""

from __future__ import annotations

from pathlib import Path

from .config import Settings


def _candidate_skill_dirs(workspace_path: str | None = None, extra_dirs: tuple[str, ...] = ()) -> list[Path]:
    dirs: list[Path] = []
    if workspace_path:
        ws = Path(workspace_path).expanduser().resolve()
        ws_root = ws if ws.is_dir() else ws.parent
        dirs.extend(
            [
                ws_root / ".agents" / "skills",
                ws_root / ".agent" / "skills",
                ws_root / ".claude" / "skills",
                ws_root / ".cursor" / "skills",
            ]
        )
    for raw in extra_dirs:
        p = Path(raw).expanduser().resolve()
        if p.is_dir():
            dirs.append(p)
    home = Path.home()
    dirs.extend(
        [
            home / ".gemini" / "config" / "skills",
            home / ".agents" / "skills",
            home / ".claude" / "skills",
            home / ".codex" / "skills",
            home / ".cursor" / "skills",
        ]
    )
    seen: set[Path] = set()
    unique: list[Path] = []
    for d in dirs:
        try:
            resolved = d.resolve()
        except OSError:
            continue
        if resolved not in seen and resolved.is_dir():
            seen.add(resolved)
            unique.append(resolved)
    return unique


def discover_available_skills(
    *,
    workspace_path: str | None = None,
    settings: Settings | None = None,
) -> dict[str, str]:
    """Return a map of {skill_name: absolute_SKILL_md_path} found in host-harness skill dirs."""
    extra = settings.skill_dirs if settings else ()
    found: dict[str, str] = {}
    for base in _candidate_skill_dirs(workspace_path=workspace_path, extra_dirs=extra):
        for entry in sorted(base.iterdir()):
            if entry.is_dir():
                skill_file = entry / "SKILL.md"
                if skill_file.is_file() and entry.name not in found:
                    found[entry.name] = str(skill_file.resolve())
    return found


def resolve_skill_path(
    skill_ref: str,
    *,
    workspace_path: str | None = None,
    settings: Settings | None = None,
) -> Path | None:
    """
    Resolve a skill by name (e.g. 'my-style-guide') or explicit file/directory path.
    Priority: explicit path > workspace harness skill dirs > LOCAL_LLM_SKILL_DIRS >
              global harness skill dirs (~/.gemini/config/skills, ~/.agents/skills, ~/.claude/skills, ...).
    """
    raw = skill_ref.strip()
    if not raw:
        return None

    direct = Path(raw).expanduser()
    if direct.is_file():
        return direct.resolve()
    if direct.is_dir() and (direct / "SKILL.md").is_file():
        return (direct / "SKILL.md").resolve()

    extra = settings.skill_dirs if settings else ()
    for base in _candidate_skill_dirs(workspace_path=workspace_path, extra_dirs=extra):
        candidate = base / raw / "SKILL.md"
        if candidate.is_file():
            return candidate.resolve()
        alt = base / raw
        if alt.is_file():
            return alt.resolve()
    return None


def load_skills_prompt(
    skills: list[str] | None,
    *,
    workspace_path: str | None = None,
    settings: Settings | None = None,
    max_bytes_per_skill: int = 32_000,
) -> tuple[str, list[str], list[str]]:
    """
    Load requested skills directly from disk and format them into a prompt section.
    Returns (formatted_prompt_block, loaded_names, missing_refs).
    """
    if not skills:
        return "", [], []

    blocks: list[str] = []
    loaded: list[str] = []
    missing: list[str] = []

    for ref in skills:
        path = resolve_skill_path(ref, workspace_path=workspace_path, settings=settings)
        if path is None:
            missing.append(ref)
            continue
        raw_bytes = path.read_bytes()
        truncated = False
        if len(raw_bytes) > max_bytes_per_skill:
            raw_bytes = raw_bytes[:max_bytes_per_skill]
            truncated = True
        text = raw_bytes.decode("utf-8", errors="replace").strip()
        if text.startswith("---"):
            parts = text.split("---", 2)
            if len(parts) == 3:
                text = parts[2].strip()
        note = "\n[TRUNCATED]" if truncated else ""
        label = path.parent.name if path.name == "SKILL.md" else path.name
        loaded.append(label)
        blocks.append(f"### Active Skill: {label}\n{text}{note}")

    if not blocks:
        return "", loaded, missing

    header = (
        "## Required Skills (Follow Strictly)\n"
        "The orchestrator instructed you to follow the skill guidelines below for this task.\n\n"
    )
    return header + "\n\n".join(blocks), loaded, missing
