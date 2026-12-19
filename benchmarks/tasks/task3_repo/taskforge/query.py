"""Task query engine (needs implementation)."""

from __future__ import annotations

from .models import Task


def filter_tasks(
    tasks: list[Task],
    query: str = "",
    *,
    now: float | None = None,
) -> list[Task]:
    """
    Filter and sort tasks using a space-separated key=value query string.

    Supported keys:
      - status=pending|done
      - tag=<tag_name> (can be repeated; task must contain ALL specified tags)
      - min_priority=<int>
      - include_expired=true|false (default false when `now` is provided)
      - sort=priority|created_at (priority sorts descending; created_at sorts ascending)
      - limit=<positive int>

    Raises ValueError on malformed tokens (missing '='), unknown keys, or invalid values.
    """
    # TODO: Implement query parsing, filtering, sorting, and limit
    return list(tasks)
