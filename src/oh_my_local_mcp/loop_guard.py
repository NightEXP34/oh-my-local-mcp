"""Multi-scale text repetition loop guard (short/medium/long) and output context limiter."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class GuardEvent:
    kind: str  # "loop_short" | "loop_medium" | "loop_long" | "output_limit" | "reasoning_limit"
    channel: str  # "content" | "reasoning"
    detail: str
    repeat_count: int = 0
    unit_len: int = 0
    trim_to: int | None = None


def _alnum_count(text: str) -> int:
    return len(_ALNUM_RE.findall(text))


def _normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _detect_contiguous_tail(
    tail: str,
    *,
    min_unit: int,
    max_unit: int,
    min_repeats: int,
    min_span: int,
    min_alnum: int,
) -> tuple[int, int] | None:
    """
    Detect a contiguous repeating pattern at the very end of `tail`.
    Returns (unit_len, repeat_count) or None.
    """
    n = len(tail)
    if n < max(min_span, min_unit * min_repeats):
        return None

    upper = min(max_unit, n // min_repeats)
    for unit_len in range(min_unit, upper + 1):
        unit = tail[n - unit_len : n]
        # Fast pre-check: immediately preceding slice must match before scanning further
        if tail[n - 2 * unit_len : n - unit_len] != unit:
            continue
        # Count contiguous backward repeats
        repeats = 2
        pos = n - 2 * unit_len
        while pos >= unit_len and tail[pos - unit_len : pos] == unit:
            repeats += 1
            pos -= unit_len
        if repeats >= min_repeats and (repeats * unit_len) >= min_span:
            if _alnum_count(unit) >= min_alnum:
                return unit_len, repeats
    return None


def _detect_medium_frequency(tail: str, *, min_occurrences: int) -> tuple[int, int] | None:
    """
    Detect non-contiguous / oscillating medium-length line or sentence repeats
    within the recent tail window (e.g. A-B-A-B degeneration).
    """
    window = tail[-3200:]
    # Split on newlines or sentence boundaries
    raw_segments = re.split(r"\n+|(?<=[.!?])\s+", window)
    counts: Counter[str] = Counter()
    for seg in raw_segments:
        norm = _normalize_ws(seg)
        if 36 <= len(norm) <= 220 and _alnum_count(norm) >= 16:
            counts[norm] += 1
            if counts[norm] >= min_occurrences:
                return len(norm), counts[norm]
    return None


def _detect_long_blocks(tail: str, *, min_occurrences: int) -> tuple[int, int] | None:
    """
    Detect repeated long blocks (>= 180 chars) within the recent 9,000-char tail,
    counting only non-overlapping occurrences to prevent false positives on sliding matches.
    """
    window = tail[-9000:]
    norm = _normalize_ws(window)
    block_len = 190
    if len(norm) < block_len * min_occurrences:
        return None

    # Map normalized block -> list of start indices
    positions: dict[str, list[int]] = {}
    step = 40
    for start in range(0, len(norm) - block_len + 1, step):
        blk = norm[start : start + block_len]
        if _alnum_count(blk) < 60:
            continue
        prev = positions.get(blk)
        if prev is None:
            positions[blk] = [start]
        else:
            # Count only non-overlapping occurrences
            if start - prev[-1] >= block_len:
                prev.append(start)
                if len(prev) >= min_occurrences:
                    return block_len, len(prev)
    return None


class TextLoopGuard:
    """
    Streaming-friendly multi-scale repetition loop guard and output context limiter.

    Separates visible `content` from `reasoning` (including inline `<think>...</think>` blocks)
    and applies significantly looser thresholds inside reasoning blocks so normal iterative
    self-checking is not falsely aborted.
    """

    def __init__(
        self,
        *,
        max_output_chars: int = 32_000,
        max_reasoning_chars: int = 24_000,
        check_interval_chars: int = 64,
        long_check_interval_chars: int = 448,
    ) -> None:
        self.max_output_chars = max_output_chars
        self.max_reasoning_chars = max_reasoning_chars
        self.check_interval_chars = max(16, check_interval_chars)
        self.long_check_interval_chars = max(16, long_check_interval_chars)

        self._content = ""
        self._reasoning = ""
        self._in_inline_think = False
        self._think_content_start = 0
        self._post_think_start = 0
        self._last_checked_content = 0
        self._last_checked_reasoning = 0
        self._last_long_checked_content = 0
        self._last_long_checked_reasoning = 0

    def feed_reasoning(self, delta: str) -> GuardEvent | None:
        if not delta:
            return None
        self._reasoning += delta
        if self.max_reasoning_chars > 0 and len(self._reasoning) >= self.max_reasoning_chars:
            return GuardEvent(
                kind="reasoning_limit",
                channel="reasoning",
                detail=f"Reasoning output reached limit ({self.max_reasoning_chars} chars).",
                trim_to=self.max_reasoning_chars,
            )
        if len(self._reasoning) - self._last_checked_reasoning >= self.check_interval_chars:
            self._last_checked_reasoning = len(self._reasoning)
            run_long = len(self._reasoning) - self._last_long_checked_reasoning >= self.long_check_interval_chars
            if run_long:
                self._last_long_checked_reasoning = len(self._reasoning)
            return self._check_buffer(
                self._reasoning, channel="reasoning", is_reasoning=True, run_long_blocks=run_long
            )
        return None

    def feed_content(self, delta: str) -> GuardEvent | None:
        if not delta:
            return None
        prev_len = len(self._content)
        self._content += delta

        # Incremental state machine for inline <think>...</think> blocks
        while True:
            if not self._in_inline_think:
                idx = self._content.find("<think>", max(self._post_think_start, prev_len - 6))
                if idx == -1:
                    break
                self._in_inline_think = True
                self._think_content_start = idx + 7
                prev_len = self._think_content_start
            else:
                idx = self._content.find("</think>", max(self._think_content_start, prev_len - 7))
                if idx == -1:
                    break
                self._in_inline_think = False
                self._post_think_start = idx + 8
                prev_len = self._post_think_start

        if self.max_output_chars > 0 and len(self._content) >= self.max_output_chars:
            return GuardEvent(
                kind="output_limit",
                channel="content",
                detail=f"Assistant output reached limit ({self.max_output_chars} chars).",
                trim_to=self.max_output_chars,
            )

        if len(self._content) - self._last_checked_content >= self.check_interval_chars:
            self._last_checked_content = len(self._content)
            run_long = len(self._content) - self._last_long_checked_content >= self.long_check_interval_chars
            if run_long:
                self._last_long_checked_content = len(self._content)
            # If currently inside an inline <think> block, evaluate only the think span with lenient rules
            if self._in_inline_think:
                think_start = self._think_content_start
                return self._check_buffer(
                    self._content[think_start:],
                    channel="reasoning",
                    is_reasoning=True,
                    base_offset=think_start,
                    run_long_blocks=run_long,
                )
            # After </think>, inspect only post-think answer content under normal rules
            check_offset = self._post_think_start
            return self._check_buffer(
                self._content[check_offset:],
                channel="content",
                is_reasoning=False,
                base_offset=check_offset,
                run_long_blocks=run_long,
            )
        return None

    def check_final(self) -> GuardEvent | None:
        """Run one final check on non-streaming or completed buffers."""
        if self._reasoning:
            if self.max_reasoning_chars > 0 and len(self._reasoning) > self.max_reasoning_chars:
                return GuardEvent(
                    kind="reasoning_limit",
                    channel="reasoning",
                    detail=f"Reasoning output exceeded limit ({self.max_reasoning_chars} chars).",
                    trim_to=self.max_reasoning_chars,
                )
            ev = self._check_buffer(self._reasoning, channel="reasoning", is_reasoning=True, run_long_blocks=True)
            if ev:
                return ev
        if self._content:
            if self.max_output_chars > 0 and len(self._content) > self.max_output_chars:
                return GuardEvent(
                    kind="output_limit",
                    channel="content",
                    detail=f"Assistant output exceeded limit ({self.max_output_chars} chars).",
                    trim_to=self.max_output_chars,
                )
            check_offset = self._post_think_start
            return self._check_buffer(
                self._content[check_offset:],
                channel="content",
                is_reasoning=False,
                base_offset=check_offset,
                run_long_blocks=True,
            )
        return None

    def _check_buffer(
        self,
        buf: str,
        *,
        channel: str,
        is_reasoning: bool,
        base_offset: int = 0,
        run_long_blocks: bool = True,
    ) -> GuardEvent | None:
        tail = buf[-9500:]
        tail_offset = base_offset + (len(buf) - len(tail))

        # 1. Short-text contiguous loop (4..32 chars): >=8x normal, >=14x reasoning
        short_hit = _detect_contiguous_tail(
            tail,
            min_unit=4,
            max_unit=32,
            min_repeats=14 if is_reasoning else 8,
            min_span=96 if is_reasoning else 64,
            min_alnum=3,
        )
        if short_hit:
            unit_len, repeats = short_hit
            trim_to = tail_offset + len(tail) - unit_len * (repeats - 1)
            return GuardEvent(
                kind="loop_short",
                channel=channel,
                detail=f"Detected short-text repetition ({unit_len} chars repeated {repeats}x in {channel}).",
                repeat_count=repeats,
                unit_len=unit_len,
                trim_to=max(0, trim_to),
            )

        # 2. Medium-text contiguous loop (33..180 chars): >=5x normal, >=9x reasoning
        med_hit = _detect_contiguous_tail(
            tail,
            min_unit=33,
            max_unit=180,
            min_repeats=9 if is_reasoning else 5,
            min_span=280 if is_reasoning else 180,
            min_alnum=12,
        )
        if med_hit:
            unit_len, repeats = med_hit
            trim_to = tail_offset + len(tail) - unit_len * (repeats - 1)
            return GuardEvent(
                kind="loop_medium",
                channel=channel,
                detail=f"Detected medium-text repetition ({unit_len} chars repeated {repeats}x in {channel}).",
                repeat_count=repeats,
                unit_len=unit_len,
                trim_to=max(0, trim_to),
            )

        # 2b. Medium-text oscillating/near-contiguous frequency check
        med_freq = _detect_medium_frequency(tail, min_occurrences=10 if is_reasoning else 6)
        if med_freq:
            unit_len, repeats = med_freq
            return GuardEvent(
                kind="loop_medium",
                channel=channel,
                detail=f"Detected repeated medium sentence/line ({unit_len} chars seen {repeats}x in {channel}).",
                repeat_count=repeats,
                unit_len=unit_len,
                trim_to=None,
            )

        # 3. Long-text contiguous loop (181..1500 chars): >=3x normal, >=5x reasoning
        long_hit = _detect_contiguous_tail(
            tail,
            min_unit=181,
            max_unit=1500,
            min_repeats=5 if is_reasoning else 3,
            min_span=900 if is_reasoning else 540,
            min_alnum=40,
        )
        if long_hit:
            unit_len, repeats = long_hit
            trim_to = tail_offset + len(tail) - unit_len * (repeats - 1)
            return GuardEvent(
                kind="loop_long",
                channel=channel,
                detail=f"Detected long-text contiguous repetition ({unit_len} chars repeated {repeats}x in {channel}).",
                repeat_count=repeats,
                unit_len=unit_len,
                trim_to=max(0, trim_to),
            )

        # 3b. Long-text block repetition across 9,000-char window
        long_blk = _detect_long_blocks(tail, min_occurrences=5 if is_reasoning else 3) if run_long_blocks else None
        if long_blk:
            unit_len, repeats = long_blk
            return GuardEvent(
                kind="loop_long",
                channel=channel,
                detail=f"Detected long-text block repetition (~{unit_len}+ chars repeated {repeats}x in {channel}).",
                repeat_count=repeats,
                unit_len=unit_len,
                trim_to=None,
            )

        return None


def apply_trim(text: str, event: GuardEvent) -> str:
    """Trim degenerate repeated tail cleanly when a safe trim offset is known."""
    if event.trim_to is not None and 0 <= event.trim_to < len(text):
        return text[: event.trim_to].rstrip()
    return text
