"""
Generate a dark-professional benchmark visualization PNG from benchmarks/results/results.json
using pure SVG + rsvg-convert.

Palette: neutral dark charcoal/graphite with a single restrained aqua spotlight for oh-my-local-mcp
and stepped monochrome slate tones for competitors (clean editorial engineering style).

Usage:
  python3 benchmarks/generate_chart.py
"""

from __future__ import annotations

import html
import json
import statistics
import subprocess
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_JSON = BENCH_DIR / "results" / "results.json"
OUT_SVG = Path("/tmp/oh_my_local_mcp_benchmark_chart.svg")
OUT_PNG = BENCH_DIR / "benchmark_chart.png"

SYSTEM_ORDER = [
    "oh-my-local-mcp",
    "direct-openai",
    "pal-mcp-server",
    "vieforge",
    "local-delegate",
]

SYSTEM_LABELS = {
    "oh-my-local-mcp": "oh-my-local-mcp",
    "direct-openai": "direct-openai",
    "pal-mcp-server": "pal-mcp-server",
    "vieforge": "vieforge",
    "local-delegate": "local-delegate",
}

# Restrained dark-professional palette: single aqua accent + stepped neutral greys
SYSTEM_COLORS = {
    "oh-my-local-mcp": "#2DD4BF",  # Clean aqua accent (only colored highlight)
    "direct-openai": "#CBD5E1",    # Light cool silver (raw baseline)
    "pal-mcp-server": "#8892A0",   # Medium neutral slate
    "vieforge": "#586270",         # Muted steel grey
    "local-delegate": "#353C46",   # Deep graphite (paired with subtle stroke)
}

SYSTEM_STROKES = {
    "oh-my-local-mcp": "none",
    "direct-openai": "none",
    "pal-mcp-server": "none",
    "vieforge": "none",
    "local-delegate": "#5A6473",
}

BG = "#0C0D10"
CARD_BG = "#13161B"
CARD_BORDER = "#232830"
TRACK_BG = "#1B1F27"
GRID = "#1D212A"
TEXT_MAIN = "#F1F5F9"
TEXT_SUB = "#94A3B8"
TEXT_DIM = "#64748B"
AQUA = "#2DD4BF"
AQUA_SUBTLE_BG = "#112224"
AQUA_SUBTLE_BORDER = "#1F4B4D"


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def _stats(trials: list[dict[str, Any]], system: str, task: str | None = None) -> dict[str, float]:
    rs = [t for t in trials if t["system"] == system and (task is None or t["task_id"] == task)]
    if not rs:
        return {
            "pass_rate": 0.0,
            "score": 0.0,
            "lat": 0.0,
            "lat_std": 0.0,
            "orch_in": 0.0,
            "orch_out": 0.0,
            "n": 0,
            "passed_cnt": 0,
        }
    return {
        "pass_rate": 100.0 * sum(1 for r in rs if r["passed"]) / len(rs),
        "score": 100.0 * statistics.mean(r["score"] for r in rs),
        "lat": statistics.mean(r["elapsed_seconds"] for r in rs),
        "lat_std": statistics.stdev(r["elapsed_seconds"] for r in rs) if len(rs) > 1 else 0.0,
        "orch_in": statistics.mean(r["orchestrator_in_tokens_est"] for r in rs),
        "orch_out": statistics.mean(r["orchestrator_out_tokens_est"] for r in rs),
        "n": len(rs),
        "passed_cnt": sum(1 for r in rs if r["passed"]),
    }


def _bar_attrs(sys_name: str) -> str:
    fill = SYSTEM_COLORS[sys_name]
    stroke = SYSTEM_STROKES[sys_name]
    if stroke != "none":
        return f'fill="{fill}" stroke="{stroke}" stroke-width="1"'
    return f'fill="{fill}"'


def build_svg(data: dict[str, Any]) -> str:
    meta = data["meta"]
    trials = data["trials"]

    W, H = 1600, 960
    font = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"
    mono = "'JetBrains Mono', 'Fira Code', ui-monospace, monospace"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        # Thin understated top hairline
        f'<rect x="0" y="0" width="{W}" height="2" fill="{CARD_BORDER}"/>',
        f'<rect x="0" y="0" width="320" height="2" fill="{AQUA}"/>',
    ]

    # ---------------- Header ----------------
    parts.append(
        f'<text x="48" y="54" fill="{TEXT_MAIN}" font-family="{font}" font-size="28" font-weight="700" letter-spacing="-0.3">'
        "oh-my-local-mcp  /  Local LLM MCP Benchmark"
        "</text>"
    )
    subtitle = (
        f"45 live runs (3 trials x 3 tasks x 5 systems)  |  "
        f"Model: {meta.get('model_id', 'local')}  |  "
        "Automated verifiers: node --check + 14 hidden pytest tests"
    )
    parts.append(
        f'<text x="48" y="80" fill="{TEXT_SUB}" font-family="{font}" font-size="13.5">'
        f"{_esc(subtitle)}</text>"
    )

    # Legend pills
    lx = 48
    ly = 102
    for sys_name in SYSTEM_ORDER:
        col = SYSTEM_COLORS[sys_name]
        stroke_dot = SYSTEM_STROKES[sys_name]
        is_ours = sys_name == "oh-my-local-mcp"
        pill_w = 214 if is_ours else 166
        pill_bg = AQUA_SUBTLE_BG if is_ours else CARD_BG
        pill_bd = AQUA_SUBTLE_BORDER if is_ours else CARD_BORDER
        parts.append(
            f'<rect x="{lx}" y="{ly}" width="{pill_w}" height="28" rx="6" '
            f'fill="{pill_bg}" stroke="{pill_bd}" stroke-width="1"/>'
        )
        dot_stroke = f' stroke="{stroke_dot}" stroke-width="1"' if stroke_dot != "none" else ""
        parts.append(f'<rect x="{lx + 11}" y="{ly + 9}" width="10" height="10" rx="2" fill="{col}"{dot_stroke}/>')
        label = f"{SYSTEM_LABELS[sys_name]} (ours)" if is_ours else SYSTEM_LABELS[sys_name]
        parts.append(
            f'<text x="{lx + 28}" y="{ly + 19}" fill="{TEXT_MAIN if is_ours else TEXT_SUB}" '
            f'font-family="{mono}" font-size="12" font-weight="{700 if is_ours else 500}">{_esc(label)}</text>'
        )
        lx += pill_w + 10

    # ---------------- Top-Right KPI Summary Box ----------------
    ours_all = _stats(trials, "oh-my-local-mcp")
    ours_t3 = _stats(trials, "oh-my-local-mcp", "task3_complex")
    raw_t3 = _stats(trials, "direct-openai", "task3_complex")
    tok_save = 100.0 * (1.0 - (ours_t3["orch_in"] / raw_t3["orch_in"])) if raw_t3["orch_in"] > 0 else 0.0

    kpi_x, kpi_y, kpi_w, kpi_h = 1030, 32, 522, 98
    parts.append(
        f'<rect x="{kpi_x}" y="{kpi_y}" width="{kpi_w}" height="{kpi_h}" rx="10" '
        f'fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1"/>'
    )
    kpis = [
        (f"{ours_all['pass_rate']:.0f}%", "Overall Pass (9/9)"),
        (f"{ours_all['lat']:.1f}s", "Mean Latency"),
        (f"-{tok_save:.0f}%", "Orch Input (Task 3)"),
    ]
    for i, (val, lbl) in enumerate(kpis):
        cx = kpi_x + 87 + i * 174
        if i > 0:
            parts.append(
                f'<line x1="{kpi_x + i * 174}" y1="{kpi_y + 18}" x2="{kpi_x + i * 174}" y2="{kpi_y + kpi_h - 18}" '
                f'stroke="{CARD_BORDER}" stroke-width="1"/>'
            )
        parts.append(
            f'<text x="{cx}" y="{kpi_y + 50}" text-anchor="middle" fill="{AQUA}" '
            f'font-family="{font}" font-size="28" font-weight="700">{val}</text>'
        )
        parts.append(
            f'<text x="{cx}" y="{kpi_y + 74}" text-anchor="middle" fill="{TEXT_SUB}" '
            f'font-family="{font}" font-size="12">{lbl}</text>'
        )

    # =========================================================================
    # PANEL 1 (Top-Left): Quality — Objective Score (%) by Task & Overall
    # =========================================================================
    p1x, p1y, p1w, p1h = 48, 152, 980, 386
    parts.append(
        f'<rect x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="10" '
        f'fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{p1x + 24}" y="{p1y + 34}" fill="{TEXT_MAIN}" font-family="{font}" font-size="17" font-weight="600">'
        "1. Quality: Automated Objective Score by Task (%)"
        "</text>"
    )
    parts.append(
        f'<text x="{p1x + 24}" y="{p1y + 55}" fill="{TEXT_SUB}" font-family="{font}" font-size="12">'
        "Higher is better  |  Tasks 1 &amp; 2: 10 checks incl. node --check  |  Task 3: 14 hidden pytest tests"
        "</text>"
    )

    gx, gy, gw, gh = p1x + 62, p1y + 82, p1w - 92, 240
    for pct in (0, 25, 50, 75, 100):
        yy = gy + gh - (gh * pct / 100.0)
        parts.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(
            f'<text x="{gx - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{TEXT_DIM}" '
            f'font-family="{mono}" font-size="11">{pct}%</text>'
        )

    groups = [
        ("task1_breakout", "Task 1: HTML Breakout"),
        ("task2_voxel3d", "Task 2: HTML 3D Voxel"),
        ("task3_complex", "Task 3: 5-File Python"),
        (None, "Overall Mean"),
    ]
    grp_w = gw / len(groups)
    bar_w = 27
    gap = 6
    total_bars_w = len(SYSTEM_ORDER) * bar_w + (len(SYSTEM_ORDER) - 1) * gap

    for gi, (task_key, grp_label) in enumerate(groups):
        grp_left = gx + gi * grp_w + (grp_w - total_bars_w) / 2
        if gi == 3:
            parts.append(
                f'<rect x="{gx + gi * grp_w + 8:.1f}" y="{gy - 8}" width="{grp_w - 16:.1f}" height="{gh + 14}" '
                f'rx="6" fill="#1A1E26" stroke="#262C36" stroke-width="1"/>'
            )
        for si, sys_name in enumerate(SYSTEM_ORDER):
            st = _stats(trials, sys_name, task_key)
            val = st["score"]
            bx = grp_left + si * (bar_w + gap)
            bh = max(3.0, gh * val / 100.0) if val > 0 else 2.0
            by = gy + gh - bh
            opacity = "1.0" if val > 0 else "0.35"
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" '
                f'{_bar_attrs(sys_name)} opacity="{opacity}"/>'
            )
            lbl_txt = f"{val:.0f}" if val > 0 else "0"
            is_ours = sys_name == "oh-my-local-mcp"
            parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" '
                f'fill="{AQUA if is_ours else TEXT_SUB}" '
                f'font-family="{mono}" font-size="10.5" font-weight="{700 if is_ours else 500}">{lbl_txt}</text>'
            )
        parts.append(
            f'<text x="{gx + gi * grp_w + grp_w / 2:.1f}" y="{gy + gh + 24}" text-anchor="middle" '
            f'fill="{TEXT_MAIN if gi == 3 else TEXT_SUB}" font-family="{font}" font-size="12.5" '
            f'font-weight="{600 if gi == 3 else 500}">{grp_label}</text>'
        )

    # =========================================================================
    # PANEL 2 (Top-Right): Overall Pass Rate Card
    # =========================================================================
    p2x, p2y, p2w, p2h = 1052, 152, 500, 386
    parts.append(
        f'<rect x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="10" '
        f'fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{p2x + 24}" y="{p2y + 34}" fill="{TEXT_MAIN}" font-family="{font}" font-size="17" font-weight="600">'
        "2. Strict Pass Rate (All 9 Trials)"
        "</text>"
    )
    parts.append(
        f'<text x="{p2x + 24}" y="{p2y + 55}" fill="{TEXT_SUB}" font-family="{font}" font-size="12">'
        "Must pass syntax/feature gate or all 14/14 hidden tests"
        "</text>"
    )

    bx0 = p2x + 24
    track_w = p2w - 48
    for idx, sys_name in enumerate(SYSTEM_ORDER):
        st = _stats(trials, sys_name)
        ry = p2y + 92 + idx * 54
        is_ours = sys_name == "oh-my-local-mcp"
        parts.append(
            f'<text x="{bx0}" y="{ry}" fill="{TEXT_MAIN if is_ours else TEXT_SUB}" '
            f'font-family="{mono}" font-size="12.5" font-weight="{700 if is_ours else 500}">{SYSTEM_LABELS[sys_name]}</text>'
        )
        parts.append(
            f'<text x="{p2x + p2w - 24}" y="{ry}" text-anchor="end" fill="{AQUA if is_ours else TEXT_MAIN}" '
            f'font-family="{mono}" font-size="12.5" font-weight="{700 if is_ours else 500}">{st["pass_rate"]:.1f}% ({st["passed_cnt"]}/9)</text>'
        )
        parts.append(
            f'<rect x="{bx0}" y="{ry + 10}" width="{track_w}" height="12" rx="4" fill="{TRACK_BG}"/>'
        )
        fill_w = max(5.0, track_w * st["pass_rate"] / 100.0) if st["pass_rate"] > 0 else 0.0
        if fill_w > 0:
            parts.append(
                f'<rect x="{bx0}" y="{ry + 10}" width="{fill_w:.1f}" height="12" rx="4" {_bar_attrs(sys_name)}/>'
            )

    # =========================================================================
    # PANEL 3 (Bottom-Left): Performance — Mean Latency (s) per Task
    # =========================================================================
    p3x, p3y, p3w, p3h = 48, 558, 740, 346
    parts.append(
        f'<rect x="{p3x}" y="{p3y}" width="{p3w}" height="{p3h}" rx="10" '
        f'fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{p3x + 24}" y="{p3y + 34}" fill="{TEXT_MAIN}" font-family="{font}" font-size="17" font-weight="600">'
        "3. Performance: Mean Wall-Clock Latency (s)"
        "</text>"
    )
    parts.append(
        f'<text x="{p3x + 24}" y="{p3y + 55}" fill="{TEXT_SUB}" font-family="{font}" font-size="12">'
        "Lower is faster  |  *vieforge hit 150-300s timeout on Task 2 &amp; Task 3"
        "</text>"
    )

    lgx, lgy, lgw, lgh = p3x + 58, p3y + 82, p3w - 84, 200
    max_lat = 220.0
    for sec in (0, 50, 100, 150, 200):
        yy = lgy + lgh - (lgh * sec / max_lat)
        parts.append(f'<line x1="{lgx}" y1="{yy:.1f}" x2="{lgx + lgw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(
            f'<text x="{lgx - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{TEXT_DIM}" '
            f'font-family="{mono}" font-size="11">{sec}s</text>'
        )

    lat_groups = [
        ("task1_breakout", "Task 1: Breakout"),
        ("task2_voxel3d", "Task 2: 3D Voxel"),
        ("task3_complex", "Task 3: 5-File Python"),
    ]
    lgrp_w = lgw / len(lat_groups)
    lbar_w = 28
    lgap = 6
    ltotal_w = len(SYSTEM_ORDER) * lbar_w + (len(SYSTEM_ORDER) - 1) * lgap

    for gi, (task_key, grp_label) in enumerate(lat_groups):
        grp_left = lgx + gi * lgrp_w + (lgrp_w - ltotal_w) / 2
        for si, sys_name in enumerate(SYSTEM_ORDER):
            st = _stats(trials, sys_name, task_key)
            val = min(st["lat"], max_lat)
            bx = grp_left + si * (lbar_w + lgap)
            bh = max(3.0, lgh * val / max_lat)
            by = lgy + lgh - bh
            is_ours = sys_name == "oh-my-local-mcp"
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{lbar_w}" height="{bh:.1f}" rx="3" {_bar_attrs(sys_name)}/>'
            )
            lbl = f"{st['lat']:.0f}"
            if sys_name == "vieforge" and task_key in ("task2_voxel3d", "task3_complex"):
                lbl += "*"
            parts.append(
                f'<text x="{bx + lbar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" '
                f'fill="{AQUA if is_ours else TEXT_SUB}" '
                f'font-family="{mono}" font-size="10.5" font-weight="{700 if is_ours else 500}">{lbl}</text>'
            )
        parts.append(
            f'<text x="{lgx + gi * lgrp_w + lgrp_w / 2:.1f}" y="{lgy + lgh + 24}" text-anchor="middle" '
            f'fill="{TEXT_SUB}" font-family="{font}" font-size="12.5" font-weight="500">{grp_label}</text>'
        )

    # =========================================================================
    # PANEL 4 (Bottom-Right): Efficiency — Orchestrator Input Tokens (Task 3)
    # =========================================================================
    p4x, p4y, p4w, p4h = 812, 558, 740, 346
    parts.append(
        f'<rect x="{p4x}" y="{p4y}" width="{p4w}" height="{p4h}" rx="10" '
        f'fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{p4x + 24}" y="{p4y + 34}" fill="{TEXT_MAIN}" font-family="{font}" font-size="17" font-weight="600">'
        "4. Efficiency: Orchestrator Input Tokens (Task 3 Multi-File)"
        "</text>"
    )
    parts.append(
        f'<text x="{p4x + 24}" y="{p4y + 55}" fill="{TEXT_SUB}" font-family="{font}" font-size="12">'
        "Lower saves frontier quota  |  Disk-staged sandbox avoids pasting repo files into orchestrator prompt"
        "</text>"
    )

    max_tok = 3100.0
    label_x = p4x + 24
    bar_x = p4x + 178
    bar_w_max = p4w - 305

    for idx, sys_name in enumerate(SYSTEM_ORDER):
        st = _stats(trials, sys_name, "task3_complex")
        ry = p4y + 92 + idx * 46
        is_ours = sys_name == "oh-my-local-mcp"
        parts.append(
            f'<text x="{label_x}" y="{ry + 15}" fill="{TEXT_MAIN if is_ours else TEXT_SUB}" '
            f'font-family="{mono}" font-size="12.5" font-weight="{700 if is_ours else 500}">{SYSTEM_LABELS[sys_name]}</text>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{ry + 2}" width="{bar_w_max}" height="18" rx="4" fill="{TRACK_BG}"/>'
        )
        fw = max(6.0, bar_w_max * min(st["orch_in"], max_tok) / max_tok)
        parts.append(
            f'<rect x="{bar_x}" y="{ry + 2}" width="{fw:.1f}" height="18" rx="4" {_bar_attrs(sys_name)}/>'
        )
        tok_lbl = f"{int(round(st['orch_in'])):,} tok"
        if is_ours:
            tok_lbl += f" (-{tok_save:.0f}%)"
        parts.append(
            f'<text x="{bar_x + fw + 10:.1f}" y="{ry + 15}" fill="{AQUA if is_ours else TEXT_MAIN}" '
            f'font-family="{mono}" font-size="12" font-weight="{700 if is_ours else 500}">{tok_lbl}</text>'
        )

    # Footer
    parts.append(
        f'<text x="48" y="{H - 22}" fill="{TEXT_DIM}" font-family="{font}" font-size="11.5">'
        "Reproducible suite: benchmarks/run_benchmark.py  |  Raw data: benchmarks/results/results.json  |  "
        "Note: direct-openai was faster on simple Task 1 (30.5s vs 33.4s); oh-my-local-mcp led on multi-file pass rate &amp; orchestrator token savings."
        "</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    svg_str = build_svg(data)
    OUT_SVG.write_text(svg_str, encoding="utf-8")
    subprocess.run(
        ["rsvg-convert", "-w", "2400", "-h", "1440", str(OUT_SVG), "-o", str(OUT_PNG)],
        check=True,
    )
    print(f"Generated {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
