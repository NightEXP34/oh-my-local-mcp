# Head-to-Head Benchmark Report

![Head-to-Head Local LLM MCP Benchmark](benchmark_chart.png)

## Setup and Methodology

- Date (UTC): `2026-12-19`
- Local model and endpoint: single local OpenAI-compatible server (`http://127.0.0.1:8080`, `qwen4-35b-a3b-iq4_xs`, 256k / 262,144 context window, temperature `0.2`)
- Uniform schedule: **3 trials per task per system** across **3 tasks** and **5 systems** (**45 live runs** total)
- Competitors tested (all invoked via their real MCP stdio servers, plus one raw HTTP baseline):
  - `oh-my-local-mcp` (this repository: Sandboxed IDE + Verification Gate + Loop Guard)
  - [`BeehiveInnovations/pal-mcp-server`](https://github.com/BeehiveInnovations/pal-mcp-server) (Python, `chat` tool with native `absolute_file_paths` on Task 3)
  - [`ZahiriNatZuke/local-delegate`](https://github.com/ZahiriNatZuke/local-delegate) (Python, `local_delegate` tool, `LOCAL_DELEGATE_BACKEND_KIND=other`)
  - [`vieforge/vieforge`](https://github.com/vieforge/vieforge) (Python, `run_local_batch` tool)
  - `direct-openai` (raw single-shot `POST /v1/chat/completions`, zero MCP wrapper overhead)
- Objective automated verifiers (zero subjective scoring):
  - **Task 1 (`task1_breakout`)**: Single-file HTML5 Canvas Breakout game. Verified via `node --check` on inline `<script>` blocks, zero external CDN links, and 10 automated structure/gameplay checks. Pass requires valid HTML, zero external CDN, passing `node --check`, and >= 8/10 checks.
  - **Task 2 (`task2_voxel3d`)**: Single-file HTML5 3D Voxel Builder (pure Canvas 2D 3D projection or raw WebGL, zero external libraries). Verified via `node --check` and 10 automated 3D/interaction checks.
  - **Task 3 (`task3_complex`)**: Multi-file Python repository (`taskforge`, 5 modules + starter public tests) with real bugs (TTL expiration, JSON store directory/tag persistence, N-node cycle detection, priority sorting) and a missing query engine. Evaluated against an **independent 14-test hidden `pytest` suite** (`benchmarks/tasks/task3_eval_tests.py`) that no system ever sees.

Raw per-trial measurements are stored in [results/results.json](results/results.json). Playable HTML samples produced by `oh-my-local-mcp` are saved in [samples/breakout.html](samples/breakout.html) and [samples/voxel3d.html](samples/voxel3d.html).

---

## Overall Summary (All 3 Tasks Combined)

| System | Pass Rate | Avg Score | Mean Latency (s) | Avg Orch Input Tok | Avg Orch Output Tok |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `oh-my-local-mcp` | 100.0% (9/9) | 100.0% | 38.0 ± 7.2 | 386 | 5,686 |
| `direct-openai` | 88.9% (8/9) | 96.8% | 45.6 ± 13.6 | 975 | 2,927 |
| `pal-mcp-server` | 33.3% (3/9) | 73.3% | 122.0 ± 53.9 | 368 | 2,374 |
| `vieforge` | 33.3% (3/9) | 33.3% | 134.6 ± 80.1 | 1,192 | 1,001 |
| `local-delegate` | 0.0% (0/9) | 26.7% | 74.8 ± 81.0 | 1,041 | 1,905 |

## Task 1: `task1_breakout` (Single-File HTML5 Game)

| System | Pass Rate | Avg Checks | Mean Latency (s) | Avg Orch In Tok | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `oh-my-local-mcp` | 100.0% (3/3) | 10.0/10 | 33.4 ± 1.6 | 353 | 0 |
| `direct-openai` | 100.0% (3/3) | 10.0/10 | 30.5 ± 1.1 | 203 | 0 |
| `vieforge` | 100.0% (3/3) | 10.0/10 | 49.6 ± 1.8 | 314 | 0 |
| `pal-mcp-server` | 0.0% (0/3) | 6.3/10 | 71.6 ± 22.0 | 245 | 0 |
| `local-delegate` | 0.0% (0/3) | 6.0/10 | 16.6 ± 0.4 | 238 | 0 |

## Task 2: `task2_voxel3d` (Single-File HTML5 3D Voxel Builder)

| System | Pass Rate | Avg Checks | Mean Latency (s) | Avg Orch In Tok | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `oh-my-local-mcp` | 100.0% (3/3) | 10.0/10 | 46.1 ± 3.0 | 371 | 0 |
| `direct-openai` | 100.0% (3/3) | 10.0/10 | 52.4 ± 2.1 | 220 | 0 |
| `pal-mcp-server` | 0.0% (0/3) | 5.7/10 | 177.9 ± 40.6 | 262 | 0 |
| `local-delegate` | 0.0% (0/3) | 2.0/10 | 25.1 ± 2.6 | 256 | 0 |
| `vieforge` | 0.0% (0/3) | 0.0/10 | 202.1 ± 86.6 | 331 | 3* |

## Task 3: `task3_complex` (5-File Python Repo + 14 Hidden Pytest Tests)

| System | Pass Rate | Avg Tests Passed | Mean Latency (s) | Avg Orch In Tok | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `oh-my-local-mcp` | 100.0% (3/3) | 14.0/14 | 34.5 ± 6.8 | 434 | 0 |
| `pal-mcp-server` | 100.0% (3/3) | 14.0/14 | 116.5 ± 30.5 | 597 | 0 |
| `direct-openai` | 66.7% (2/3) | 12.7/14 | 53.8 ± 15.0 | 2,503 | 0 |
| `local-delegate` | 0.0% (0/3) | 0.0/14 | 182.6 ± 2.6 | 2,630 | 0 |
| `vieforge` | 0.0% (0/3) | 0.0/14 | 152.1 ± 0.0 | 2,931 | 3* |

---

## Honest Takeaways and Tradeoffs

1. Where `oh-my-local-mcp` wins:
   - Reliability on multi-file engineering: 100% pass rate (9/9 overall, 14/14 on every Task 3 trial) with tight latency variance (`33.4 ± 1.6s`, `46.1 ± 3.0s`, `34.5 ± 6.8s`).
   - Orchestrator token efficiency on real repositories: on Task 3, `oh-my-local-mcp` used **434 orchestrator input tokens** versus **2,503** for `direct-openai` (**82.7% reduction**) because the sandbox stages files directly from disk.
   - Speed on complex tasks: **3.4x faster** than `pal-mcp-server` on Task 3 (`34.5s` vs `116.5s`) while matching its 14/14 test pass rate.

2. Where competitors or raw baselines beat `oh-my-local-mcp`:
   - Simple single-file latency: raw `direct-openai` was ~3 seconds faster on `task1_breakout` (`30.5s` vs `33.4s`) and sent fewer input tokens on scratch single-file prompts (`203` vs `353`) because it skips sandbox creation and verification turns.
   - Orchestrator output volume: `oh-my-local-mcp` returned more output tokens (`5,686` avg) in this benchmark because `include_full_files=true` was enabled to verify generated artifacts. In normal daily use with `include_full_files=false` (returning unified diffs only), output tokens drop substantially.

3. Fair context on competitor behavior:
   - `pal-mcp-server` matched 14/14 on Task 3 with low orchestrator input tokens (`597` via `absolute_file_paths`). Its lower scores on Tasks 1 and 2 came from its collaborative `chat` prompt favoring explanations/partial snippets over full single-file HTML dumps.
   - `vieforge` passed 3/3 (10/10) on `task1_breakout` (`49.6s`). `*`On Tasks 2 and 3 it hit 150s and 300s timeouts because `run_local_batch` is designed for short `<4K` JSON extraction batches rather than large HTML or multi-file code serialization.
   - `local-delegate` was the fastest on single-file calls (`16.6s` / `25.1s`) but hit output truncation on larger HTML payloads and triggered multi-chunk splitting on Task 3 (`~40` chunk calls per trial).

## Reproducing the Benchmark

```bash
uv run python benchmarks/run_benchmark.py --trials 3
python3 benchmarks/generate_chart.py
```
