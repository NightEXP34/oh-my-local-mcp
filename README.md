# oh-my-local-mcp

An agentic local-LLM coding harness with a built-in sandboxed IDE, exposed over MCP.

`oh-my-local-mcp` lets a host AI harness (such as Antigravity CLI) act strictly as an orchestrator while delegating coding, refactoring, testing, large-file analysis, and vision work to any OpenAI-compatible local LLM engine (`llama.cpp`, `vLLM`, `Ollama`, `LM Studio`, and others).

When the orchestrator calls `local_agent_run`, the local LLM works inside an isolated temporary sandbox (never mutating the real workspace), edits files, runs tests, fixes its own errors until it passes the Verification Gate, and hands back a compact diff plus a `run_id`. The orchestrator then applies the verified files with `local_agent_apply(run_id)` or drops them with `local_agent_discard(run_id)`, so no frontier tokens are ever spent re-typing worker output.

```
Host Harness / Antigravity CLI (Orchestrator)
        │  MCP (stdio)
        ▼
oh-my-local-mcp (MCP Server)
   ├── local_agent_run       --> Sandboxed IDE + Loop Guards + Verification Gate
   ├── local_agent_apply     --> Copy verified staged files into the workspace (SHA-256 conflict check)
   ├── local_agent_discard   --> Drop staged runs and clean up temp sandboxes
   ├── local_llm_chat        --> Disk file_paths + Vision image_paths + KV-cache sessions
   ├── local_llm_benchmark   --> TinyLeague JSON lookup + prompt calibration (cached 24h)
   ├── local_llm_status      --> /health + /v1/models inspection
   └── local_llm_clear_session
         │  HTTP (OpenAI-compatible SSE streaming API)
         ▼
Local LLM Engine (default: http://127.0.0.1:8080)
```

## Benchmarks

45 live runs (3 uniform trials x 3 tasks x 5 systems) on the same local model and endpoint, verified automatically with `node --check` (Tasks 1 & 2) and 14 hidden `pytest` tests (Task 3). Full tables, honest tradeoffs, raw JSON, and playable HTML samples are in [benchmarks/BENCHMARK.md](benchmarks/BENCHMARK.md).

![Head-to-Head Local LLM MCP Benchmark](benchmarks/benchmark_chart.png)

## Core Capabilities

- Zero-Double-Write: worker output reaches the workspace without the orchestrator rewriting anything.
  - `write_mode="staged"` (default): the worker verifies its work in the sandbox, then returns a compact diff and a `run_id`. Review the diff and call `local_agent_apply(run_id)` to copy the verified files directly from the temp sandbox into the workspace (zero orchestrator rewrite tokens, with a SHA-256 conflict check against external edits), or call `local_agent_discard(run_id)` to drop them.
  - `write_mode="direct"`: when the user authorizes it or when the orchestrator trusts the local model (recorded in `MODELS.md`), verified changes copy automatically into `workspace_path`, but only after the Verification Gate exits 0.
  - `write_mode="readonly"`: diff-only dry run; nothing is written anywhere.
- Isolated Sandboxed IDE: stages the repo into a temp directory (skipping `.git`, `node_modules`, `.venv`, `__pycache__`, `dist`, `build`), forwards `.venv/bin` and `node_modules/.bin` onto `PATH` read-only, enforces a strict path jail, and returns `diff --git` unified diffs. Inside a Git repository, staging uses `.gitignore`-aware `git ls-files` to copy tracked and unignored files. Baseline snapshots store lightweight `(size, mtime_ns, sha256)` metadata per file and load file bytes in `O(changed files)` RAM only when computing diffs, with copy-on-write backup on mutation. `grep_search` accelerates via `ripgrep` (`rg`) with a pure-Python fallback. Batched read-only IDE tool calls execute concurrently.
- Verification Gate and Guardrails: rejects `finish_task` if `verify_command` exits non-zero, catches repeated identical tool calls, streams SSE responses with a multi-scale text repetition loop guard (short/medium/long, with looser thresholds inside `reasoning`/`<think>` blocks to prevent false positives), and enforces hard output/reasoning character limits. Incremental `O(len(delta))` `<think>` tag tracking and tiered long-block check intervals keep the guard cheap on long outputs.
- Orchestrator Token Savings: `local_llm_chat` reads `file_paths` straight from disk into the local engine's context window (e.g. 128k / 131072 or 256k / 262144 tokens), encodes `image_paths` for vision engines, and retains `session_id` history for KV-cache reuse. A persistent event-loop-bound `httpx.AsyncClient` pools connections across calls. Per-instance memoization skips unsupported OpenAI payload fields (`reasoning_effort`, `stream_options`) after the first `400/422` response. Inline `<think>...</think>` blocks are stripped from stored multi-turn history to reduce prompt tokens and KV-cache footprint.
- Worker-Side Skill Loading: pass `skills=["my-skill"]` (a skill name or explicit `SKILL.md` path) to `local_agent_run` or `local_llm_chat`. The MCP server reads skills directly from your host harness's skill directories (`.agents/skills/`, `~/.gemini/config/skills/`, `~/.claude/skills/`, `~/.codex/skills/`, or custom `LOCAL_LLM_SKILL_DIRS`) and injects them into the worker, so the orchestrator never wastes tokens re-explaining skill rules.
- Grounded Model Profiling: `local_llm_benchmark` pulls `models.json` and `scores.json` from [nunodonato/tinyleague](https://github.com/nunodonato/tinyleague) (cached 24h), maps quantized names to base weights, and returns prompting calibration hints.
- Broad Compatibility: auto-detects the active model from `/v1/models`, supports native OpenAI `tool_calls` plus Qwen `<tool_call>` XML fallback, and drops unsupported fields (`reasoning_effort`, `stream_options`) automatically.
- Diff Control: `diff_mode="auto"` (default) returns a compact stat summary and saves the full diff to `diff_path` on verified `direct` runs so large diffs do not bloat orchestrator context. Staged runs cap inline diffs at `LOCAL_LLM_MAX_DIFF_LINES`.
- Final-Turn Rescue Verification Gate: automatically runs `verify_command` when a run hits `max_turns_reached` or the soft `max_wall_seconds` deadline, promoting it to `verified_success` if the tests pass before hard MCP client timeouts occur. Mid-turn `max_wall_seconds` timeout enforcement preserves partial sandbox edits for this gate. Clean verified runs emit concise `PASSED` output and omit traces. `/tmp` diff files rotate at a max of 20. `local_llm_status` checks `/health` and `/v1/models` concurrently. `local_llm_chat` sessions use bounded LRU eviction.
- Turn-Budget Countdown & Anti-Over-Read Nudge: tracks consecutive read-only tool calls and warns the worker when it spends too much of its turn budget exploring instead of editing.
- Atomic Multi-Edit: the sandbox `edit_file` tool supports `edits=[...]` to apply multiple text replacements in a single atomic write.
- Editable Install Protection: `PYTHONPATH` and ancestor `__init__.py` auto-include prevent editable Python installs from shadowing modified files inside the sandbox.

## Tools

| Tool | Purpose |
| :--- | :--- |
| `local_llm_status` | Inspect `/health`, loaded model, context length, vision, reasoning efforts, and active sessions. |
| `local_llm_benchmark` | Look up baseline scores and prompting calibration from TinyLeague GitHub JSON (cached 24h). |
| `local_agent_run` | Run an autonomous coding worker inside the sandboxed IDE; returns a verified diff and `run_id`. |
| `local_agent_apply` | Copy a staged run's verified files into the workspace (SHA-256 conflict check, optional `force`). |
| `local_agent_discard` | Discard one or all staged runs and delete their temp sandboxes. |
| `local_llm_chat` | Direct delegation with disk `file_paths`, vision `image_paths`, and `session_id` KV-cache reuse. |
| `local_llm_clear_session` | Clear one or all in-memory `local_llm_chat` sessions. |

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LOCAL_LLM_BASE_URL` | `http://127.0.0.1:8080` | Local OpenAI-compatible server URL |
| `LOCAL_LLM_MODEL` | *(auto-detect)* | Optional model ID override |
| `LOCAL_LLM_API_KEY` | *(empty)* | Optional Bearer token |
| `LOCAL_LLM_TIMEOUT` | `300` | HTTP request timeout (seconds) |
| `LOCAL_LLM_REASONING_EFFORT` | `medium` | Default `reasoning_effort` for `local_agent_run` |
| `LOCAL_LLM_MAX_TURNS` | `14` | Default max tool-calling turns |
| `LOCAL_LLM_CMD_TIMEOUT` | `45` | Default sandbox `run_command` timeout (seconds) |
| `LOCAL_LLM_MAX_OUTPUT_CHARS` | `32000` | Hard streaming character cap on assistant output |
| `LOCAL_LLM_MAX_REASONING_CHARS` | `24000` | Hard streaming character cap on reasoning blocks |
| `LOCAL_LLM_MAX_WALL_SECONDS` | `145` | Soft wall-clock deadline (seconds) before hard MCP client timeouts |
| `LOCAL_LLM_MAX_DIFF_LINES` | `200` | Maximum inline diff lines before truncating and saving to `diff_path` |
| `LOCAL_LLM_SKILL_DIRS` | *(empty)* | Optional extra host-harness skill dirs (colon-separated) for `skills=[...]` |

## Installation

### Quick Setup with an AI Agent & Orchestrator Policy

Paste this prompt into your AI coding agent (such as Antigravity CLI):

> Install and configure `https://github.com/NightEXP34/oh-my-local-mcp` by following its README: clone and sync it, register the MCP server, install `SKILL.md`, append the orchestrator rule below to your host harness's always-on instruction file (`~/.gemini/config/GEMINI.md`, `AGENTS.md`, `CLAUDE.md`, etc.), and run first-time model initialization once my local LLM server is up.

Append the orchestrator rule to your host harness's always-on instruction/injection file (`~/.gemini/config/GEMINI.md`, `AGENTS.md`, `CLAUDE.md`, or the equivalent for your harness) so the harness always uses local workers whenever possible.

```markdown
## Orchestrator Rule (oh-my-local-mcp)

- Act strictly as the orchestrator. Delegate code edits, refactors, test writing,
  and large-file or vision analysis to `oh-my-local-mcp`.
- Trust-first delegation (no pessimism): always give the local worker a fair chance
  on any task it can reasonably handle. Trust is built from real runs and logged in
  `MODELS.md`, never assumed away in advance.
- Decompose larger tasks into clear, verifiable specs, each with a `verify_command`.
- Zero-double-write efficiency: never rewrite worker-produced files with
  `write_file`/`edit_file`. Review the compact diff (`include_full_files=false`) and
  call `local_agent_apply(run_id)`, or use `write_mode="direct"` once the model has
  earned trust in `MODELS.md` or the user authorizes it.
- Keep planning, diff review, final integration, and git operations on yourself.
- If `local_llm_status` fails or the local server is offline, do NOT silently run
  solo. Ask the user first: if they start the local model (or let you start it),
  stay in the orchestrator role; run solo only if the user explicitly asks you to.
- On a new local model, run `local_llm_benchmark` and write an initial profile in
  `~/.gemini/config/skills/oh-my-local-mcp/MODELS.md` (150-250 words target,
  300-word hard cap per model). Update only when a session reveals new notable
  behavior, and calibrate prompt detail to the model's tier.
```

### Manual Setup (Antigravity CLI)

```bash
git clone https://github.com/NightEXP34/oh-my-local-mcp.git ~/Projects/oh-my-local-mcp
cd ~/Projects/oh-my-local-mcp
uv sync

agy mcp add \
  --env LOCAL_LLM_BASE_URL=http://127.0.0.1:8080 \
  --env LOCAL_LLM_TIMEOUT=300 \
  oh-my-local-mcp ~/Projects/oh-my-local-mcp/.venv/bin/oh-my-local-mcp

mkdir -p ~/.gemini/config/skills/oh-my-local-mcp
ln -s ~/Projects/oh-my-local-mcp/SKILL.md ~/.gemini/config/skills/oh-my-local-mcp/SKILL.md
```

For other MCP clients, point `command` to `/path/to/oh-my-local-mcp/.venv/bin/oh-my-local-mcp` with `LOCAL_LLM_BASE_URL` in `env`.

## Adaptive Calibration

How adaptive calibration works (full playbook in [SKILL.md](SKILL.md)):

- First-time init: start the local engine, call `local_llm_status` and `local_llm_benchmark`. If a model is unlisted, either evaluate as you go or run a short manual probe first (recommended for frontier orchestrators).
- Prompt detail by capability: for strong, high-scoring models, keep task briefs short to save orchestrator tokens. For smaller models (under 12B), over-explain once upfront (exact paths, signatures, edge cases) instead of burning retries, unless `MODELS.md` explicitly marks `"this little model is capable"`.
- Anti-overthinking: watch `reasoning_tokens` and turn counts in `local_agent_run` output; step down `reasoning_effort` when a model spends too many reasoning tokens on simple work, and record the better default in `MODELS.md`.
- Example worker-side skill delegation: if you already keep a skill in your harness folder (e.g. `~/.gemini/config/skills/no-ai-slop/SKILL.md` or `.agents/skills/code-style/SKILL.md`), pass `skills=["no-ai-slop"]` to `local_agent_run` or `local_llm_chat` instead of copying its rules into the prompt.

### First-time use token overhead

On first-time use with a new local model, the orchestrator naturally spends more frontier tokens. It runs `local_llm_benchmark`, writes the initial `MODELS.md` profile, and reviews `staged` diffs while learning how the worker behaves. This is like a manager getting to know a new employee's strengths and quirks before delegating directly. Once calibrated (typically after 3 clean verified runs), graduating to `write_mode="direct"` + `diff_mode="auto"` and running `/compact` between project milestones drops frontier token usage sharply.

## Uninstall

### Uninstall with an AI Agent

Paste this prompt into your AI coding agent to remove the integration:

> Uninstall `oh-my-local-mcp`. Unregister the MCP server, remove the skill folder, and explicitly remove the injected `## Orchestrator Rule (oh-my-local-mcp)` block from the host harness's always-on instruction file such as `~/.gemini/config/GEMINI.md`, `AGENTS.md`, or `CLAUDE.md` so the main agent returns to normal single-agent behavior.

### Manual Uninstall

Run the following commands to remove the server, skill folder, and cache:

```bash
agy mcp remove oh-my-local-mcp
rm -rf ~/.gemini/config/skills/oh-my-local-mcp ~/.cache/oh-my-local-mcp
```

Then manually remove the `## Orchestrator Rule (oh-my-local-mcp)` block from `~/.gemini/config/GEMINI.md`, `AGENTS.md`, or `CLAUDE.md`.

## Tests, License, and Credits

```bash
cd ~/Projects/oh-my-local-mcp
uv run pytest -v
```

Released under [LICENSE](LICENSE). Benchmark data lookups use [tinyleague.org](https://tinyleague.org/) (`github.com/nunodonato/tinyleague`, with permission from author `nunodonato`; data licensed under CC BY 4.0, code under MIT, name and logo unlicensed and unused).
