# oh-my-local-mcp

An agentic local-LLM coding harness with a built-in sandboxed IDE, exposed over MCP.

`oh-my-local-mcp` lets a host AI harness (such as Antigravity CLI) act strictly as an orchestrator while delegating coding, refactoring, testing, large-file analysis, and vision work to any OpenAI-compatible local LLM engine (`llama.cpp`, `vLLM`, `Ollama`, `LM Studio`, and others).

When the orchestrator calls `local_agent_run`, the local LLM works inside an isolated temporary sandbox (never mutating the real workspace), edits files, runs tests, fixes its own errors until it passes the Verification Gate, and hands back a `git apply`-compatible unified diff plus telemetry.

```
Host Harness / Antigravity CLI (Orchestrator)
        │  MCP (stdio)
        ▼
oh-my-local-mcp (MCP Server)
   ├── local_agent_run     --> Sandboxed IDE + Loop Guards + Verification Gate
   ├── local_llm_chat      --> Disk file_paths + Vision image_paths + KV-cache sessions
   ├── local_llm_benchmark --> TinyLeague JSON lookup + prompt calibration (cached 24h)
   ├── local_llm_status    --> /health + /v1/models inspection
   └── local_llm_clear_session
        │  HTTP (OpenAI-compatible SSE streaming API)
        ▼
Local LLM Engine (default: http://127.0.0.1:8080)
```

## Benchmarks

45 live runs (3 uniform trials x 3 tasks x 5 systems) on the same local model and endpoint, verified automatically with `node --check` (Tasks 1 & 2) and 14 hidden `pytest` tests (Task 3). Full tables, honest tradeoffs, raw JSON, and playable HTML samples are in [benchmarks/BENCHMARK.md](benchmarks/BENCHMARK.md).

![Head-to-Head Local LLM MCP Benchmark](benchmarks/benchmark_chart.png)

## Core Capabilities

- Isolated Sandboxed IDE: stages the repo into a temp directory (skipping `.git`, `node_modules`, `.venv`, `__pycache__`, `dist`, `build`), forwards `.venv/bin` and `node_modules/.bin` onto `PATH` read-only, enforces a strict path jail, and returns `diff --git` unified diffs.
- Verification Gate and Guardrails: rejects `finish_task` if `verify_command` exits non-zero, catches repeated identical tool calls, streams SSE responses with a multi-scale text repetition loop guard (short/medium/long, with looser thresholds inside `reasoning`/`<think>` blocks to prevent false positives), and enforces hard output/reasoning character limits.
- Orchestrator Token Savings: `local_llm_chat` reads `file_paths` straight from disk into the local engine's context window (e.g. 128k / 131072 or 256k / 262144 tokens), encodes `image_paths` for vision engines, and retains `session_id` history for KV-cache reuse.
- Worker-Side Skill Loading: pass `skills=["my-skill"]` (a skill name or explicit `SKILL.md` path) to `local_agent_run` or `local_llm_chat`. The MCP server reads skills directly from your host harness's skill directories (`.agents/skills/`, `~/.gemini/config/skills/`, `~/.claude/skills/`, `~/.codex/skills/`, or custom `LOCAL_LLM_SKILL_DIRS`) and injects them into the worker, so the orchestrator never wastes tokens re-explaining skill rules.
- Grounded Model Profiling: `local_llm_benchmark` pulls `models.json` and `scores.json` from [nunodonato/tinyleague](https://github.com/nunodonato/tinyleague) (cached 24h), maps quantized names to base weights, and returns prompting calibration hints.
- Broad Compatibility: auto-detects the active model from `/v1/models`, supports native OpenAI `tool_calls` plus Qwen `<tool_call>` XML fallback, and drops unsupported fields (`reasoning_effort`, `stream_options`) automatically.

## Tools

| Tool | Purpose |
| :--- | :--- |
| `local_llm_status` | Inspect `/health`, loaded model, context length, vision, reasoning efforts, and active sessions. |
| `local_llm_benchmark` | Look up baseline scores and prompting calibration from TinyLeague GitHub JSON (cached 24h). |
| `local_agent_run` | Run an autonomous coding worker inside the sandboxed IDE; returns a verified unified diff. |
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
| `LOCAL_LLM_SKILL_DIRS` | *(empty)* | Optional extra host-harness skill dirs (colon-separated) for `skills=[...]` |

## Installation

### Quick Setup with an AI Agent

Paste this prompt into your AI coding agent (such as Antigravity CLI):

> Install and configure `https://github.com/NightEXP34/oh-my-local-mcp` by following its README: clone and sync it, register the MCP server, install `SKILL.md`, add the always-on orchestrator rule to `~/.gemini/config/GEMINI.md`, and run first-time model initialization once my local LLM server is up.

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

## Orchestrator Policy and Adaptive Calibration

`SKILL.md` uses progressive disclosure in Antigravity CLI. To apply strict orchestration in every session, append this rule to `~/.gemini/config/GEMINI.md` (or project `AGENTS.md`):

```markdown
## Orchestrator Rule (oh-my-local-mcp)

- Act strictly as the orchestrator. Delegate code edits, refactors, test writing,
  and large-file or vision analysis to `oh-my-local-mcp`.
- Keep planning, diff review, final integration, and git operations on yourself.
- If `local_llm_status` fails or the local server is offline, do NOT silently run
  solo. Ask the user first: if they start the local model (or let you start it),
  stay in the orchestrator role; run solo only if the user explicitly asks you to.
- On a new local model, run `local_llm_benchmark` and write an initial profile in
  `~/.gemini/config/skills/oh-my-local-mcp/MODELS.md` (150-250 words target,
  300-word hard cap per model). Update only when a session reveals new notable
  behavior, and calibrate prompt detail to the model's tier.
```

How adaptive calibration works (full playbook in [SKILL.md](SKILL.md)):

- First-time init: start the local engine, call `local_llm_status` and `local_llm_benchmark`. If a model is unlisted, either evaluate as you go or run a short manual probe first (recommended for frontier orchestrators).
- Prompt detail by capability: for strong, high-scoring models, keep task briefs short to save orchestrator tokens. For smaller models (under 12B), over-explain once upfront (exact paths, signatures, edge cases) instead of burning retries, unless `MODELS.md` explicitly marks `"this little model is capable"`.
- Anti-overthinking: watch `reasoning_tokens` and turn counts in `local_agent_run` output; step down `reasoning_effort` when a model spends too many reasoning tokens on simple work, and record the better default in `MODELS.md`.
- Example worker-side skill delegation: if you already keep a skill in your harness folder (e.g. `~/.gemini/config/skills/no-ai-slop/SKILL.md` or `.agents/skills/code-style/SKILL.md`), pass `skills=["no-ai-slop"]` to `local_agent_run` or `local_llm_chat` instead of copying its rules into the prompt.

## Tests, License, and Credits

```bash
cd ~/Projects/oh-my-local-mcp
uv run pytest -v
```

Released under [LICENSE](LICENSE). Benchmark data lookups use [tinyleague.org](https://tinyleague.org/) (`github.com/nunodonato/tinyleague`, with permission from author `nunodonato`; data licensed under CC BY 4.0, code under MIT, name and logo unlicensed and unused).
