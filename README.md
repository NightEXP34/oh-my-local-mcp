# oh-my-local-mcp

An agentic local-LLM coding harness with a built-in sandboxed IDE, exposed over MCP.

`oh-my-local-mcp` lets an AI harness such as Antigravity CLI (`agy`) act as the orchestrator and delegate engineering work to a local LLM running on your own machine (for example `llama.cpp`, `vLLM`, `Ollama`, `LM Studio`, or any OpenAI-compatible local LLM engine).

The server ships with its own built-in sandboxed IDE. When the orchestrator hands a coding task to `local_agent_run`, the local LLM copies the workspace into an isolated sandbox, reads files, writes and edits code, runs tests and linters in the sandbox terminal, fixes its own errors until it passes the Verification Gate, and then returns a unified diff plus a verification report to the orchestrator.

The pattern is inspired by agentic harnesses like ohmypi, and exposed over MCP so it works with Antigravity CLI or any other MCP client.

```
Antigravity CLI (Orchestrator)
        │  MCP (stdio)
        ▼
oh-my-local-mcp (MCP Server)
   ├── local_agent_run  --> Agentic Loop + Built-in Sandbox IDE
   │                         (read/write/edit/grep/run_command + Verification Gate)
   ├── local_llm_chat   --> Direct disk file_paths + Vision image_paths + session_id KV-cache
   ├── local_llm_status --> /health + /v1/models inspection
   └── local_llm_clear_session
        │  HTTP (OpenAI-compatible API)
        ▼
Local LLM Server (default: http://127.0.0.1:8080)
```

---

## Key Features

### Built-in Sandboxed IDE (`local_agent_run`)

The original workspace is never touched directly. Everything is staged into an isolated temporary sandbox, which automatically skips `.git`, `node_modules`, `.venv`, `__pycache__`, `dist`, `build`, and similar directories.

`.venv/bin` and `node_modules/.bin` from the source repository are forwarded onto the sandbox `PATH` read-only, so `pytest` and other test runners work without extra setup.

Eight built-in IDE tools are available to the local LLM: `list_files`, `read_file`, `write_file`, `edit_file`, `delete_file`, `grep_search`, `run_command`, and `finish_task`.

Verification Gate: if the orchestrator supplies a `verify_command` (e.g. `pytest -q`), `finish_task` is rejected whenever the exit code is non-zero, so the local LLM must fix its errors before handing off.

Supports native OpenAI `tool_calls` with a Qwen-style `<tool_call>{...}</tool_call>` XML fallback parser.

Returns a unified diff plus a summary of token metrics and the execution trace.

### Orchestrator Token Savings (`local_llm_chat`)

`file_paths`: the MCP server reads files straight from disk into the local LLM's context window (e.g. 128k / 131072 or 256k / 262144 tokens on a standard local LLM engine) without consuming the orchestrator's context or quota.

`image_paths`: local images are encoded to base64 for vision-capable local LLM engines.

`session_id`: keeps conversation history in memory for KV-cache prefix reuse across turns.

### OpenAI-Compatible Local LLM Engine Support

Auto-detects the active model from `/v1/models`, reads `/health`, supports `reasoning_effort` (`none|low|medium|high|xhigh|max`), and falls back automatically when a server rejects the `reasoning_effort` parameter.

---

## Tools Reference

| Tool | Purpose |
| :--- | :--- |
| `local_llm_status` | Inspect server health, loaded model, context length, vision support, supported reasoning efforts, and active sessions. |
| `local_agent_run` | Run the local LLM as an autonomous coding worker inside the isolated sandboxed IDE; returns a verified unified diff. |
| `local_llm_chat` | Direct chat delegation with disk-backed `file_paths`, vision `image_paths`, and stateful `session_id` KV-cache reuse. |
| `local_llm_clear_session` | Clear one in-memory `local_llm_chat` session, or all sessions if no `session_id` is given. |

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LOCAL_LLM_BASE_URL` | `http://127.0.0.1:8080` | Base URL of the local server (llama.cpp, vLLM, Ollama, LM Studio, or any OpenAI-compatible local LLM engine) |
| `LOCAL_LLM_MODEL` | *(auto-detect)* | Model ID override (leave empty to pick up automatically from `/v1/models`) |
| `LOCAL_LLM_API_KEY` | *(empty)* | Optional Bearer API key if your local server requires auth |
| `LOCAL_LLM_TIMEOUT` | `300` | HTTP timeout per request (seconds) |
| `LOCAL_LLM_REASONING_EFFORT` | `medium` | Default `reasoning_effort` for `local_agent_run` |
| `LOCAL_LLM_MAX_TURNS` | `14` | Default maximum number of agent-loop iterations |
| `LOCAL_LLM_CMD_TIMEOUT` | `45` | Default `run_command` timeout inside the sandbox (seconds) |

---

## Strict Orchestrator Policy and Agent-Assisted Setup

When installing or configuring `oh-my-local-mcp` with an AI agent inside the host harness (such as Antigravity CLI), configure the main model to stay strictly in the orchestrator role across every session. The main model handles planning, review, integration, and git operations, while execution work (writing code, refactoring, fixing bugs, generating tests, and large-file or vision analysis) always routes to the local machine through `oh-my-local-mcp`.

Offline rule: if `local_llm_status` fails or the local model server is not running in a session, the harness agent must not silently fall back to doing the work solo. It must ask the user first:

1. If the user starts the local model server (or allows the agent to start it), the agent keeps its orchestrator role and delegates work to `oh-my-local-mcp`.
2. Only if the user explicitly tells the harness agent to handle the task directly without workers should the agent run solo.

### Always-On Orchestrator Rule (`GEMINI.md` / `AGENTS.md`)

`SKILL.md` uses progressive disclosure in Antigravity CLI: the agent reads it only when a task matches its description. To apply the orchestrator policy in every session, add the rule below to `~/.gemini/config/GEMINI.md` (or `AGENTS.md` in the project root), which the harness loads at session start:

```markdown
## Orchestrator Rule (oh-my-local-mcp)

- Act strictly as the orchestrator. Route code writing, editing, refactoring,
  test generation, and large-file or vision analysis to the local LLM worker
  through the `oh-my-local-mcp` MCP server (`local_agent_run` for coding tasks,
  `local_llm_chat` for analysis).
- Keep planning, diff review, final integration, git operations, and user
  communication on the orchestrator.
- If `local_llm_status` fails or the local model server is offline, do NOT
  silently take over solo. Ask the user first.
- If the user starts the local model server, or permits you to start it, stay
  in the orchestrator role and keep delegating to `oh-my-local-mcp`.
- Work solo without local workers only when the user explicitly tells you to
  handle the task directly.
- When `local_llm_status` shows a model you have not profiled yet, initialize
  `~/.gemini/config/skills/oh-my-local-mcp/MODELS.md` following the First-Time
  Model Initialization section in the README. Update that model's entry only
  when a session reveals new notable behavior, and keep each entry under the
  300-word cap.
```

### Note for Agent-Assisted Installation

If you are an AI agent reading this README to install `oh-my-local-mcp` for a user, complete all setup steps below: register the MCP server (step 2), install `SKILL.md` (step 3), add the orchestrator rule above to `~/.gemini/config/GEMINI.md` (step 4), and run first-time model initialization (step 6) so the orchestrator-only rules, offline confirmation, and the initial model profile all apply from the first session.

---

## Installation

### Antigravity CLI (`agy`)

#### 1. Prepare the project environment
```bash
cd ~/Projects/oh-my-local-mcp
uv sync
```

#### 2. Register the MCP server with Antigravity CLI
Use the official `agy mcp add` command (saved automatically to `~/.gemini/config/mcp_config.json`):

```bash
agy mcp add \
  --env LOCAL_LLM_BASE_URL=http://127.0.0.1:8080 \
  --env LOCAL_LLM_TIMEOUT=300 \
  oh-my-local-mcp ~/Projects/oh-my-local-mcp/.venv/bin/oh-my-local-mcp
```

*(Using the `.venv/bin/oh-my-local-mcp` binary directly gives fast MCP startup and keeps working offline. Alternative: `uv --directory ~/Projects/oh-my-local-mcp run --offline oh-my-local-mcp`.)*

Verify the registration:
```bash
agy mcp list
```

*(To change the port or model later, re-run `agy mcp add` with new `--env` values, or edit `~/.gemini/config/mcp_config.json` directly.)*

#### 3. Install the global skill (`SKILL.md`) for the Orchestrator
`SKILL.md` ships at the root of this repository. Install it into Antigravity's global skills directory via symlink (recommended, so edits stay in sync) or copy:

```bash
mkdir -p ~/.gemini/config/skills/oh-my-local-mcp
ln -s ~/Projects/oh-my-local-mcp/SKILL.md ~/.gemini/config/skills/oh-my-local-mcp/SKILL.md
```

*(Replace `ln -s` with `cp` if you prefer a standalone copy.)*

#### 4. Add the always-on orchestrator rule to `GEMINI.md`
Append the rule snippet from the "Always-On Orchestrator Rule" section above to `~/.gemini/config/GEMINI.md` so the orchestrator role and offline confirmation behavior apply in every session.

#### 5. Start a fresh `agy` session and test
Make sure your local LLM server is running at `http://127.0.0.1:8080`, then open a new `agy` session (or run `agy server restart` if you use a shared server) and try a prompt like:

> "Check the local LLM status with `local_llm_status`, then delegate writing a small function plus unit tests via `local_agent_run` with a `verify_command`."

#### 6. First-time model initialization

Run this once after install, and again whenever you switch to a different local model.

1. Start your local LLM server first (llama.cpp, vLLM, Ollama, LM Studio, or any OpenAI-compatible local LLM engine).
2. Call `local_llm_status()` to fetch the active model metadata: model ID, context window, vision support, and supported `reasoning_effort` levels.
3. Look up the model's baseline capability on public benchmarks, starting with [tinyleague.org](https://tinyleague.org/), a benchmark aggregator for small and local models covering Coding, Agentic, Math, Knowledge, Multimodal, Instruction, and Long Context. One technical detail matters here: tinyleague.org tracks official base weights, not quants such as GGUF, IQ4_XS, AWQ, or GPTQ. If you run a quantized local model, look up the upstream base model as a reference upper bound and record the local quantization in the profile.
4. If the model is not listed on the benchmark site, pick one of two fallbacks:
   - Option A (evaluate as you go): start working on the user's actual project immediately and record observed strengths and weaknesses across real tasks.
   - Option B (manual evaluation first): have the current orchestrator run a short manual capability check via `local_agent_run` and `local_llm_chat` before handing off complex work. This is the recommended option when the orchestrator is a frontier model.
5. Write a concise initial profile for the active model in `~/.gemini/config/skills/oh-my-local-mcp/MODELS.md`. Keep this file beside `SKILL.md` in the skills directory so symlinked repo files stay clean. If you prefer a per-repo profile, use `MODELS.local.md` inside the repository, which `.gitignore` already excludes.

### Living Capability Profile Updates

The profile in `MODELS.md` is a living document, but it only changes when there is something worth recording.

- Do not update the profile when a project or session goes normally with no new signal. If Project A behaves exactly as the profile predicts, leave the profile alone.
- When a later project (say Project B) reveals something new and materially important about the active model, a notable strength, a recurring failure mode, tool-calling quirks, context degradation, or a better `reasoning_effort` setting, consolidate those findings into that model's section at the end of the task or session.
- Keep each model entry between 150 and 250 words, with a hard cap of 300 words per model. Rewrite and consolidate existing bullets instead of appending a growing changelog, so the markdown stays lean across many projects and multiple local models.

Template for a model entry:

```markdown
## <model ID> (<runtime>, e.g. llama.cpp IQ4_XS)

- Runtime specs: context window, vision support, supported reasoning efforts.
- Baseline: benchmark summary with source and attribution, e.g. "Coding 62.1,
  Agentic 48.0 (tinyleague.org, CC BY 4.0)". Note the quantization when the
  numbers come from the upstream base weights.
- Strengths: observed behavior, one line per strength.
- Weaknesses / quirks: recurring failure modes, tool-calling issues, context
  degradation.
- Recommended settings: reasoning_effort defaults, max turns, task types to
  delegate or avoid.
- Last updated: YYYY-MM-DD (short note on what changed).
```

### Other MCP Clients

For any MCP client that reads a JSON config, add the following snippet to your `mcp_config.json` (adjust paths as needed):

```json
{
  "mcpServers": {
    "oh-my-local-mcp": {
      "command": "/path/to/oh-my-local-mcp/.venv/bin/oh-my-local-mcp",
      "env": {
        "LOCAL_LLM_BASE_URL": "http://127.0.0.1:8080",
        "LOCAL_LLM_TIMEOUT": "300"
      }
    }
  }
}
```

---

## Running the Test Suite

```bash
cd ~/Projects/oh-my-local-mcp
uv run pytest -v
```

---

## License

This project is released under the license found in [LICENSE](LICENSE).

## Third-Party Attribution

Benchmark numbers cited in model profiles and documentation may come from [tinyleague.org](https://tinyleague.org/). Its benchmark data is licensed under Creative Commons Attribution 4.0 (CC BY 4.0), its code is MIT, and its name and logo are not licensed. We do not reuse its logo and make no claim of affiliation or endorsement; tinyleague.org is an independent reference only.
