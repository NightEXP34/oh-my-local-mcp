---
name: oh-my-local-mcp
description: >-
  Orchestrator delegation playbook for utilizing a local LLM via the `oh-my-local-mcp`
  agentic sandboxed-IDE MCP harness. Activate when offloading coding, refactoring,
  test generation, large-file/log analysis, or vision tasks to the user's local model
  while keeping the frontier model as the orchestrator.
---

# Oh-My-Local-MCP: Orchestrator + Local Worker Playbook

You are the orchestrator: architect, planner, reviewer, and final integrator. The user runs a local LLM exposed through `oh-my-local-mcp`:

- `local_agent_run`: sandboxed IDE agentic loop with 8 IDE tools, loop detector, Verification Gate, worker-side `skills` loader, and `diff --git` output. Supports `write_mode`: `staged` (default), `direct`, or `readonly`.
- `local_agent_apply`: copy a staged run's verified files into the real workspace by `run_id`, with a SHA-256 conflict check against external edits (optional `force=True` to override).
- `local_agent_discard`: drop one or all staged runs and delete their temp sandboxes.
- `local_llm_chat`: direct delegation with disk-backed `file_paths`, worker-side `skills`, vision `image_paths`, and `session_id` KV-cache reuse.
- `local_llm_benchmark`: cached TinyLeague GitHub JSON lookup (`nunodonato/tinyleague`, CC BY 4.0) with quant-to-base matching and prompting calibration.
- `local_llm_status` and `local_llm_clear_session`: health inspection and session cleanup.

## Strict Orchestrator Role and Offline Rule

Act strictly as the orchestrator across every session. Route code writing, editing, refactoring, test generation, and large-file or vision analysis to the local LLM worker through `oh-my-local-mcp`.

Offline rule: if `local_llm_status` fails or the local LLM server is not running during a session, do not silently take over and work solo. Ask the user first:

1. If the user starts the local model server, or gives you permission to start it, stay in the orchestrator role and continue delegating to `oh-my-local-mcp`.
2. Only if the user explicitly instructs you to do the task directly without workers may you run solo.

---

## Zero-Double-Write Workflow

Never re-type files the worker already wrote. Worker output reaches the workspace through one of three `write_mode` paths:

1. `write_mode="staged"` (default): the worker verifies in the sandbox and returns a compact diff plus a `run_id`. Review the diff, then call `local_agent_apply(run_id)` to copy the verified files directly from the temp sandbox into the workspace (zero orchestrator rewrite tokens, with a SHA-256 conflict check that aborts if a file changed externally since the sandbox baseline), or call `local_agent_discard(run_id)` to drop the run.
2. `write_mode="direct"`: verified changes copy automatically into `workspace_path`, but only after the Verification Gate exits 0. Use it when the user authorizes it or when `MODELS.md` records that the model has earned trust from real runs.
3. `write_mode="readonly"`: diff-only dry run; nothing is written.

Prefer `include_full_files=false` plus `local_agent_apply(run_id)` for the cheapest review loop. Never rewrite worker-produced files with `write_file` or `edit_file`; that spends frontier output tokens duplicating work the local worker already did and verified.

## Trust-First Delegation (No Pessimism)

Never be pessimistic about the local worker. Give it a chance on any task it can reasonably handle, with a clear, scoped spec and a `verify_command` that proves the result. Trust is built from real runs and logged in `MODELS.md`, not assumed away in advance. When the user allows it, or when the model has earned trust in `MODELS.md`, use `write_mode="direct"`; otherwise review the compact diff and apply with `local_agent_apply(run_id)`. Either way, never waste frontier output tokens re-typing files the worker already wrote.

---

## Adaptive Prompting Calibration and Anti-Overthinking

Match your prompt density and `reasoning_effort` to the active model's capability profile in `~/.gemini/config/skills/oh-my-local-mcp/MODELS.md` (or `local_llm_benchmark` output):

1. Strong or high-benchmark models:
   - Do not over-explain routine tasks. Give a concise goal, target file paths, constraints, and `verify_command`. This saves orchestrator tokens and avoids unnecessary turn overhead.
2. Smaller models (under 12B parameters, or lower coding/agentic scores):
   - Over-explain once upfront: list exact file paths, function signatures, expected edge cases, and step-by-step instructions in a single clear brief rather than giving a vague prompt and burning 3 or 4 retry loops.
   - Explicit exception: if `MODELS.md` explicitly records `"this little model is capable"` based on observed real-world performance, treat it like a capable model and keep prompts concise.
3. Anti-overthinking efficiency:
   - Watch the `reasoning_tokens`, `tok/s`, turn count, and `Efficiency Notes` returned by `local_agent_run`.
   - If the local model burns heavy reasoning tokens on straightforward edits or hits the loop detector, step down `reasoning_effort` (`high` -> `medium` -> `low` or `none`) and record the better default in `MODELS.md`.
   - Do not overthink model profiling itself: check `MODELS.md` once at session start, and do not re-benchmark a model you already know.

---

## When to Delegate

### 1. Use `local_agent_run` (Sandboxed IDE Worker) for:
- Implementing scoped modules, CLI utilities, parsers, or new features.
- Writing unit and integration test suites and making them pass.
- Refactoring or fixing localized bugs where an automated `verify_command` (e.g. `pytest`, `npm test`, `cargo test`, `python3 -m py_compile ...`) confirms correctness.
- Generating prototypes that you want compiled and tested before touching the real workspace.

Best practices for `local_agent_run`:
- Always pass a concrete `verify_command` when available. The Verification Gate rejects premature `finish_task` calls until the command exits `0`.
- Pass relevant skill names from the host harness via `skills=[...]` (for example `skills=["no-ai-slop"]` or any skill stored in `~/.gemini/config/skills/`, `~/.claude/skills/`, or `.agents/skills/`) instead of reading and re-explaining the skill in your prompt. Check `available_skills` in `local_llm_status()` to see what skills the worker can load directly from disk.
- For large repositories, pass `include_paths` (only relevant subdirectories or files) so staging stays fast.
- Review the returned unified diff and Verification Gate output, then apply changes with `local_agent_apply(run_id)` (or `write_mode="direct"` when trusted or user-authorized). Never apply blindly.
- Set `include_full_files=true` when generating brand-new files from scratch (`workspace_path=None`).

### 2. Use `local_llm_chat` (Fast Direct Worker) for:
- Large-file and log analysis: pass `file_paths=[...]` instead of reading huge files into your own context first. The MCP server reads them straight from disk into the local engine's context window (e.g. 128k / 131072 or 256k / 262144 tokens).
- Vision and screenshot analysis: pass `image_paths=[...]` when the local backend is a vision-capable local LLM engine.
- Second opinions, code reviews, summarization, or documentation drafting.
- Iterative Q&A on the same files: reuse a `session_id` for KV-cache prefix reuse, and call `local_llm_clear_session` when done.

### 3. Keep on the Orchestrator:
- High-level architectural design and ambiguous user requirement clarification.
- Final integration into the real workspace, git commits, deployments, or destructive operations.
- Multi-repo coordination or tasks needing live external service access.

---

## Choosing `reasoning_effort`
- `none` / `low`: fast mechanical edits, boilerplate, formatting, simple summaries, or when a strong model overthinks simple tasks.
- `medium` (default): standard coding tasks, unit tests, code review.
- `high` / `xhigh` / `max`: tricky bug hunts, algorithmic code, complex refactors.

---

## First-Time Model Initialization

Run this once on install, and again whenever the user switches to a new local model not yet in `MODELS.md`.

1. The user starts the local LLM server first.
2. Call `local_llm_status()` to fetch the active model ID, context window, vision support, and supported `reasoning_effort` levels.
3. Call `local_llm_benchmark()` (with no arguments to auto-detect the active model, or pass `model_query`). It downloads and caches TinyLeague's GitHub JSON (`nunodonato/tinyleague`, CC BY 4.0 data, MIT code; name and logo unlicensed and unused), strips quantization tags (such as `IQ4_XS`, `Q4_K_M`, `GGUF`), matches the official base weights, and returns benchmark scores plus a prompting calibration hint.
4. If `local_llm_benchmark()` returns `"matched": false` (model unlisted), use one of two fallbacks:
   - Option A (evaluate as you go): start working on the user's real project immediately and record observed strengths and weaknesses across actual tasks.
   - Option B (manual probe first): run a short capability check via `local_agent_run` and `local_llm_chat` before delegating complex work. Recommended when the orchestrator is a frontier model.
5. Write an initial profile in `~/.gemini/config/skills/oh-my-local-mcp/MODELS.md` (beside `SKILL.md` so symlinked repo files stay clean; alternatively `MODELS.local.md` inside a repo, ignored by `.gitignore`). Always include CC BY 4.0 attribution when citing TinyLeague numbers, and note the local quantization.

---

## Living Capability Profile Updates

`MODELS.md` is a signal-only rolling summary.

- Do not update `MODELS.md` when a project or session behaves as expected with no new signal (for example, Project A runs normally -> leave the profile alone).
- When a later project (for example Project B) reveals something new and materially important (a notable strength, a recurring failure mode, tool-calling quirks, overthinking at default effort, or `"this little model is capable"` for a surprisingly strong `<12B` model), consolidate those findings into that model's section at the end of the task or session.
- Strict per-model size limit: target 150 to 250 words, hard cap 300 words per model. Always rewrite and merge existing bullets instead of appending a growing changelog.

Template for a model entry:

```markdown
## <model ID> (<local engine & quant>, e.g. llama.cpp IQ4_XS)

- Runtime specs: context window, vision support, supported reasoning efforts.
- Baseline: benchmark summary with source and attribution, e.g. "SWE-bench Pro 61.7,
  Terminal-Bench 73.0 (tinyleague.org, CC BY 4.0; base weights, local IQ4_XS)".
- Prompt calibration: concise | detailed_once (or "this little model is capable").
- Strengths: observed behavior, one line per strength.
- Weaknesses / quirks: recurring failure modes, tool-calling issues, overthinking.
- Recommended settings: default reasoning_effort, max_turns, ideal vs avoided tasks.
- Last updated: YYYY-MM-DD (short note on what changed).
```

---

## Telemetry-Backed Efficiency Rules

### Context-Window Hygiene (P1.1)

Between major project milestones or waves, prompt the user to run `/compact` (or start a fresh session) so the orchestrator avoids paying an O(N^2) prefix re-ingestion tax on long transcripts.

### Compact Output Handling (P1.2)

Pass `diff_mode="auto"` (default) or `"stat"` with `write_mode="direct"` on trusted models so verified runs return a compact stat summary plus `diff_path` instead of flooding orchestrator context. If a run saves a large output file, read only the top ~20 lines to confirm `verified_success` or `Applied Directly: yes`.

### Fast-Turn `reasoning_effort` & `max_turns` Matrix (P1.3)

- `reasoning_effort="none"` + `max_turns=16-18` for unit tests, boilerplate, CLI wiring, docs, and mechanical fixes (fast turns, finishes well under the soft wall-clock deadline).
- `reasoning_effort="low"` + `max_turns=16` for scoped UI/feature modules (1-3 files).
- `reasoning_effort="medium"` strictly for subtle algorithms or state machines (1-2 files), never mixed tasks.
- Keep every `local_agent_run` single-purpose and ensure `include_paths` covers all paths needed by `verify_command`.

### `write_mode="direct"` Graduation Rule & First-Time Expectation (P1.4)

First-time use with a new model naturally costs more orchestrator tokens (onboarding, benchmarking, and reviewing `staged` runs while learning the worker's reliability, like a manager learning a new employee's work). Start new models on `write_mode="staged"`. Once a model completes >= 3 clean verified runs (logged in `MODELS.md`), default to `write_mode="direct"` + `diff_mode="auto"` whenever a concrete `verify_command` is supplied; reserve `staged` for risky refactors or tasks without automated verification.
