---
name: oh-my-local-mcp
description: >-
  Orchestrator delegation playbook for utilizing a local LLM via the `oh-my-local-mcp`
  agentic sandboxed-IDE MCP harness. Activate when offloading coding, refactoring,
  test generation, large-file/log analysis, or vision tasks to the user's local model
  while keeping the frontier model as the orchestrator.
---

# Oh-My-Local-MCP: Orchestrator + Local Worker Playbook

You are the orchestrator: architect, planner, reviewer, and final integrator. The user runs a local LLM exposed via the `oh-my-local-mcp` MCP server with:

- A built-in sandboxed IDE agentic loop (`local_agent_run`) that edits code, runs tests and linters, and self-corrects inside an isolated copy before returning a verified unified diff.
- A direct delegation tool (`local_llm_chat`) that reads large files from disk (`file_paths`), analyzes local images (`image_paths`), and supports stateful KV-cache sessions (`session_id`).

## Strict Orchestrator Role

Act strictly as the orchestrator across every session. Plan, delegate, review diffs, and integrate verified outputs. Route code writing, editing, refactoring, test generation, and large-file or vision analysis to the local LLM worker through `oh-my-local-mcp`.

Offline rule: if `local_llm_status` fails or the local model server is not running during a session, do not silently take over and do the work solo. Ask the user first:

1. If the user starts the local model server, or gives you permission to start it, stay in the orchestrator role and continue delegating to `oh-my-local-mcp`.
2. Only if the user explicitly instructs you to do the task directly without workers may you run solo.

---

## When to Delegate to `oh-my-local-mcp`

### 1. Use `local_agent_run` (Sandboxed IDE Worker) for:
- Implementing well-scoped modules, CLI utilities, data parsers, or new features.
- Writing unit and integration test suites and making them pass.
- Refactoring or fixing localized bugs where an automated `verify_command` (e.g. `pytest`, `npm test`, `cargo test`, `python3 -m py_compile ...`) can confirm correctness.
- Generating boilerplate or prototypes that you want compiled and tested before touching the real workspace.

Best practices for `local_agent_run`:
- Always pass a concrete `verify_command` whenever possible. The harness uses it as a Verification Gate and rejects premature completion until the command exits `0`.
- For large repositories, pass `include_paths` (only the relevant subdirectories/files) so sandbox staging stays fast.
- Review the returned unified diff and Verification Gate output critically before applying edits to the real workspace. Never apply blindly.
- Set `include_full_files=true` when generating brand-new files from scratch (`workspace_path=None`).

### 2. Use `local_llm_chat` (Fast Direct Worker) for:
- Large-file and log analysis: pass `file_paths=[...]` instead of reading huge files into your own context first. The MCP server reads them directly from disk into the local model's context window (e.g. 128k / 131072 or 256k / 262144 tokens).
- Vision and screenshot analysis: pass `image_paths=[...]` when the local backend is a vision-capable local LLM engine.
- Second opinions, code reviews, summarization, or documentation drafting.
- Iterative Q&A on the same codebase files: reuse a `session_id` to maximize KV-cache prefix reuse, and call `local_llm_clear_session` when finished.

### 3. Keep on the Orchestrator (do not delegate blindly):
- High-level architectural design and ambiguous user requirement clarification.
- Final integration into the real workspace, git commits, deployments, or destructive operations.
- Multi-repo coordination or tasks requiring live internet/external service access.

---

## Choosing `reasoning_effort`
- `none` / `low`: fast mechanical edits, boilerplate, formatting, simple summaries.
- `medium` (default): standard coding tasks, unit test generation, code review.
- `high` / `xhigh` / `max`: tricky bug hunts, algorithmic code, complex refactors.

---

## Quick Health Check
If a delegation fails or you want to inspect the active local model's context window and capabilities, call `local_llm_status()` first. If the local server is offline, follow the offline rule above and ask the user before working solo.

---

## First-Time Model Initialization

Run this on install, and again whenever the user switches to a new local model.

1. The user starts the local LLM server first.
2. Call `local_llm_status()` to fetch the active model metadata: model ID, context window, vision support, and supported `reasoning_effort` levels.
3. Look up the model's baseline capability on public benchmarks, starting with [tinyleague.org](https://tinyleague.org/), a benchmark aggregator for small and local models covering Coding, Agentic, Math, Knowledge, Multimodal, Instruction, and Long Context. One technical detail matters: tinyleague.org tracks official base weights, not quants such as GGUF, IQ4_XS, AWQ, or GPTQ. For a quantized local model, look up the upstream base model as a reference upper bound and record the local quantization in the profile.
4. Licensing compliance (per [tinyleague.org/about.html](https://tinyleague.org/about.html)): benchmark data on tinyleague.org is licensed under CC BY 4.0, its code is MIT, and its name and logo are not licensed. Whenever you cite benchmark numbers from tinyleague.org in a model profile or doc, include CC BY 4.0 attribution with a link to https://tinyleague.org/. Do not reuse its logo or imply affiliation or endorsement.
5. If the model is not listed on the benchmark site, use one of two fallbacks:
   - Option A (evaluate as you go): start working on the user's actual project immediately and record observed strengths and weaknesses across real tasks.
   - Option B (manual evaluation first): run a short manual capability check via `local_agent_run` and `local_llm_chat` before handing off complex work. This is the recommended option when the orchestrator is a frontier model.
6. Write a concise initial profile for the active model in `~/.gemini/config/skills/oh-my-local-mcp/MODELS.md`. Keep this file beside `SKILL.md` in the skills directory so symlinked repo files stay clean. Alternatively, use `MODELS.local.md` inside a repository, which `.gitignore` already excludes.

---

## Living Capability Profile Updates

The profile in `MODELS.md` is a signal-only rolling summary.

- Do not update the profile when a project or session goes normally with no new signal. If Project A behaves as expected, leave the profile alone.
- When a later project (say Project B) reveals something new and materially important about the active model, a notable strength, a recurring failure mode, tool-calling quirks, context degradation, or a better `reasoning_effort` setting, summarize and consolidate those findings into that model's section at the end of the task or session.
- Strict size limit per model: target 150 to 250 words, hard cap 300 words. Always consolidate and rewrite existing bullets rather than appending a growing changelog, so the markdown stays lean across many projects and multiple local models.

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
