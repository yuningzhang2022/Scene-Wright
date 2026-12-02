"""Claude Code CLI harness (`claude -p --output-format stream-json` over the Anthropic Messages API).

Uses `scenewright-agent-claude:latest`, disables web/sub-agent/scheduling tools and telemetry,
connects Blender as a strict HTTP MCP server, and attaches the PostToolUse clock hook.
"""

from __future__ import annotations

import json
from pathlib import Path

from scenewright.harnesses import (  # noqa: F401
    KEY_ENV, MCP_URL, TOOL_TIMEOUT_S, Launch, Model, add_usage, clock_files, read_jsonl,
)

IMAGE = "scenewright-agent-claude:latest"  # runner: this harness's agent image
OFF_TOOLS = ["WebSearch", "WebFetch", "Task", "Agent", "AskUserQuestion",
             "CronCreate", "CronDelete", "CronList", "ScheduleWakeup", "SendMessage", "ListAgents", "TaskStop", "Workflow",
             "Skill", "EnterWorktree", "ExitWorktree", "ReportFindings"]
MCP_CONFIG = ".sw4/mcp.json"
OWN_TOOLS = "Bash|Edit|NotebookEdit|Read|Write"

SCRIPT = f'ANTHROPIC_API_KEY="${KEY_ENV}"; export ANTHROPIC_API_KEY; unset {KEY_ENV}; exec "$@"'


RESUME_MESSAGE = "The connection to the model was interrupted. Continue the task from where you left off."  # as agy, opencode


def argv(m: Model, prompt: str, session: str | None = None) -> list[str]:
    cli = ["claude", "-p", prompt, *(["--resume", session] if session else []), "--model", m.name,
           "--output-format", "stream-json", "--verbose", "--dangerously-skip-permissions",
           "--mcp-config", f"/home/agent/{MCP_CONFIG}", "--strict-mcp-config",
           "--disallowedTools", *OFF_TOOLS, *(["--effort", m.effort] if m.effort else [])]  # fmt: skip
    return ["bash", "-c", SCRIPT, "claude-launch", *cli]


def launch(m: Model, prompt: str, seconds: int) -> Launch:
    mcp = {"mcpServers": {"blender": {"type": "http", "url": MCP_URL}}}
    env = {
        "ANTHROPIC_BASE_URL": m.openai.removesuffix("/").removesuffix("/v1"),
        "IS_SANDBOX": "1",
        "DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "ENABLE_TOOL_SEARCH": "false",
        "MCP_TIMEOUT": "120000", "MCP_TOOL_TIMEOUT": str(TOOL_TIMEOUT_S * 1000),
        "BASH_DEFAULT_TIMEOUT_MS": str(TOOL_TIMEOUT_S * 1000), "BASH_MAX_TIMEOUT_MS": str(TOOL_TIMEOUT_S * 1000),
    }  # fmt: skip
    return Launch(argv(m, prompt), env=env, files={
        MCP_CONFIG: json.dumps(mcp, indent=1), **clock_files(".claude/settings.json", OWN_TOOLS)})


def result(events) -> dict:
    last = [e for e in events if e.get("type") == "result"]
    return last[-1] if last else {}


def resume(m: Model, events) -> list[str] | None:
    """Resume the same session after a terminal API error or incomplete invocation."""
    r = result(events)
    if r:
        failed = r.get("is_error") and (r.get("terminal_reason") == "api_error" or str(r.get("result", "")).startswith("API Error"))
        return argv(m, RESUME_MESSAGE, r["session_id"]) if failed and r.get("session_id") else None
    init = [e for e in events if e.get("type") == "system" and e.get("subtype") == "init" and e.get("session_id")]
    return argv(m, RESUME_MESSAGE, init[-1]["session_id"]) if init else None


def usage(events, home) -> dict:
    """Aggregate token usage from Claude Code's session JSONL files (falling back to result events)."""
    total, last = {}, {}
    for f in sorted(Path(home, ".claude", "projects").rglob("*.jsonl")) if home is not None else []:
        for e in read_jsonl(f):
            m = e.get("message") or {}
            if e.get("type") == "assistant" and m.get("id") and m.get("model") != "<synthetic>":
                last[m["id"]] = m.get("usage") or {}
    for u in last.values() or [r.get("usage") or {} for r in events if r.get("type") == "result"]:
        add_usage(total, {k: v for k, v in u.items() if isinstance(v, (int, float))})
    return total


def tokens(u: dict) -> dict:
    """Normalize Anthropic token counters."""
    cached = u.get("cache_read_input_tokens", 0)
    return {"input": u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + cached, "cached": cached,
            "output": u.get("output_tokens", 0), "reasoning": 0}


def stats(events, home) -> dict:
    """Summarize requests, retries, API errors, turns, and total cost across invocations."""
    ids = {(e.get("message") or {}).get("id") for e in events if e.get("type") == "assistant"}
    retries = [e for e in events if e.get("type") == "system" and "retry" in str(e.get("subtype", ""))]
    results = [e for e in events if e.get("type") == "result"]
    api_errors = [e for e in events if e.get("type") == "assistant" and (e.get("message") or {}).get("model") == "<synthetic>"]
    return {"requests": len(ids - {None}), "stream_retries": len(retries), "api_errors": len(api_errors),
            "turns": sum(r.get("num_turns") or 0 for r in results), "cost_usd": result(events).get("total_cost_usd")}


def error(events, home) -> str | None:
    r = result(events)
    if not r:
        return json.dumps({"status": "no result"})
    if r.get("is_error") or r.get("subtype") != "success":
        return json.dumps({"subtype": r.get("subtype"), "result": str(r.get("result"))[:200]})[:300]
    return None
