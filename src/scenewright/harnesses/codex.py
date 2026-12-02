"""Codex CLI harness (`codex exec --json` over the OpenAI Responses API).

Runs inside the isolated agent container with approvals/sandbox disabled, web search, plugins,
sub-agents, and bundled skills turned off, and Blender connected as an HTTP MCP server.
"""

from __future__ import annotations

import json

from pathlib import Path

from scenewright.harnesses import (
    KEY_ENV, MCP_URL, STREAM_IDLE_S, TOOL_TIMEOUT_S, Launch, Model, add_usage, clock_files, read_jsonl, toml_str,
)  # fmt: skip

CATALOG = "/opt/codex/models.json"
# Local catalog copy used to alias provider-prefixed model names (e.g. "provider/model")
CATALOG_COPY = Path(__file__).with_name("codex_catalog.json")
RESUME_MESSAGE = "The connection to the model was interrupted. Continue the task from where you left off."  # as the others
STREAM_RETRIES = 10
REQUEST_RETRIES = 6


def exec_args(m: Model) -> tuple[list[str], dict[str, str]]:
    """codex exec's options (before the prompt, after `resume` too) and the home files they need."""
    p, s = f"model_providers.{m.channel}", "mcp_servers.blender"
    overrides = [
        f"{p}.name={toml_str(m.channel)}",
        f"{p}.base_url={toml_str(m.openai)}",
        f"{p}.env_key={toml_str(KEY_ENV)}",
        f'{p}.wire_api="responses"',
        f"{p}.stream_idle_timeout_ms={STREAM_IDLE_S * 1000}",
        f"{p}.stream_max_retries={STREAM_RETRIES}",
        f"{p}.request_max_retries={REQUEST_RETRIES}",
        f"model_provider={toml_str(m.channel)}",
        f"{s}.url={toml_str(MCP_URL)}",
        f'{s}.default_tools_approval_mode="approve"',
        f"{s}.startup_timeout_sec=120",
        f"{s}.tool_timeout_sec={TOOL_TIMEOUT_S}",
        f"model_catalog_json={toml_str(CATALOG)}",
        *([f"model_reasoning_effort={toml_str(m.effort)}"] if m.effort else []),
        'approval_policy="never"',
        "features.tool_search_always_defer_mcp_tools=false",
        "features.plugins=false",
        "features.remote_plugin=false",
        "features.multi_agent=false",
        'web_search="disabled"',
        "features.image_generation=false",
        "features.goals=false",
        "analytics.enabled=false",
        "skills.bundled.enabled=false",
        "include_permissions_instructions=false",
        'shell_environment_policy.inherit="core"',
        'shell_environment_policy.exclude=["*PROXY*", "*proxy*", "*KEY*", "*TOKEN*", "*SECRET*"]',
    ]
    argv = ["--json", "--skip-git-repo-check", "--dangerously-bypass-approvals-and-sandbox", "--dangerously-bypass-hook-trust"]
    for o in overrides:
        argv += ["-c", o]
    files = clock_files(".codex/hooks.json", "*")
    base = m.name.rsplit("/", 1)[-1]
    if base != m.name:
        cat = json.loads(CATALOG_COPY.read_text())
        entries = cat["models"] if isinstance(cat, dict) else cat
        plain = next((e for e in entries if e.get("slug") == base), None)
        if plain is not None:
            entries.append({**plain, "slug": m.name})
            files[".codex_catalog.json"] = json.dumps(cat)
            argv[argv.index(f"model_catalog_json={toml_str(CATALOG)}")] = 'model_catalog_json="/home/agent/.codex_catalog.json"'
    return [*argv, "-m", m.name], files


def launch(m: Model, prompt: str, seconds: int) -> Launch:
    args, files = exec_args(m)
    return Launch(["codex", "exec", *args, prompt], files=files)


def resume(m: Model, events) -> list[str] | None:
    """The same thread again (codex exec resume) after a turn that failed once Codex's own retries ran out, or a
    process that ended without finishing its turn , on the run's own key (never switched mid-run). None
    after a completed turn."""
    started = [e.get("thread_id") for e in events if e.get("type") == "thread.started" and e.get("thread_id")]
    turns = [e.get("type") for e in events if e.get("type") in ("turn.completed", "turn.failed")]
    if not started or (turns and turns[-1] == "turn.completed"):
        return None
    return ["codex", "exec", "resume", *exec_args(m)[0], started[-1], RESUME_MESSAGE]





def usage(events, home) -> dict:
    total = {}
    for e in events:
        if e.get("type") == "turn.completed":
            add_usage(total, e.get("usage"))
    return total


def tokens(u: dict) -> dict:
    return {"input": u.get("input_tokens", 0), "cached": u.get("cached_input_tokens", 0),
            "output": u.get("output_tokens", 0), "reasoning": u.get("reasoning_output_tokens", 0)}  # fmt: skip


def stats(events, home) -> dict:
    """Requests: one token_count per model response in Codex's session file. Retries: its "Reconnecting" events."""
    rollouts = sorted(Path(home, ".codex", "sessions").rglob("rollout-*.jsonl"))
    requests = sum((e.get("payload") or {}).get("type") == "token_count" for f in rollouts for e in read_jsonl(f))
    retries = sum(e.get("type") == "error" and str(e.get("message", "")).startswith("Reconnecting") for e in events)
    return {"requests": requests, "stream_retries": retries}


def error(events, home) -> str | None:
    failed = [e for e in events if e.get("type") == "turn.failed"]
    return json.dumps(failed[-1].get("error"))[:300] if failed else None
