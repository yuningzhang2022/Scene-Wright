"""opencode CLI harness (`opencode run --format json`).

Supports four built-in API wires configured via `models.toml`:
  - "responses" (@ai-sdk/openai)
  - "chat"      (@ai-sdk/openai-compatible)
  - "anthropic" (@ai-sdk/anthropic)
  - "google"    (@ai-sdk/google)

Disables external plugins/skills/web tools/sub-agents, connects Blender as a remote MCP server,
and installs a local plugin appending the run clock after non-Blender tool calls.
"""

from __future__ import annotations

import json

from scenewright.harnesses import CLOCK_FILE, HOME, KEY_ENV, MCP_URL, TOOL_TIMEOUT_S, Launch, Model, add_usage, clock_hook_on

RESUME_MESSAGE = "The connection to the model was interrupted. Continue the task from where you left off."
NPM = {"responses": "@ai-sdk/openai", "chat": "@ai-sdk/openai-compatible", "anthropic": "@ai-sdk/anthropic",
       "google": "@ai-sdk/google"}
GEMINI_LEVELS = {"none": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "high",
                 "max": "high"}


def base_url(m: Model) -> str:
    """The provider package's base URL: the channel's /v1 for the OpenAI packages and Anthropic's (it appends
    /messages), the Gemini root /v1beta for Google's (it appends /models/<id>:streamGenerateContent)."""
    if m.wire == "google":
        return m.openai.removesuffix("/").removesuffix("/v1") + "/v1beta"
    return m.openai


def effort_options(m: Model) -> dict:
    """The run's reasoning effort in the provider package's own option: reasoningEffort for the OpenAI
    ones (reasoning_effort / reasoning.effort on the wire); adaptive thinking with output_config.effort for Anthropic's;
    Google's thinkingConfig.thinkingLevel (low/medium/high) with the thoughts' summaries streamed (includeThoughts)."""
    if not m.effort:
        return {}
    if m.wire == "anthropic":
        return {"thinking": {"type": "adaptive"}, "effort": m.effort}
    if m.wire == "google":
        return {"thinkingConfig": {"thinkingLevel": GEMINI_LEVELS.get(m.effort, m.effort), "includeThoughts": True}}
    return {"reasoningEffort": m.effort}
PLUGIN_VERSION = "1.19.0"  # @opencode-ai/plugin, as opencode itself would install it
FLAGS = (
    "DISABLE_MODELS_FETCH", "DISABLE_DEFAULT_PLUGINS", "DISABLE_AUTOUPDATE", "DISABLE_SHARE",
    "DISABLE_LSP_DOWNLOAD", "DISABLE_PROJECT_CONFIG", "DISABLE_CLAUDE_CODE", "DISABLE_EXTERNAL_SKILLS",
)  # fmt: skip


# Local opencode plugin appending the run clock after non-Blender tool calls.
CLOCK_PLUGIN = f"""import {{ readFileSync }} from "node:fs";
function note() {{
  try {{
    const c = JSON.parse(readFileSync("{HOME}/{CLOCK_FILE}", "utf8"));
    const used = Math.max(0, (Date.now() / 1000 - Number(c.started)) / 60), total = Number(c.budget_s) / 60;
    if (!Number.isFinite(used) || !Number.isFinite(total)) return undefined;
    return `[Time: ${{used.toFixed(0)}} of ${{total.toFixed(0)}} minutes used, ${{Math.max(0, total - used).toFixed(0)}} minutes left.]`;
  }} catch {{ return undefined; }}
}}
export const SwClock = async () => ({{
  "tool.execute.after": async (input, output) => {{
    if (String(input.tool).startsWith("blender_")) return;
    const text = note();
    if (text && output && typeof output.output === "string") output.output += "\\n\\n" + text;
  }},
}});
"""

def launch(m: Model, prompt: str, seconds: int) -> Launch:
    model = {
        "name": m.name, "tool_call": True, "attachment": m.vision, "reasoning": bool(m.effort),
        **({"options": effort_options(m)} if m.effort else {}),
        "modalities": {"input": ["text", "image"] if m.vision else ["text"], "output": ["text"]},
        "limit": {"context": m.context, "input": m.context, "output": m.max_output},
    }  # fmt: skip
    config = {
        "$schema": "https://opencode.ai/config.json",
        "autoupdate": False, "share": "disabled", "snapshot": False, "model": f"sw/{m.name}",
        "provider": {"sw": {"npm": NPM[m.wire], "name": "sw",
                            "options": {"baseURL": base_url(m), "apiKey": "{env:" + KEY_ENV + "}"},
                            "models": {m.name: model}}},
        "permission": {"webfetch": "deny", "websearch": "deny", "task": "deny", "skill": "deny"},
        "mcp": {"blender": {"type": "remote", "url": MCP_URL, "oauth": False, "timeout": TOOL_TIMEOUT_S * 1000}},
    }  # fmt: skip
    env = {f"OPENCODE_{f}": "1" for f in FLAGS}
    env["OPENCODE_EXPERIMENTAL_BASH_DEFAULT_TIMEOUT_MS"] = str(TOOL_TIMEOUT_S * 1000)
    env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] = str(m.max_output)
    lock = {"packages": {"": {"dependencies": {"@opencode-ai/plugin": PLUGIN_VERSION}}}}
    files = {
        ".config/opencode/opencode.json": json.dumps(config, indent=1),
        ".config/opencode/node_modules/": "",
        ".config/opencode/package-lock.json": json.dumps(lock),
        **({".config/opencode/plugin/sw_clock.js": CLOCK_PLUGIN} if clock_hook_on() else {}),
    }
    return Launch(argv(m, prompt), env=env, files=files)


def argv(m: Model, message: str, session: str | None = None) -> list[str]:
    return ["opencode", "run", "--format", "json", "--auto", "--print-logs", "--model", f"sw/{m.name}",
            *(["--session", session] if session else ["--title", "scenewright"]), "--dir", "/work", message]  # fmt: skip


def broken_stream(events) -> dict | None:
    """Return the final event if opencode terminated on an error event."""
    last = events[-1] if events else {}
    return last if last.get("type") == "error" else None


GATEWAY_NOTICE = "Could not execute tool(s):"


def gateway_refusal(events) -> tuple[str, str] | None:
    """Detect when an upstream endpoint returned a tool-schema refusal text instead of a tool call."""
    steps = [i for i, e in enumerate(events) if e.get("type") == "step_start"]
    if not steps:
        return None
    tail = events[steps[-1]:]
    finish = [e for e in tail if e.get("type") == "step_finish"]
    if not finish or (finish[-1].get("part") or {}).get("reason") != "stop":
        return None
    for e in reversed(tail):
        text = str((e.get("part") or {}).get("text") or "") if e.get("type") == "text" else ""
        if GATEWAY_NOTICE in text:
            return e.get("sessionID"), text[text.index(GATEWAY_NOTICE) + len(GATEWAY_NOTICE):].strip()[:500]
    return None


def resume(m: Model, events) -> list[str] | None:
    """Resume the same session after an error event or tool-call schema refusal."""
    last = broken_stream(events)
    if last and last.get("sessionID"):
        return argv(m, RESUME_MESSAGE, last["sessionID"])
    refused = gateway_refusal(events)
    if refused and refused[0]:
        return argv(m, f"Your last tool call did not run: the API channel refused it ({refused[1]}). Nothing was "
                       "executed. Re-issue it with all its required arguments and continue the task.", refused[0])
    return None


def usage(events, home) -> dict:
    total = {}
    for e in events:
        part = e.get("part") or {}
        if e.get("type") == "step_finish" or part.get("type") == "step-finish":
            add_usage(total, part.get("tokens"))
            if isinstance(part.get("cost"), (int, float)):
                total["cost"] = total.get("cost", 0) + part["cost"]
    return total


def tokens(u: dict) -> dict:
    cache = u.get("cache") or {}
    return {"input": u.get("input", 0) + cache.get("read", 0) + cache.get("write", 0), "cached": cache.get("read", 0),
            "output": u.get("output", 0) + u.get("reasoning", 0), "reasoning": u.get("reasoning", 0)}  # fmt: skip


def stats(events, home) -> dict:
    """Requests: one step per model request. Retries: opencode retries only inside a request, unseen here;
    the streams it gave up on are the runner's resumes."""
    return {"requests": sum(e.get("type") == "step_start" for e in events), "stream_retries": 0}


def error(events, home) -> str | None:
    """The error opencode ended with (one it resumed from is not reported here)."""
    last = events[-1] if events else {}
    return json.dumps(last.get("error"))[:300] if last.get("type") == "error" else None
