"""Agent harness adapters (opencode, codex, claude, gemini).

Each harness module implements:
    launch(model, prompt, seconds) -> Launch    command, environment, and home files
    usage(events, home) -> dict                 raw token usage from harness output
    tokens(usage) -> dict                       normalized {input, cached, output, reasoning}
    stats(events, home) -> dict                 request and retry statistics
    error(events, home) -> str | None           terminal error summary, if any
    resume(model, events) -> argv | None        optional resume command after transient failure
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

MCP_URL = "http://blender:8000/mcp"
KEY_ENV = "SW_API_KEY"
HOME = "/home/agent"
TOOL_TIMEOUT_S = 600  # one tool call or shell command; the proxy gives up on a Blender call at the same time
STREAM_IDLE_S = 900  # a channel may stay silent this long while the model reasons


# The clock for the harness's own tools: the proxy ends every Blender reply with the time used and left
# (proxy/server.clock_note), but an agent working in its shell saw no clock for up to 45 minutes (claude, astra). A
# PostToolUse hook (Claude Code's settings.json, Codex's hooks.json; Gemini CLI's AfterTool in its settings.json: the
# same input and output) adds the same line after each of the harness's own tool calls; it reads CLOCK_FILE, which
# the runner writes with logs/clock.json.
CLOCK_FILE = ".sw4/clock.json"  # under the home
CLOCK_HOOK_FILE = ".sw4/clock_hook.py"
CLOCK_HOOK = f'''import json, sys, time
try:
    d = json.load(sys.stdin)
except ValueError:
    d = {{}}
if "[Time:" in json.dumps(d.get("tool_response", "")):  # a Blender tool: the proxy's own line is there already
    sys.exit(0)
try:
    c = json.load(open("{HOME}/{CLOCK_FILE}"))
    used, total = max(0.0, (time.time() - float(c["started"])) / 60), float(c["budget_s"]) / 60
except (OSError, ValueError, KeyError, TypeError):
    sys.exit(0)
note = f"[Time: {{used:.0f}} of {{total:.0f}} minutes used, {{max(0.0, total - used):.0f}} minutes left.]"
event = d.get("hook_event_name") or "PostToolUse"  # Gemini CLI: AfterTool
print(json.dumps({{"hookSpecificOutput": {{"hookEventName": event, "additionalContext": note}}}}))
'''


def clock_hook_on() -> bool:
    """Return False when SW_CLOCK_HOOK=off disables the PostToolUse clock hook."""
    return os.environ.get("SW_CLOCK_HOOK", "on") != "off"


def clock_files(config_path: str, matcher: str) -> dict[str, str]:
    """The home files that install the clock hook (none when clock_hook_on() is false)."""
    if not clock_hook_on():
        return {}
    return {CLOCK_HOOK_FILE: CLOCK_HOOK, config_path: json.dumps(clock_hooks(matcher), indent=1)}


def clock_hooks(matcher: str, event: str = "PostToolUse", timeout: int = 10) -> dict:
    """The hooks setting that runs CLOCK_HOOK after matching tools: Claude Code settings.json / Codex hooks.json as
    is (timeout in s); Gemini CLI puts its "hooks" in its settings.json (event AfterTool, timeout in ms)."""
    hook = {"type": "command", "command": f"python3 {HOME}/{CLOCK_HOOK_FILE}", "timeout": timeout}
    return {"hooks": {event: [{"matcher": matcher, "hooks": [hook]}]}}


@dataclass(frozen=True)
class Model:
    name: str  # its id on the channel
    channel: str
    openai: str  # base URL, .../v1
    vision: bool = True
    context: int = 200_000
    max_output: int = 128_000
    effort: str | None = None  # reasoning effort; None leaves it to the harness and the channel
    relay_retry: dict | None = None  # the channel's retry policy for a relay in front of it (agy, gemini; models.toml)
    relay_strip_ids: bool = False  # the relay takes the ids out of function responses (models.toml)
    relay_nest_images: bool = True  # gemini: the relay moves a tool's image into its function response (models.toml)
    tunnel: str | None = None  # "ip:port" the egress proxy connects to for this channel instead of its host (models.toml tunnel)
    wire: str = "responses"  # the API opencode speaks to the channel (models.toml): "responses", "chat", "anthropic", "google"


@dataclass
class Launch:
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)  # path under the home -> content; "x/" makes a dir


def toml_str(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def read_jsonl(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def add_usage(total: dict, usage: dict | None) -> dict:
    """Sum token counts, nested dicts included."""
    for k, v in (usage or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            total[k] = total.get(k, 0) + v
        elif isinstance(v, dict):
            add_usage(total.setdefault(k, {}), v)
    return total


def get(name: str):
    from scenewright.harnesses import claude, codex, gemini, opencode

    harnesses = {"opencode": opencode, "codex": codex, "claude": claude, "gemini": gemini}
    if name not in harnesses:
        raise SystemExit(f"unknown harness {name!r}; there are {', '.join(harnesses)}")
    return harnesses[name]


NAMES = ("opencode", "codex", "claude", "gemini")
