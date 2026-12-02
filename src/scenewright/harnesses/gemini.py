"""Gemini CLI harness (`gemini --prompt --output-format stream-json` over the Gemini API).

Uses `scenewright-agent-gemini:latest`, routes requests through the local container relay
(`docker/agent/agy_relay.py`), applies `docker/agent-gemini/patch_cli.py` for non-interactive
container execution, and connects Blender via HTTP MCP.
"""

from __future__ import annotations

import json

from scenewright import config
from scenewright.harnesses import (
    CLOCK_HOOK, CLOCK_HOOK_FILE, KEY_ENV, MCP_URL, TOOL_TIMEOUT_S, Launch, Model, clock_hook_on, clock_hooks, read_jsonl,
)

IMAGE = "scenewright-agent-gemini:latest"  # runner: this harness's agent image
RELAY = "/opt/agy/relay.py"  # docker/compose.yaml mounts v4's relay here
RELAY_PORT = 8765
RELAY_LOG = "/home/agent/agy_relay.jsonl"
PATCH = ".sw4/patch_cli.py"  # in the run's home; docker/agent-gemini/patch_cli.py
CLI_PKG = "/opt/node/lib/node_modules/@google/gemini-cli"
CLI_COPY = "/tmp/sw4-gemini-cli"  # the patched copy, in the container's own filesystem
OFF_TOOLS = ["google_web_search", "web_fetch", "ask_user"]
NO_TEXT = "no final response text"
RESUME_MESSAGE = ("Your last reply came back empty (reasoning only, no text and no tool call). Continue the task from where "
                  "you left off.")
THINKING = {"high": {"thinkingLevel": "HIGH"}, "medium": {"thinkingLevel": "MEDIUM"}, "low": {"thinkingLevel": "LOW"}}

SCRIPT = (
    f'python3 {RELAY} {RELAY_PORT} "$SW_AGY_UPSTREAM" {RELAY_LOG} 2>>/home/agent/agy_relay.err & '
    f"for i in $(seq 50); do (exec 3<>/dev/tcp/127.0.0.1/{RELAY_PORT}) 2>/dev/null && break; sleep 0.1; done; "
    f"python3 /home/agent/{PATCH} {CLI_PKG} {CLI_COPY} || exit 1; "
    f'unset {KEY_ENV}; GEMINI_API_KEY=relay NODE_PATH={CLI_PKG.rsplit("/", 2)[0]} exec "$@"'
)


def launch(m: Model, prompt: str, seconds: int) -> Launch:
    settings = {
        "security": {"auth": {"selectedType": "gemini-api-key"}, "folderTrust": {"enabled": False}},
        "general": {"enableAutoUpdate": False, "enableAutoUpdateNotification": False, "checkpointing": {"enabled": False}},
        "privacy": {"usageStatisticsEnabled": False},
        "telemetry": {"enabled": False},
        "tools": {"exclude": OFF_TOOLS, "shell": {"enableInteractiveShell": False}},
        "experimental": {"enableAgents": False},
        "model": {"disableLoopDetection": True, "skipNextSpeakerCheck": True},
        "skills": {"enabled": False},
        "mcpServers": {"blender": {"httpUrl": MCP_URL, "trust": True, "timeout": TOOL_TIMEOUT_S * 1000}},
    }
    env = {
        "SW_AGY_UPSTREAM": m.openai.removesuffix("/").removesuffix("/v1"),
        "GOOGLE_GEMINI_BASE_URL": f"http://127.0.0.1:{RELAY_PORT}",
        "GEMINI_CLI_NO_RELAUNCH": "true",
        "SW_RELAY_NEST_IMAGES": "1" if m.relay_nest_images else "0",
        "SW_RELAY_EARLY_HEADERS": "1",
        "SW_RELAY_MODEL": m.name,
    }
    if m.effort in THINKING:
        env["SW_AGY_THINKING"] = json.dumps(THINKING[m.effort])
    if m.relay_retry:
        env["SW_AGY_RETRY"] = json.dumps(m.relay_retry)
    if m.relay_strip_ids:
        env["SW_RELAY_STRIP_IDS"] = "1"
    files = {}
    if clock_hook_on():  # the run's clock after its own tools (harnesses.CLOCK_HOOK; Blender's replies carry it already)
        settings |= clock_hooks("*", "AfterTool", 10_000)
        files[CLOCK_HOOK_FILE] = CLOCK_HOOK
    files[".gemini/settings.json"] = json.dumps(settings, indent=1)
    files[PATCH] = (config.ROOT / "docker" / "agent-gemini" / "patch_cli.py").read_text()
    return Launch(argv(m, prompt), env=env, files=files)


def argv(m: Model, prompt: str, resume: bool = False) -> list[str]:
    cli = ["node", f"{CLI_COPY}/bundle/gemini.js", *(["--resume", "latest"] if resume else []), "--prompt", prompt,
           "--model", m.name, "--output-format", "stream-json", "--approval-mode", "yolo"]
    return ["bash", "-c", SCRIPT, "gemini-launch", *cli]


def last_launch(events) -> list:
    """The events of the latest launch (agent.jsonl holds every launch's: each starts with an init event)."""
    starts = [i for i, e in enumerate(events) if e.get("type") == "init"]
    return events[starts[-1]:] if starts else events


def resume(m: Model, events) -> list[str] | None:
    """The command that resumes the session after Gemini CLI ended on a reply of thoughts only; None otherwise."""
    tail = last_launch(events)
    r = result(tail)
    if r.get("status") == "error" and any(NO_TEXT in str(e.get("message")) for e in tail if e.get("type") == "error"):
        return argv(m, RESUME_MESSAGE, resume=True)
    return None


def result(events) -> dict:
    last = [e for e in events if e.get("type") == "result"]
    return last[-1] if last else {}


def usage(events, home) -> dict:
    """Sum token usage from result events, falling back to per-request relay logs on timeout."""
    results = [e for e in events if e.get("type") == "result" and e.get("stats")]
    if results and len(results) >= sum(e.get("type") == "init" for e in events):
        total = {}
        for r in results:
            for k, v in r["stats"].items():
                if isinstance(v, (int, float)):
                    total[k] = total.get(k, 0) + v
        return total
    log = read_jsonl(home / "agy_relay.jsonl") if home is not None else []
    total = {"input_tokens": 0, "cached": 0, "output_tokens": 0, "from": 0}
    for r in log:
        u = r.get("usage") or {}
        if "enerateContent" in r.get("path", "") and u:
            total["input_tokens"] += u.get("promptTokenCount", 0)
            total["cached"] += u.get("cachedContentTokenCount", 0)
            total["output_tokens"] += u.get("candidatesTokenCount", 0) + (r.get("thoughts") or 0)
            total["from"] += 1  # requests counted from the relay log
    return total if total["from"] else {}


def tokens(u: dict) -> dict:
    """Gemini CLI's input_tokens include the cached ones (input = the uncached part); its output_tokens hold
    the thoughts too (it reports no separate count)."""
    return {"input": u.get("input_tokens", 0), "cached": u.get("cached", 0), "output": u.get("output_tokens", 0),
            "reasoning": 0}


def stats(events, home) -> dict:
    log = read_jsonl(home / "agy_relay.jsonl") if home is not None else []
    main = [r for r in log if "enerateContent" in r.get("path", "")]
    return {"requests": len(main), "stream_retries": sum(r.get("status") != 200 for r in main),
            "relay_retries": sum(r.get("retries", 0) for r in main),
            "dropped_tools": sorted({t for r in log for t in r.get("dropped") or []}),
            "blocked_calls": sum(len(r.get("blocked") or []) for r in log),
            "broken_streams": sum(str(r.get("error", "")).startswith("broken stream") for r in log),
            "models": sorted({r["path"].split("/models/")[-1].split(":")[0] for r in main if "/models/" in r.get("path", "")})}


def error(events, home) -> str | None:
    r = result(events)
    if r and r.get("status") != "success":
        return json.dumps({"status": r.get("status"), "error": r.get("error")})[:300]
    if not r:
        errs = [e.get("message") for e in events if e.get("type") == "error" and e.get("severity") == "error"]
        return json.dumps({"status": "no result", "error": errs[-1] if errs else None})[:300]
    return None
