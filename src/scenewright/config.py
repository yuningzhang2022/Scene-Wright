"""Paths, images and models for the commands on the host (stdlib only).

Models and API endpoints come from models.toml at the repository root (copy models.example.toml). A channel names the
environment variable that holds its API key (`key_env`); keys are never written to the repository or to an image.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

ROOT = Path(os.environ.get("SCENEWRIGHT_ROOT") or Path(__file__).resolve().parents[2])  # the repository
SRC = ROOT / "src"
CODE = SRC / "scenewright"  # mounted read-only into the blender and egress containers
BENCH = Path(os.environ.get("SCENEWRIGHT_TASKS") or ROOT / "data" / "tasks")  # data/tasks/<task>/{case.json, input/}
START = BENCH / "_start" / "empty.blend"  # the start scene every task shares: a sun and a sky, nothing else
OUTPUT = Path(os.environ.get("SCENEWRIGHT_OUTPUT") or ROOT / "output")  # output/<harness>/<model>/<YYMMDDHHMMSS>_<task>/
STATE = ROOT / ".state"  # lock files
MODELS = Path(os.environ.get("SCENEWRIGHT_MODELS") or ROOT / "models.toml")
IMAGES = {"agent": "scenewright-agent:latest", "blender": "scenewright-blender:latest"}
LABEL = "sw.project=scenewright"
ROOT_USER = os.getuid() == 0
AGENT_UID = 1000 if ROOT_USER else os.getuid()


def versions() -> dict:
    return tomllib.loads((ROOT / "versions.toml").read_text())


def _models() -> dict:
    if not MODELS.is_file():
        raise SystemExit(f"no {MODELS}: copy models.example.toml to models.toml and fill in your endpoints")
    return tomllib.loads(MODELS.read_text())


def channel_of(entry: dict, harness: str | None) -> str:
    return entry.get("channel_by_harness", {}).get(harness, entry["channel"])


def model(name: str, harness: str | None = None):
    """A model of models.toml: (its Model spec, its channel's name, the channel's API key, the key's variable name)."""
    from scenewright.harnesses import Model

    models = _models()
    if name not in models.get("models", {}):
        raise SystemExit(f"unknown model {name!r}; models.toml has {', '.join(models.get('models', {}))}")
    entry, defaults = models["models"][name], models.get("defaults", {})
    channel_name = channel_of(entry, harness)
    channel = models["channels"][channel_name]
    key_env = channel["key_env"]
    key = os.environ.get(key_env)
    if not key:
        raise SystemExit(f"set {key_env} (the API key of channel {channel_name!r}) in the environment")
    STATE.mkdir(exist_ok=True)
    spec = Model(name=entry.get("id", name), channel=channel_name, openai=channel["base_url"], vision=entry.get("vision", True),
                 context=entry.get("context_window", defaults.get("context_window", 200000)),
                 max_output=defaults.get("max_output_tokens", 32000),
                 effort=entry.get("reasoning_effort", defaults.get("reasoning_effort")) or None,
                 relay_retry=channel.get("relay_retry"), relay_strip_ids=channel.get("relay_strip_ids", False),
                 relay_nest_images=channel.get("relay_nest_images", True), tunnel=channel.get("tunnel"),
                 wire=channel.get("wire", "responses"))
    return spec, channel_name, key, key_env
