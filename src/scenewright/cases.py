"""A task package: data/tasks/<task>/case.json and input/ (prompt.md, views.json and views/, or video/)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from scenewright import config


@dataclass(frozen=True)
class Case:
    id: str
    root: Path
    scene: str
    kind: str
    task: str
    modality: str
    tools: str
    budget_s: int
    max_steps: int | None
    version: int
    start: Path | None = None  # the scene the agent starts from (a sun and a sky)


def load(case_id: str) -> Case:
    root = config.BENCH / case_id
    if not (root / "case.json").is_file():
        raise SystemExit(f"no task {case_id!r} under {config.BENCH} (see data/README.md)")
    d = json.loads((root / "case.json").read_text())
    return Case(id=case_id, root=root, scene=d["scene"], kind=d["kind"], task=d["task"], modality=d["modality"],
                tools=d["tools"], budget_s=d["budget"]["seconds"], max_steps=d["budget"].get("steps"), version=d["version"],
                start=config.START)


def all_ids() -> list[str]:
    return sorted(p.name for p in config.BENCH.iterdir() if (p / "case.json").is_file()) if config.BENCH.is_dir() else []
