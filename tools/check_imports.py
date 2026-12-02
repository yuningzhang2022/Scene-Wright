#!/usr/bin/env python3
"""Smoke check: every module compiles, the host side imports, the harnesses load, the tasks are found.
    python3 tools/check_imports.py"""
import compileall, pathlib, sys

R = pathlib.Path(__file__).resolve().parents[1]
ok = all(compileall.compile_dir(str(R / d), quiet=1) for d in ("src", "eval", "tools"))
sys.path.insert(0, str(R / "src"))
import scenewright.cases as cases  # noqa: E402
import scenewright.harnesses as harnesses  # noqa: E402
import scenewright.runner  # noqa: E402,F401

for n in harnesses.NAMES:
    harnesses.get(n)
print("compiled" if ok else "COMPILE ERRORS", "| harnesses", ", ".join(harnesses.NAMES), "| tasks", len(cases.all_ids()))
sys.exit(0 if ok else 1)
