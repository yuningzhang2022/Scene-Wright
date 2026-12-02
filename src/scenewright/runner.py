"""Run one task with one harness and one model (harness in the agent container, Blender behind the MCP proxy).

    python -m scenewright run S1_001_T1 --harness opencode --model my-model --gpu 0

Each run writes to output/<harness>/<model>/<YYMMDDHHMMSS>_<case>/. docker/compose.yaml mounts:

    input/       task input/ (read-only for both containers)
    work/        agent workspace, shared with Blender; scene.blend = start scene (sun and sky only)
    home/        harness home directory
    trajectory/  MCP proxy logs (calls, tool list, images, summary)
    scenes/      per-step snapshots, submissions, submission.blend, final.blend
    logs/        Blender and proxy logs
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from scenewright import cases, config, gpu as gpus, harnesses, network

COMPOSE = config.ROOT / "docker" / "compose.yaml"
KILL_GRACE_S = 30
MAX_RESUMES = 2
MIN_RESUME_S = 120
FINALIZE_TIMEOUT_S = 330
TEXT_SUFFIXES = {".json", ".jsonl", ".txt", ".log", ".md", ".py", ".sh", ".toml", ".yaml", ".yml", ".csv", ""}


def sh(cmd, **kw):
    return subprocess.run(cmd, text=True, **kw)


def image_id(name: str) -> str:
    return sh(["docker", "image", "inspect", "-f", "{{.Id}}", name], capture_output=True, check=True).stdout.strip()


def code_sha256() -> str:
    h = hashlib.sha256()
    for path in sorted(config.CODE.rglob("*.py")):
        h.update(str(path.relative_to(config.CODE)).encode() + b"\0" + path.read_bytes())
    return h.hexdigest()


def chown_tree(path: Path, uid: int = config.AGENT_UID) -> None:
    for p in [path, *path.rglob("*")]:
        os.chown(p, uid, uid, follow_symlinks=False)


def run_agent(path: Path, container: str, launch, h, spec, key: str, seconds: int) -> dict:
    env_args = [a for k, v in launch.env.items() for a in ("-e", f"{k}={v}")]
    t0, argv, resumes = time.time(), launch.argv, []
    while True:
        left = int(seconds - (time.time() - t0))
        with (path / "agent.jsonl").open("a") as out, (path / "agent_stderr.txt").open("a") as err:
            done = sh(["docker", "exec", *env_args, "-e", harnesses.KEY_ENV, container,
                       "timeout", "-k", str(KILL_GRACE_S), str(left), *argv],
                      env={**os.environ, harnesses.KEY_ENV: key}, stdin=subprocess.DEVNULL, stdout=out, stderr=err)  # fmt: skip
        timed_out = done.returncode in (124, 137)
        if timed_out or len(resumes) >= MAX_RESUMES or seconds - (time.time() - t0) < MIN_RESUME_S:
            break
        events = harnesses.read_jsonl(path / "agent.jsonl")
        argv = getattr(h, "resume", lambda *_: None)(spec, events)
        if argv is None:
            break
        resumes.append({"after_s": round(time.time() - t0, 1), "exit_code": done.returncode, "error": json.dumps(events[-1])[:300] if events else None})
    return {"exit_code": done.returncode, "timed_out": timed_out, "seconds": round(time.time() - t0, 1), "resumes": resumes}


def write_home(home: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = home / rel
        if rel.endswith("/"):
            p.mkdir(parents=True, exist_ok=True)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
    chown_tree(home)


def pinned_hosts(*urls: str) -> dict[str, list[str]]:
    """Each URL's host and its IPv4 addresses now: the egress proxy's allowlist (scenewright.egress)."""
    out = {}
    for host in sorted({urlsplit(u).hostname for u in urls if u}):
        out[host] = sorted({a[4][0] for a in socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_STREAM)})
    return out


def egress_record(compose_log: Path) -> dict:
    """What the agent's container asked the egress proxy for: tunnels opened per host, requests refused per target."""
    tunnels, refused = {}, {}
    for line in compose_log.read_text(errors="replace").splitlines():
        _, sep, rest = line.partition("[egress] ")
        if not sep:
            continue
        try:
            e = json.loads(rest)
        except ValueError:
            continue
        if "target" not in e:
            continue
        book = tunnels if e.get("allowed") else refused
        book[e["target"]] = book.get(e["target"], 0) + 1
    return {"tunnels": tunnels, "refused": refused}


def scrub(root: Path, secret: str) -> list[str]:
    found, needle = [], secret.encode()
    for p in root.rglob("*"):
        if p.is_symlink() or not p.is_file() or p.stat().st_size > 256 << 20:
            continue
        data = p.read_bytes()
        if needle in data:
            found.append(str(p.relative_to(root)))
            if p.suffix.lower() in TEXT_SUFFIXES:
                p.write_bytes(data.replace(needle, b"<" + harnesses.KEY_ENV.encode() + b">"))
    return found


def new_run_dir(harness: str, model: str, case_id: str) -> Path:
    while True:
        p = config.OUTPUT / harness / model / f"{datetime.now():%y%m%d%H%M%S}_{case_id}"
        try:
            p.mkdir(parents=True)
            return p
        except FileExistsError:
            time.sleep(1)


def jpeg_only(inp: Path) -> None:
    """Switch input views to JPEG copies only (removing PNGs and updating views.json and prompt.md)."""
    vj = inp / "views.json"
    if not vj.exists():
        return  # video kinds: the frames are JPEG already
    views = json.loads(vj.read_text())
    for v in views:
        (inp / v["file"]).unlink(missing_ok=True)
        v["file"] = v["send"]
    vj.write_text(json.dumps(views, indent=1))
    p = inp / "prompt.md"
    p.write_text(p.read_text().replace("/work/input/views/view_<i>.png", "/work/input/views/view_<i>.jpg"))


def prepare(case: cases.Case, run: Path, images: dict[str, str], jpeg_input: bool = False) -> dict:
    for sub in ("work", "input", "home", "trajectory", "scenes", "logs"):
        (run / sub).mkdir()
    for sub in ("work", "home"):
        os.chown(run / sub, config.AGENT_UID, config.AGENT_UID)
    shutil.copytree(case.root / "input", run / "input", dirs_exist_ok=True)
    if jpeg_input:
        jpeg_only(run / "input")
    shutil.copy2(case.start or case.gt / "gt" / "empty.blend", run / "work" / "scene.blend")  # the start scene: sun and sky only
    os.chown(run / "work" / "scene.blend", config.AGENT_UID, config.AGENT_UID)
    return {"SW_RUN": str(run), "SW_CODE": str(config.CODE), "SW_UID": str(config.AGENT_UID),
            "SW_AGENT_IMAGE": images["agent"], "SW_BLENDER_IMAGE": images["blender"], "SW_TOOLS": case.tools,
            "SW_MAX_STEPS": str(case.max_steps or 0), "SW_RELAY": str(config.ROOT / "docker" / "agent" / "agy_relay.py")}


def run(case_id: str, harness: str, model: str, gpu: str, images=None, jpeg_input: bool = False, budget_s: int | None = None) -> Path:
    case = cases.load(case_id)
    if budget_s:  # a shorter run than the task's budget (smoke tests); the paper's runs used the task's 3600 s
        case = dataclasses.replace(case, budget_s=budget_s)
    h = harnesses.get(harness)
    images = images or {**config.IMAGES, **({"agent": h.IMAGE} if getattr(h, "IMAGE", None) else {})}  # gemini: its own image
    spec, channel, key, key_name = config.model(model, harness)
    path = new_run_dir(harness, model, case.id)
    project = f"scenewright-{path.name.lower()}-{secrets.token_hex(3)}"
    record = {
        "schema": "sw4-run-v1", "run": path.name,
        "case": {"id": case.id, "scene": case.scene, "kind": case.kind, "modality": case.modality, "tools": case.tools,
                 "version": case.version, "budget": {"seconds": case.budget_s, "steps": case.max_steps}},
        "harness": harness, "model": model, "channel": channel, "reasoning_effort": spec.effort, "gpu": gpu,
        "images": {k: [v, image_id(v)] for k, v in images.items()}, "code_sha256": code_sha256(), "versions": config.versions(),
        "started": time.time(), "load": json.loads(os.environ["SW_LOAD"]) if os.environ.get("SW_LOAD") else None,
        "input_images": "jpeg" if jpeg_input else "png+jpeg",
        "clock_hook": harnesses.clock_hook_on(),  # the time line after the harness's own tools (harnesses.CLOCK_HOOK)
        "key": key_name,  # the environment variable the channel's key came from (the key itself is never recorded)
    }
    variables = prepare(case, path, images, jpeg_input)
    record["egress_lan_blocked"] = network.ensure()
    variables["SW_NETWORK"] = network.create_internal(f"{project}-internal")
    allow = pinned_hosts(spec.openai)
    if spec.tunnel:  # the channel's host through a fixed forward (models.toml tunnel), not its own addresses
        allow = {host: [spec.tunnel] for host in allow}
    variables["SW_EGRESS_ALLOW"] = ";".join(f"{host}={','.join(ips)}" for host, ips in allow.items())
    record["egress"] = {"allow": allow}  # the agent's container reaches these through scenewright.egress, and nothing else
    override = path / "compose.run.json"
    override.write_text(json.dumps({"services": {"blender": gpus.compose(gpu)}}, indent=1))
    compose = ["docker", "compose", "-p", project, "-f", str(COMPOSE), "-f", str(override)]
    env = {**os.environ, **variables}
    try:
        sh([*compose, "up", "-d", "--wait"], env=env, check=True, capture_output=True)
        record["ready"] = time.time()
        text = (path / "input" / "prompt.md").read_text()
        (path / "prompt.md").write_text(text)
        record["prompt_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        launch = h.launch(spec, text, case.budget_s)
        write_home(path / "home", launch.files)
        container = sh([*compose, "ps", "-q", "agent"], env=env, capture_output=True, check=True).stdout.strip()
        # the proxy ends every tool reply with the time used and left (proxy/server.clock_note); without the file it
        # leaves the line out
        try:
            clock = json.dumps({"started": time.time(), "budget_s": case.budget_s})
            (path / "logs" / "clock.json").write_text(clock)
            if record["clock_hook"]:  # the harnesses' clock hook reads it (harnesses.CLOCK_HOOK)
                (path / "home" / harnesses.CLOCK_FILE).parent.mkdir(parents=True, exist_ok=True)
                (path / "home" / harnesses.CLOCK_FILE).write_text(clock)
        except OSError as exc:
            record["clock_error"] = repr(exc)
        record["agent"] = run_agent(path, container, launch, h, spec, key, case.budget_s)
        sh([*compose, "exec", "-T", "blender", "/opt/proxy/bin/python", "-m", "scenewright.proxy", "finalize"],
           env=env, capture_output=True, timeout=FINALIZE_TIMEOUT_S)
    except subprocess.CalledProcessError as exc:
        record["setup_error"] = f"{exc.cmd[:4]} exit {exc.returncode}: {(exc.stderr or '')[-1500:]}"
    except subprocess.TimeoutExpired as exc:
        record["finalize_error"] = repr(exc)
    finally:
        with (path / "compose.log").open("w") as log:
            sh([*compose, "logs", "--no-color", "--timestamps"], env=env, stdout=log, stderr=subprocess.STDOUT)
        record["egress"].update(egress_record(path / "compose.log"))
        sh([*compose, "down", "--timeout", "20"], env=env, capture_output=True)
        network.remove_internal(variables["SW_NETWORK"])
        finish(path, record, h, [key], images["blender"])
    return path


def reclaim(path: Path, image: str) -> None:
    if not config.ROOT_USER:
        sh(["docker", "run", "--rm", "--network", "none", "--label", config.LABEL, "-v", f"{path}:/r", image,
            "chown", "-R", f"{config.AGENT_UID}:{config.AGENT_UID}", "/r"], capture_output=True)


def finish(path: Path, record: dict, h, keys: list[str], blender_image: str) -> None:
    reclaim(path, blender_image)
    try:
        record["proxy"] = json.loads((path / "trajectory" / "summary.json").read_text())
    except (OSError, ValueError):
        record["proxy"] = None
    events = harnesses.read_jsonl(path / "agent.jsonl")
    for field, read in (("usage", h.usage), ("agent_error", h.error), ("agent_stats", h.stats)):
        try:
            record[field] = read(events, path / "home")
        except Exception as exc:  # noqa: BLE001
            record[field] = {"error": repr(exc)}
    try:
        record["tokens"] = h.tokens(record["usage"]) if isinstance(record.get("usage"), dict) else None
    except Exception:  # noqa: BLE001
        record["tokens"] = None
    submitted = (path / "scenes" / "submission.blend").is_file()
    answer = path / "scenes" / ("submission.blend" if submitted else "final.blend")
    record["submitted"] = submitted
    record["answer"] = str(answer.relative_to(path)) if answer.is_file() else None
    record["key_found_in"] = sorted({f for key in keys for f in scrub(path, key)})
    record["ended"] = time.time()
    (path / "run.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="scenewright run", description=__doc__.splitlines()[0])
    ap.add_argument("case")
    ap.add_argument("--harness", required=True, choices=harnesses.NAMES)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--jpeg-input", action="store_true", help="use JPEG input views only")
    ap.add_argument("--budget", type=int, help="override task time budget in seconds")
    args = ap.parse_args(argv)
    print(run(args.case, args.harness, args.model, args.gpu, jpeg_input=args.jpeg_input, budget_s=args.budget))
