"""Entrypoint of the blender container: runs Blender (sw-blender) behind the MCP proxy (sw-proxy, uid 2000).

    python -m scenewright.proxy serve --tools views|frames [--scene scene.blend] [--max-steps N]
    python -m scenewright.proxy finalize

Monitors Blender for crashes, per-request timeouts (OP_LIMIT_S), and memory limits (MEM_LIMIT_GB),
restarting it up to MAX_RESTARTS times from the newest step snapshot and recording restarts in
/logs/blender_restarts.jsonl.
"""

import argparse
import json
import os
import pwd
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from scenewright.proxy import BLENDER_PORT, LOGS, MEM_LIMIT_GB, OP_LIMIT_S, PORT, RENDERS, SCENES, STAGE, TRAJECTORY, WORK

BLENDER_UID, PROXY_UID = pwd.getpwnam("sw-blender").pw_uid, pwd.getpwnam("sw-proxy").pw_uid
CODE_PARENT = "/opt/scenewright"  # the package is mounted at /opt/scenewright/scenewright (docker/compose.yaml)
BOOT = f"{CODE_PARENT}/scenewright/blender/boot.py"
PROXY_PYTHON = "/opt/proxy/bin/python"
STARTUP_TIMEOUT_S = 300
FINALIZE_TIMEOUT_S = 300
TOKEN_FILE = Path("/root/proxy-token")
MAX_RESTARTS = 10
RESTARTS = LOGS / "blender_restarts.jsonl"
OP_LIMIT_S = int(os.environ.get("SW_TEST_OP_LIMIT_S") or OP_LIMIT_S)  # lower only in tests of the watchdog
MEM_LIMIT_GB = float(os.environ.get("SW_TEST_MEM_LIMIT_GB") or MEM_LIMIT_GB)
START_COPY = Path("/root/start.blend")  # the start scene as it was, for a restart before any snapshot
RESTORE = STAGE / "restore.blend"  # what a restarted Blender opens
SIGNALS = {-11: "crashed (segmentation fault)", -6: "crashed (abort)", -7: "crashed (bus error)",
           -9: "was killed (SIGKILL; most likely out of memory)"}
PASSED_ENV = ("PATH", "LANG", "LC_ALL", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES")


class Child:
    def __init__(self, name, uid, argv, env):
        self.name = name
        self.op = None  # (op, step, monotonic start) while boot.py serves a request (Blender only)
        self.log = (LOGS / f"{name}.log").open("a", buffering=1)  # a restarted Blender goes on in the same log
        argv = ["setpriv", f"--reuid={uid}", f"--regid={uid}", "--init-groups", "--", *argv]
        self.proc = subprocess.Popen(argv, env=env, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     errors="replace")  # fmt: skip
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.proc.stdout:
            if line.startswith("SW4_OP begin "):
                _, _, op, step = (line.split() + ["-"])[:4]
                self.op = (op, step, time.monotonic())
            elif line.startswith("SW4_OP end"):
                self.op = None
            self.log.write(line)
            sys.stdout.write(f"[{self.name}] {line}")
            sys.stdout.flush()

    def stop(self, timeout=15):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def user_env(home, **extra):
    env = {k: os.environ[k] for k in PASSED_ENV if k in os.environ}
    env["HOME"] = home
    env.update(extra)
    return env


def prepare_dirs():
    for path, uid, mode in ((TRAJECTORY, PROXY_UID, 0o700), (SCENES, PROXY_UID, 0o755), (STAGE, BLENDER_UID, 0o755)):
        path.mkdir(exist_ok=True)
        os.chown(path, uid, uid)
        path.chmod(mode)
    LOGS.mkdir(exist_ok=True)
    RENDERS.mkdir(exist_ok=True)
    os.chown(RENDERS, BLENDER_UID, BLENDER_UID)


def listening(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
        return True
    except OSError:
        return False


def proxy_up():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def wait_for(check, what, children):
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        for child in children:
            if child.proc.poll() is not None:
                raise SystemExit(f"{child.name} exited (code {child.proc.returncode}) before {what}")
        if check():
            return
        time.sleep(0.5)
    raise SystemExit(f"timed out waiting for {what}")


def rss_gb(pid) -> float:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1 << 20)
    except OSError:
        pass
    return 0.0


def start_blender(scene):
    return Child("blender", BLENDER_UID, ["blender", "-b", "--factory-startup", *([scene] if scene else []), "--python", BOOT],
                 user_env("/home/blender", SW4_CODE_PARENT=CODE_PARENT, SW_BLENDER_PORT=str(BLENDER_PORT), SW4_LIB="/lib",
                          TMPDIR=str(STAGE)))  # fmt: skip


def overrun(blender):
    """Why a running Blender must be stopped now (a request over OP_LIMIT_S, memory over MEM_LIMIT_GB), or None."""
    op = blender.op
    if op is not None and time.monotonic() - op[2] > OP_LIMIT_S:
        limit = f"{OP_LIMIT_S // 60} minutes" if OP_LIMIT_S % 60 == 0 else f"{OP_LIMIT_S} s"
        return f"was stopped: its {op[0]} request ran over {limit}"
    gb = rss_gb(blender.proc.pid)
    if gb > MEM_LIMIT_GB:
        return f"was stopped: it used {gb:.0f} GB of memory (the limit is {MEM_LIMIT_GB:g} GB)"
    return None


def crash_site() -> str | None:
    """Where the agent's code was when Blender crashed: the innermost frame of faulthandler's dump (boot.py turns it on)
    that is the agent's own, e.g. 'line 93 of /work/furniture.py'."""
    try:
        with (LOGS / "blender.log").open("rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - (64 << 10)))
            tail = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    dump = tail.rpartition("Fatal Python error")[2]
    for line in dump.splitlines():
        line = line.strip()
        if not line.startswith('File "') or line.startswith('File "/opt/'):  # Blender's and SceneWright's own code
            continue
        name, _, rest = line[6:].partition('", line ')
        num, _, func = rest.partition(" in ")
        func = "" if func == "<module>" else f", in {func}()"
        if name == "<string>":
            return f"line {num}{func} of code run with exec()"
        if name.startswith("<execute_python"):
            return f"line {num}{func} of the call's code"
        return f"line {num}{func} of {name}"
    return None


def restore_scene():
    """The newest step snapshot (the scene after the last execute_python that finished), else the start scene."""
    snaps = sorted(SCENES.glob("snapshots/step_*.blend"))
    src = snaps[-1] if snaps else START_COPY
    shutil.copyfile(src, RESTORE)
    os.chown(RESTORE, BLENDER_UID, BLENDER_UID)
    step = int(src.stem.split("_")[1]) if snaps else 0
    return (str(src.relative_to(SCENES)) if snaps else "the start scene"), step


def restart(blender, why, n):
    """Start Blender again on restore_scene(); a line in RESTARTS once it listens (or, failing that, why not)."""
    op = blender.op
    t0 = time.monotonic()
    rec = {"n": n, "t": time.time(), "reason": why, "exit_code": blender.proc.returncode,
           "op": op[0] if op else None, "step": op[1] if op else None}
    if why.startswith("crashed"):
        rec["where"] = crash_site()
    try:
        rec["restored"], rec["restored_step"] = restore_scene()
        child = start_blender(str(RESTORE))
        wait_for(lambda: listening(BLENDER_PORT), "the restarted Blender listened", [child])
        rec["restarted"] = True
    except (OSError, SystemExit) as exc:
        child, rec["restarted"], rec["error"] = None, False, str(exc)
    rec["seconds"] = round(time.monotonic() - t0, 1)
    with RESTARTS.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    os.chmod(RESTARTS, 0o644)
    print(f"blender restart {n}: {json.dumps(rec)}", flush=True)
    return child


def main(argv):
    ap = argparse.ArgumentParser(prog="python -m scenewright.proxy serve")
    ap.add_argument("--scene", help="a .blend to open, relative to /work")
    ap.add_argument("--tools", default="views", choices=("views", "frames"))
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args(argv)
    prepare_dirs()
    token = secrets.token_hex(16)
    TOKEN_FILE.write_text(token)
    TOKEN_FILE.chmod(0o600)
    if args.scene:
        shutil.copyfile(WORK / args.scene, START_COPY)
    blender = start_blender(args.scene)
    children = [blender]

    def stop_all(code):
        for child in reversed(children):
            child.stop()
        sys.exit(code)

    signal.signal(signal.SIGTERM, lambda *_: stop_all(0))
    signal.signal(signal.SIGINT, lambda *_: stop_all(0))
    wait_for(lambda: listening(BLENDER_PORT), "Blender's service listened", children)
    proxy = Child("proxy", PROXY_UID,
                  [PROXY_PYTHON, "-m", "scenewright.proxy", "server", "--tools", args.tools, "--max-steps", str(args.max_steps)],
                  user_env("/home/proxy", PYTHONPATH=CODE_PARENT, SW_PROXY_TOKEN=token))  # fmt: skip
    children.append(proxy)
    wait_for(proxy_up, "the proxy was up", children)
    print("SW_READY", flush=True)
    restarts = 0
    while True:
        if proxy.proc.poll() is not None:
            print(f"proxy exited (code {proxy.proc.returncode})", flush=True)
            stop_all(proxy.proc.returncode or 1)
        blender = children[0]
        why = None
        if blender.proc.poll() is not None:
            code = blender.proc.returncode
            why = SIGNALS.get(code, f"exited (code {code})")
        else:
            why = overrun(blender)
            if why:
                blender.proc.kill()
                blender.proc.wait()
        if why:
            print(f"blender {why} (exit code {blender.proc.returncode})", flush=True)
            if restarts >= MAX_RESTARTS:
                with RESTARTS.open("a") as f:
                    f.write(json.dumps({"n": restarts + 1, "t": time.time(), "reason": why, "restarted": False,
                                        "error": f"no more restarts ({MAX_RESTARTS} done)"}) + "\n")
                stop_all(1)
            restarts += 1
            child = restart(blender, why, restarts)
            if child is None:
                stop_all(1)
            children[0] = child
        time.sleep(0.5)


def finalize(argv):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/finalize", method="POST",
                                 headers={"Authorization": f"Bearer {TOKEN_FILE.read_text().strip()}"})
    with urllib.request.urlopen(req, timeout=FINALIZE_TIMEOUT_S) as r:
        print(json.dumps(json.load(r), indent=1))
