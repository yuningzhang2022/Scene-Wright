"""The proxy server: the agent's only way to Blender (MCP over streamable HTTP), port 8000.

    python -m scenewright.proxy server --tools views|frames [--max-steps N]

Tools (the case decides between get_view and get_frame):

    get_view(index)               an input image (1-based) with its camera                       [views cases]
    get_frame(time_s | frame)     the walkthrough frame nearest a time, with its camera          [frames cases]
    get_scene_info()              what the open scene holds: roots by sw_category, footprints, untagged roots
    get_object_info(name)         one object in detail
    execute_python(code)          Python in Blender (bpy), one namespace kept across calls
    render_view(view | frame | position+look_at, ...)   a render of the scene (Cycles), returned as an image
    submit()                      save the open scene as the answer (the last submission is graded)

Records, out of Blender's reach (uid 2000): /trajectory/mcp_calls.jsonl (every call: arguments, result, timing;
images go to tool_images/), tool_lists.jsonl, mcp_tools.json, summary.json; /scenes/snapshots/step_NNNN.{json,blend}
after every execute_python (items.extract's summary of the scene, and the scene), submissions/ and submission.blend,
final.blend when the run ends. Blender saves into /stage; the proxy copies regular files only.

When Blender stops during a call (it crashed, or serve.py stopped it for time or memory), serve.py starts it again on
the newest snapshot and logs it in /logs/blender_restarts.jsonl; the call waits for that line and answers with what
happened and from which step the scene was restored (restart_notice). summary.json counts the restarts.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import socket
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio
import uvicorn
from mcp import types
from mcp.server.lowlevel import Server
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from scenewright.proxy import BLENDER_PORT, INPUT, LOGS, PORT, RENDERS, SCENES, STAGE, TRAJECTORY

CALL_TIMEOUT_S = 600
RESTARTS = LOGS / "blender_restarts.jsonl"  # serve.py's, one line per restart of Blender
RESTART_WAIT_S = 330  # serve.py gives a restarted Blender up to 300 s to listen
LOOPBACK = {"127.0.0.1", "::1"}
FINALIZE_WAIT_S = 120
RENDER_MAX = (1600, 1600)  # render_view's largest image
CLOCK = LOGS / "clock.json"  # runner.py writes {started, budget_s} as it starts the agent (/logs: the host may write it, the agent never sees it)


def clock_note() -> str | None:
    """Elapsed and remaining time notice appended to every MCP tool reply."""
    try:
        c = json.loads(CLOCK.read_text())
        used = max(0.0, (time.time() - float(c["started"])) / 60)
        total = float(c["budget_s"]) / 60
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return f"[Time: {used:.0f} of {total:.0f} minutes used, {max(0.0, total - used):.0f} minutes left.]"

NUM = {"type": "number"}
VEC3 = {"type": "array", "items": NUM, "minItems": 3, "maxItems": 3}


def tool(name: str, description: str, props: dict | None = None, required: list[str] | None = None) -> types.Tool:
    schema = {"type": "object", "properties": props or {}, "additionalProperties": False}
    if required:
        schema["required"] = required
    return types.Tool(name=name, description=description, inputSchema=schema)


VIEW_TOOL = tool("get_view", "Return input image number `index` (1-based, see the task) with its camera: position, "
                 "matrix_world (camera to world; the camera looks down its local -Z with +Y up), lens and sensor, "
                 "intrinsics K in pixels and the 3x4 OpenCV world-to-camera matrix. The file is also under "
                 "/work/input/views/.", {"index": {"type": "integer", "minimum": 1}}, ["index"])
FRAME_TOOL = tool("get_frame", "Return the walkthrough frame nearest `time_s` seconds (or frame number `frame`) with its "
                  "camera (as get_view describes). The video is /work/input/video/walk.mp4; frames are also under "
                  "/work/input/video/frames/.", {"time_s": NUM, "frame": {"type": "integer", "minimum": 0}})
SCENE_INFO_PRE_S5 = tool("get_scene_info", "Summarise the open scene: its roots by sw_category with their footprint centre, size, base "
                         "height and yaw; ground pieces; roots without a category (still scored as geometry and appearance, but with no "
                         "class, so wrong when each class is compared on its own).")
COMMON = [
    tool("get_scene_info", "Summarise the open scene: its roots by sw_category (and sw_type where set) with their footprint "
         "centre, size, base height and yaw; ground pieces; roots without a category (still scored as geometry and appearance, but with no "
         "class, so wrong when each class is compared on its own)."),
    tool("get_object_info", "Details of one object: transform, dimensions, parent and children, custom properties, "
         "mesh size and materials, and the root it belongs to with its footprint and height.",
         {"name": {"type": "string"}}, ["name"]),
    tool("execute_python", "Run Python in Blender 4.5 (bpy is imported; variables persist between calls). Returns "
         "stdout, stderr and any traceback. This is how you build and change the scene.", {"code": {"type": "string"}}, ["code"]),
    tool("render_view", "Render the open scene (Cycles, quick) as it is rendered for scoring (emission off, no compositing) "
         "and return the image. Give `view` (an input image's "
         "number: the same camera) or `frame` (a walkthrough frame number: that frame's camera), or your own camera "
         "with `position` and `look_at` (metres) and optionally `lens_mm` (default 24, 36 mm sensor), `width` and "
         "`height` (pixels, default 960x540, at most 1600).",
         {"view": {"type": "integer", "minimum": 1}, "frame": {"type": "integer", "minimum": 0}, "position": VEC3,
          "look_at": VEC3, "lens_mm": NUM, "width": {"type": "integer"}, "height": {"type": "integer"}}),
]
SUBMIT_TOOL = tool("submit", "Save the open scene as your answer. You may keep working and submit again; the last "
                   "submission is graded. It does not count against the tool budget.")
READ_ONLY = {"get_view", "get_frame", "get_scene_info", "get_object_info", "render_view"}


class Blender:
    """One connection to boot.py; one request at a time (the proxy holds a lock)."""

    def __init__(self):
        self.sock = None
        self.f = None

    def _connect(self):
        self.sock = socket.create_connection(("127.0.0.1", BLENDER_PORT), timeout=CALL_TIMEOUT_S)
        self.f = self.sock.makefile("rwb")

    def drop(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = self.f = None

    def call(self, op: str, **kw) -> dict:
        if self.f is None:
            self._connect()
        self.f.write((json.dumps({"op": op, **kw}) + "\n").encode())
        self.f.flush()
        line = self.f.readline()
        if not line:
            self.f = None
            raise ConnectionError("Blender closed the connection")
        return json.loads(line)


@dataclass
class State:
    tools: list[types.Tool]
    max_steps: int | None
    blender: Blender = field(default_factory=Blender)
    step: int = 0
    counted: int = 0
    submissions: int = 0
    submitted_at: int = -1
    closed: bool = False
    summary: dict | None = None
    renders: int = 0
    lock: anyio.Lock = field(default_factory=anyio.Lock)
    ending: anyio.Lock = field(default_factory=anyio.Lock)
    views: list[dict] = field(default_factory=list)
    walk: dict | None = None


def restart_records() -> list[dict]:
    try:
        return [json.loads(line) for line in RESTARTS.read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return []


async def restart_notice(before: int) -> tuple[str | None, dict | None]:
    """After Blender went away during a call: wait for serve.py's restart line (there were `before` lines when the call
    began) and say what happened, for the agent. (None, None) when no line comes."""
    deadline = time.monotonic() + RESTART_WAIT_S
    while time.monotonic() < deadline:
        recs = restart_records()
        if len(recs) > before:
            rec = recs[-1]
            if not rec.get("restarted"):
                return (f"Blender {rec.get('reason')} during this call and could not be started again, so the tools no "
                        "longer work. Your last submission, if any, is what is graded."), rec
            if rec.get("restored_step"):
                where = (f"the scene as it was after step {rec['restored_step']} (the last execute_python that finished); "
                         "what was done after that is lost")
            else:
                where = "the start scene (no execute_python had finished yet)"
            at = f" (at {rec['where']})" if rec.get("where") else ""
            return (f"Blender {rec.get('reason')} during this call{at}. It has been started again with {where}. Variables, "
                    "functions and imports from earlier execute_python calls are gone: define them again (for example by "
                    "running your helper files under /work again). The tools work as before."), rec
        await anyio.sleep(0.5)
    return None, None


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def copy_regular(src: Path, dst: Path) -> None:
    fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"not a regular file: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.dup(fd), "rb") as source, dst.open("wb") as target:
            while chunk := source.read(1 << 20):
                target.write(chunk)
    finally:
        os.close(fd)


def text(message: str, error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=message)], is_error=error)


def image(path: Path, caption: str) -> types.CallToolResult:
    mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    data = base64.b64encode(path.read_bytes()).decode()
    return types.CallToolResult(content=[types.ImageContent(type="image", data=data, mime_type=mime),
                                         types.TextContent(type="text", text=caption)])


async def blender(state: State, op: str, **kw) -> dict:
    return await anyio.to_thread.run_sync(lambda: state.blender.call(op, **kw), abandon_on_cancel=True)


async def save(state: State, rel: str) -> str | None:
    staged = STAGE / "scene.blend"
    res = await blender(state, "save", path=str(staged))
    if "error" in res or not staged.exists():
        return None
    copy_regular(staged, SCENES / rel)
    return rel


async def snapshot(state: State, step: int) -> dict:
    out = {}
    st = await blender(state, "state")
    (SCENES / "snapshots").mkdir(exist_ok=True)
    (SCENES / "snapshots" / f"step_{step:04d}.json").write_text(json.dumps(st))
    out["state"] = f"snapshots/step_{step:04d}.json"
    out["items"] = len(st.get("items", []))
    out["blend"] = await save(state, f"snapshots/step_{step:04d}.blend")
    return out


def cam_caption(cam: dict, path: str) -> str:
    keep = {k: cam[k] for k in ("name", "width", "height", "lens_mm", "sensor_width_mm", "hfov_deg", "position", "forward",
                                "matrix_world", "K", "world_to_camera_cv") if k in cam}
    return json.dumps({"file": path, "camera": keep})


def scaled(cam: dict, w: int, h: int) -> dict:
    """The same camera at another resolution (same field of view)."""
    c = dict(cam)
    s = w / cam["width"]
    c["width"], c["height"] = w, h
    if "K" in c:
        c["K"] = [[cam["K"][0][0] * s, 0.0, w / 2], [0.0, cam["K"][1][1] * s, h / 2], [0.0, 0.0, 1.0]]
    return c


def fit(w: int, h: int) -> tuple[int, int]:
    s = min(1.0, RENDER_MAX[0] / w, RENDER_MAX[1] / h)
    return max(16, int(w * s)), max(16, int(h * s))


def aerial_exposure(state: State) -> float | None:
    """The exposure of the task's aerial views (views.json) or of its video (trajectory.json); None: the recipe's own."""
    for v in state.views or []:
        if v.get("lighting", {}).get("kind") == "aerial" and v["lighting"].get("exposure") is not None:
            return v["lighting"]["exposure"]
    light = (state.walk or {}).get("lighting")
    return light.get("exposure") if isinstance(light, dict) else None


async def do_render(state: State, args: dict, step: int) -> types.CallToolResult:
    if args.get("view") is not None:
        i = int(args["view"])
        if not state.views or not 1 <= i <= len(state.views):
            return text(f"No input view {i}.", error=True)
        cam = state.views[i - 1]["camera"]
        cam = scaled(cam, *fit(cam["width"], cam["height"]))
        kind = state.views[i - 1].get("lighting", {}).get("kind", "aerial")
        exposure = state.views[i - 1].get("lighting", {}).get("exposure")
    elif args.get("frame") is not None:
        kind, exposure = "aerial", aerial_exposure(state)
        fr = state.walk["frames"] if state.walk else []
        k = int(args["frame"])
        if not 0 <= k < len(fr):
            return text(f"No frame {k}.", error=True)
        cam = fr[k]["camera"]
    elif args.get("position") is not None and args.get("look_at") is not None:
        kind, exposure = "aerial", aerial_exposure(state)
        w, h = fit(int(args.get("width") or 960), int(args.get("height") or 540))
        cam = {"name": "custom", "width": w, "height": h, "lens_mm": float(args.get("lens_mm") or 24.0), "sensor_width_mm": 36.0,
               "clip_start": 0.1, "clip_end": 5000.0, "look": {"position": args["position"], "look_at": args["look_at"]}}
    else:
        return text("Give view, frame, or position and look_at.", error=True)
    state.renders += 1
    path = RENDERS / f"render_{state.renders:03d}.jpg"
    res = await blender(state, "render", camera=cam, path=str(path), kind=kind, exposure=exposure)
    if "error" in res:
        return text(f"Render failed: {res['error']}", error=True)
    copy_regular(path, TRAJECTORY / "renders" / f"step_{step:04d}.jpg")
    return image(path, json.dumps({"file": str(path), "seconds": res.get("seconds"), "camera": {k: cam.get(k) for k in ("width", "height", "lens_mm")}}))


async def forward(state: State, name: str, args: dict, record: dict, step: int) -> types.CallToolResult:
    state.counted += 1
    if name == "get_view":
        i = int(args.get("index", 0))
        if not 1 <= i <= len(state.views):
            return text(f"There are {len(state.views)} input views (1..{len(state.views)}).", error=True)
        v = state.views[i - 1]
        return image(INPUT / v["send"], cam_caption(v["camera"], "/work/input/" + v["file"]))
    if name == "get_frame":
        fr = state.walk["frames"]
        if args.get("frame") is not None:
            k = int(args["frame"])
        elif args.get("time_s") is not None:
            k = round(float(args["time_s"]) * state.walk["fps"])
        else:
            return text("Give time_s or frame.", error=True)
        k = max(0, min(len(fr) - 1, k))
        f = fr[k]
        record["frame"] = k
        return image(INPUT / f["send"], json.dumps({"frame": k, "time_s": f["time_s"], **json.loads(cam_caption(f["camera"], "/work/input/" + f["file"]))}))
    if name == "get_scene_info":
        return text(json.dumps(await blender(state, "info"), ensure_ascii=False))
    if name == "get_object_info":
        res = await blender(state, "object", name=str(args.get("name", "")))
        return text(json.dumps(res, ensure_ascii=False), error="error" in res and len(res) == 1)
    if name == "render_view":
        return await do_render(state, args, step)
    if name == "execute_python":
        code = args.get("code")
        if not isinstance(code, str):
            return text("Give code as a string.", error=True)
        record["code_chars"] = len(code)
        res = await blender(state, "exec", code=code, step=step)
        lost = None
        try:
            record["snapshot"] = await snapshot(state, step)
        except Exception as exc:  # noqa: BLE001
            record["snapshot_error"] = repr(exc)
            if isinstance(exc, OSError):  # Blender went away while the scene was being saved
                state.blender.drop()
                lost, record["blender_restart"] = await restart_notice(record["restarts_before"])
        parts = []
        if res.get("stdout"):
            parts.append(res["stdout"])
        if res.get("stderr"):
            parts.append("[stderr]\n" + res["stderr"])
        if res.get("error"):
            parts.append("[error]\n" + res["error"])
        record["exec_ok"] = bool(res.get("ok"))
        if lost:
            parts.append("[blender]\n" + lost)
        return text("\n".join(parts) or "(no output)", error=not res.get("ok", False) or lost is not None)
    return text(f"Unknown tool: {name}", error=True)


async def submit(state: State, record: dict) -> types.CallToolResult:
    if state.submissions and state.submitted_at == state.counted:
        record["repeats_submission"] = state.submissions
        return text(f"No call since submission {state.submissions}; that submission stands.")
    n = state.submissions + 1
    rel = await save(state, f"submissions/submit_{n:02d}.blend")
    if rel is None:
        return text("Saving the scene failed; try again.", error=True)
    copy_regular(SCENES / rel, SCENES / "submission.blend")
    st = await blender(state, "state")
    (SCENES / "submissions" / f"submit_{n:02d}.json").write_text(json.dumps(st))
    state.submissions, state.submitted_at = n, state.counted
    record["submission"] = {"n": n, "file": rel, "items": len(st.get("items", [])), "ground": len(st.get("ground", [])),
                            "untagged": len(st.get("untagged", []))}
    un = [r.get("name", "?") for r in st.get("untagged", [])]
    note = (f" {len(un)} roots without a category ({', '.join(un[:8])}{', ...' if len(un) > 8 else ''}): they count as unknown "
            f"solids, not as buildings or objects, and where they stand on the street they cover it." if un else "")
    return text(f"Submission {n} saved: {len(st.get('items', []))} items, {len(st.get('ground', []))} ground pieces.{note} "
                f"The last submission is graded.")


def summarize(result: types.CallToolResult, step: int) -> list[dict]:
    out = []
    for i, item in enumerate(result.content):
        d = item.model_dump(mode="json", by_alias=True, exclude_none=True)
        if isinstance(item, types.ImageContent):
            rel = Path("tool_images") / f"step_{step:04d}_{i}.{item.mime_type.split('/')[-1]}"
            (TRAJECTORY / rel).parent.mkdir(exist_ok=True)
            (TRAJECTORY / rel).write_bytes(base64.b64decode(item.data))
            d["data"] = str(rel)
        out.append(d)
    return out


async def call_tool(state: State, name: str, args: dict[str, Any]) -> types.CallToolResult:
    async with state.lock:
        state.step += 1
        step = state.step
        record: dict[str, Any] = {"step": step, "ts": time.time(), "tool": name, "arguments": args,
                                  "restarts_before": len(restart_records())}
        result = None
        try:
            if state.closed:
                record["after_end"] = True
                result = text("The run is over; Blender takes no more calls.", error=True)
            elif name == "submit":
                record["budget_exempt"] = True
                result = await submit(state, record)
            elif name not in {t.name for t in state.tools}:
                result = text(f"Unknown tool: {name}", error=True)
            elif state.max_steps is not None and state.counted >= state.max_steps:
                record["budget_exhausted"] = True
                result = text(f"Tool budget exhausted ({state.max_steps} calls). Call submit if you have not, then stop.", error=True)
            else:
                with anyio.fail_after(CALL_TIMEOUT_S + 60):
                    result = await forward(state, name, args, record, step)
            return result
        except Exception as exc:  # noqa: BLE001 — the agent sees the failure
            record["proxy_error"] = repr(exc)
            state.blender.drop()
            notice = None
            if isinstance(exc, OSError):  # Blender went away (crashed, or stopped by serve.py): wait for its restart
                notice, record["blender_restart"] = await restart_notice(record["restarts_before"])
            result = text(notice or f"The call failed: {exc!r}", error=True)
            return result
        finally:
            note = clock_note() if result is not None else None
            if note:
                result.content = [*result.content, types.TextContent(type="text", text=note)]
            record["counted"] = state.counted
            record["ts_end"] = time.time()
            if result is not None:
                record["is_error"] = bool(result.is_error)
                try:
                    record["content"] = summarize(result, step)
                except Exception as exc:  # noqa: BLE001
                    record["content_error"] = repr(exc)
            append_jsonl(TRAJECTORY / "mcp_calls.jsonl", record)


async def finalize(state: State) -> dict:
    async with state.ending:
        if state.summary is None:
            state.closed = True
            final, error = None, None
            try:
                with anyio.fail_after(FINALIZE_WAIT_S):
                    await state.lock.acquire()
            except TimeoutError:
                error = f"a call was still running after {FINALIZE_WAIT_S} s"
            else:
                try:
                    final = await save(state, "final.blend")
                    st = await blender(state, "state")
                    (SCENES / "final.json").write_text(json.dumps(st))
                except Exception as exc:  # noqa: BLE001
                    error = repr(exc)
                finally:
                    state.lock.release()
            tools = [t.model_dump(mode="json", by_alias=True, exclude_none=True) for t in state.tools]
            state.summary = {
                "tools": [t["name"] for t in tools],
                "tools_sha256": hashlib.sha256(json.dumps(tools, sort_keys=True).encode()).hexdigest(),
                "max_steps": state.max_steps, "steps": state.step, "counted": state.counted,
                "submissions": state.submissions, "submission": "submission.blend" if state.submissions else None,
                "renders": state.renders, "final": final, "final_error": error, "finalized_at": time.time(),
                "blender_restarts": restart_records(),
            }
            (TRAJECTORY / "summary.json").write_text(json.dumps(state.summary, indent=1))
        return state.summary


def build_app(state: State):
    async def on_list_tools(_ctx, _params) -> types.ListToolsResult:
        append_jsonl(TRAJECTORY / "tool_lists.jsonl", {"ts": time.time()})
        return types.ListToolsResult(tools=state.tools)

    async def on_call_tool(_ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        return await call_tool(state, params.name, params.arguments or {})

    def loopback(request: Request) -> bool:
        return request.client is not None and request.client.host in LOOPBACK

    async def health(request: Request) -> JSONResponse:
        if not loopback(request):
            return JSONResponse({"error": "not found"}, status_code=404)
        return JSONResponse({"ok": True, "steps": state.step, "counted": state.counted, "closed": state.closed})

    async def end(request: Request) -> JSONResponse:
        token = os.environ.get("SW_PROXY_TOKEN", "")
        given = request.headers.get("authorization", "").removeprefix("Bearer ")
        if not loopback(request) or not token or not hmac.compare_digest(given, token):
            return JSONResponse({"error": "not found"}, status_code=404)
        return JSONResponse(await finalize(state))

    server = Server("blender", on_list_tools=on_list_tools, on_call_tool=on_call_tool)
    return server.streamable_http_app(host="0.0.0.0", session_idle_timeout=None,
                                      custom_starlette_routes=[Route("/health", health), Route("/finalize", end, methods=["POST"])])


def load_inputs(state: State) -> None:
    """input/views.json ([{index, file, send, camera}]) and input/video/trajectory.json ({fps, frames: [{frame, time_s,
    file, send, camera}]}); "send" is the copy returned through MCP (JPEG, smaller), "file" the original."""
    vj, wj = INPUT / "views.json", INPUT / "video" / "trajectory.json"
    if vj.is_file():
        state.views = json.loads(vj.read_text())
    if wj.is_file():
        state.walk = json.loads(wj.read_text())
        for f in state.walk["frames"]:
            if "file" in f:  # v3 video tasks (bench_video.py) list only frame/time_s/camera: the walk is one mp4, no per-frame files
                f["file"], f["send"] = "video/" + f["file"], "video/" + f["send"]


async def serve(args: argparse.Namespace) -> None:
    try:
        nature = "sw_type" in (INPUT / "prompt.md").read_text()
    except OSError:
        nature = False
    common = COMMON if nature else [SCENE_INFO_PRE_S5 if t.name == "get_scene_info" else t for t in COMMON]
    tools = [*([VIEW_TOOL] if args.tools == "views" else [FRAME_TOOL]), *common, SUBMIT_TOOL]
    state = State(tools=tools, max_steps=args.max_steps or None)
    load_inputs(state)
    (TRAJECTORY / "mcp_tools.json").write_text(json.dumps([t.model_dump(mode="json", by_alias=True, exclude_none=True) for t in tools], indent=1))
    config = uvicorn.Config(build_app(state), host="0.0.0.0", port=PORT, log_level="warning", proxy_headers=False)
    await uvicorn.Server(config).serve()


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="python -m scenewright.proxy server")
    ap.add_argument("--tools", default="views", choices=("views", "frames"))
    ap.add_argument("--max-steps", type=int, default=0)
    anyio.run(serve, ap.parse_args(argv))
