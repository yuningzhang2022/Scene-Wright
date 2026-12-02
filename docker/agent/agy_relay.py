"""Local HTTP relay for the Gemini harness inside the agent container.

    SW_API_KEY=... python agy_relay.py PORT UPSTREAM LOG

Injects the API key from SW_API_KEY, strips disabled tool declarations, normalizes multimodal
tool responses and SSE streams, and logs per-request metadata to LOG.
"""

import base64
import http.server
import io
import json
import re
import threading
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DROP = {"search_web", "invoke_subagent", "define_subagent", "manage_subagents", "schedule", "send_message",
        "ask_question",
        "google_web_search", "web_fetch", "ask_user"}
RETRY = {400, 404, 429, 500, 502, 503, 504, 520, 524}
POLICY = {"max": 6, "budget_s": 300, **json.loads(os.environ.get("SW_AGY_RETRY") or "{}")}
HOP = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding", "keep-alive"}
PORT, UPSTREAM, LOG = int(sys.argv[1]), sys.argv[2].rstrip("/"), sys.argv[3]
KEY = os.environ["SW_API_KEY"]
KEY_HEADERS = {"x-goog-api-key", "authorization"}
THINKING = json.loads(os.environ.get("SW_AGY_THINKING") or "null")
STRIP_IDS = os.environ.get("SW_RELAY_STRIP_IDS") == "1"
NEST_IMAGES = os.environ.get("SW_RELAY_NEST_IMAGES") == "1"
ONLY_MODEL = os.environ.get("SW_RELAY_MODEL") or None
EARLY_HEADERS = os.environ.get("SW_RELAY_EARLY_HEADERS") == "1"
KEEPALIVE_S = 45
CONN_BUDGET_S = 900
BLOCKED_PREFIX = "unavailable__"
try:
    from PIL import Image
except ImportError:  # images pass unchanged
    Image = None
JPEG_OVER = 200_000  # bytes of a PNG worth re-encoding
OFFLOADED = re.compile(r"\[Resource offloaded to file://(/[^\]\s]+)\]")
USAGE = re.compile(rb'"thoughtsTokenCount"\s*:\s*(\d+)')
TOKENS = re.compile(rb'"(promptTokenCount|candidatesTokenCount|cachedContentTokenCount)"\s*:\s*(\d+)')  # the request's usage (log: usage)
VERSION = re.compile(rb'"modelVersion"\s*:\s*"([^"]+)"')
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}


def strip_response_ids(obj) -> int:
    """Remove `id` fields from functionResponse dicts in place; return count removed."""
    n = 0
    if isinstance(obj, dict):
        fr = obj.get("functionResponse")
        if isinstance(fr, dict) and "id" in fr:
            del fr["id"]
            n += 1
        for v in obj.values():
            n += strip_response_ids(v)
    elif isinstance(obj, list):
        for v in obj:
            n += strip_response_ids(v)
    return n


def drop_empty_parts(obj) -> int:
    """Remove empty text parts ({"text": ""}) from contents parts in place; return count removed."""
    n = 0
    if isinstance(obj, dict):
        parts = obj.get("parts")
        if isinstance(parts, list):
            kept = [p for p in parts if not (isinstance(p, dict) and set(p) == {"text"} and p["text"] == "")]
            n += len(parts) - len(kept)
            if n:
                obj["parts"] = kept
        for v in obj.values():
            n += drop_empty_parts(v)
    elif isinstance(obj, list):
        for v in obj:
            n += drop_empty_parts(v)
    return n


def nest_images(contents) -> int:
    """Move sibling inlineData parts immediately following a functionResponse into functionResponse.parts."""
    n = 0
    for c in contents if isinstance(contents, list) else []:
        parts = c.get("parts") if isinstance(c, dict) else None
        if not isinstance(parts, list):
            continue
        out, host = [], None
        for p in parts:
            if isinstance(p, dict) and isinstance(p.get("functionResponse"), dict):
                host = p["functionResponse"]
                out.append(p)
            elif host is not None and isinstance(p, dict) and set(p) == {"inlineData"}:
                host.setdefault("parts", []).append(p)
                n += 1
            else:
                host = None if not (isinstance(p, dict) and "inlineData" in p) else host
                out.append(p)
        c["parts"] = out
    return n


def inline_offloaded(obj) -> int:
    """Attach the images agy offloaded from tool results back to them (functionResponse.parts), in place; how many."""
    n = 0
    if isinstance(obj, dict):
        fr = obj.get("functionResponse")
        out = (fr.get("response") or {}).get("output") if isinstance(fr, dict) else None
        if isinstance(out, str) and not fr.get("parts"):
            parts = []
            for path in OFFLOADED.findall(out):
                mime = MIME.get(os.path.splitext(path)[1].lower())
                if mime and os.path.isfile(path):
                    with open(path, "rb") as f:
                        parts.append({"inlineData": {"data": base64.b64encode(f.read()).decode(), "mimeType": mime}})
            if parts:
                fr["parts"] = parts
                n += len(parts)
        for v in obj.values():
            n += inline_offloaded(v)
    elif isinstance(obj, list):
        for v in obj:
            n += inline_offloaded(v)
    return n


def jpeg_images(obj) -> int:
    """Re-encode the large PNGs of a request (inlineData / inline_data parts) as JPEG, in place; how many."""
    n = 0
    if isinstance(obj, dict):
        for key in ("inlineData", "inline_data"):
            d = obj.get(key)
            mk = "mimeType" if isinstance(d, dict) and "mimeType" in d else "mime_type"
            if isinstance(d, dict) and d.get(mk) == "image/png" and len(d.get("data") or "") * 3 // 4 > JPEG_OVER:
                try:
                    im = Image.open(io.BytesIO(base64.b64decode(d["data"])))
                    if im.mode in ("RGBA", "LA", "P"):
                        im = im.convert("RGBA")
                        bg = Image.new("RGB", im.size, (255, 255, 255))
                        bg.paste(im, mask=im.split()[-1])
                        im = bg
                    out = io.BytesIO()
                    im.convert("RGB").save(out, "JPEG", quality=90)
                    d["data"], d[mk] = base64.b64encode(out.getvalue()).decode(), "image/jpeg"
                    n += 1
                except Exception:  # noqa: BLE001 — not an image Pillow reads: sent as it is
                    pass
        for v in obj.values():
            n += jpeg_images(v)
    elif isinstance(obj, list):
        for v in obj:
            n += jpeg_images(v)
    return n


def block_calls(obj, blocked: list[str]):
    """Rename calls to dropped tools inside one response object (candidates[].content.parts[].functionCall)."""
    for cand in (obj.get("candidates") or []) if isinstance(obj, dict) else []:
        for part in ((cand.get("content") or {}).get("parts") or []):
            call = part.get("functionCall") if isinstance(part, dict) else None
            if isinstance(call, dict) and call.get("name") in DROP:
                blocked.append(call["name"])
                call["name"] = BLOCKED_PREFIX + call["name"]


def rewrite(raw: bytes, blocked: list[str]) -> bytes:
    """One SSE line (`data: {...}`) or a whole JSON body, with calls to dropped tools renamed."""
    if not any(n.encode() in raw for n in DROP):
        return raw
    head, sep, rest = raw.partition(b"data:") if raw.lstrip().startswith(b"data:") else (b"", b"", raw)
    body = rest.rstrip(b"\r\n")
    tail = rest[len(body):]
    try:
        obj = json.loads(body)
    except ValueError:
        return raw
    before = len(blocked)
    for o in obj if isinstance(obj, list) else [obj]:
        block_calls(o, blocked)
    if len(blocked) == before:
        return raw
    return head + sep + (b" " if sep else b"") + json.dumps(obj).encode() + tail


def strip_tools(body: bytes, path: str) -> tuple[bytes, list[str]]:
    try:
        req = json.loads(body)
    except ValueError:
        return body, []
    dropped = []
    if THINKING and "flash-lite" not in path and isinstance(req.get("generationConfig"), dict):
        req["generationConfig"].setdefault("thinkingConfig", {}).update(THINKING)
        body = json.dumps(req).encode()
    for tool in req.get("tools") or []:
        decls = tool.get("functionDeclarations") if isinstance(tool, dict) else None
        if decls:
            dropped += [d.get("name") for d in decls if d.get("name") in DROP]
            tool["functionDeclarations"] = [d for d in decls if d.get("name") not in DROP]
    if not dropped:
        return body, []
    req["tools"] = [t for t in req["tools"] if not (isinstance(t, dict) and set(t) == {"functionDeclarations"}
                                                     and not t["functionDeclarations"])]
    return json.dumps(req).encode(), dropped


class _Replay:
    """A response whose body was already read: its headers, then the bytes once."""

    def __init__(self, resp, body):
        self.headers, self.status, self._body = resp.headers, getattr(resp, "status", None) or resp.code, body

    def read(self, n=-1):
        out, self._body = self._body, b""
        return out


def _call_parts(obj) -> list[dict]:
    return [p for c in (obj.get("candidates") or []) if isinstance(c, dict)
            for p in ((c.get("content") or {}).get("parts") or []) if isinstance(p, dict) and isinstance(p.get("functionCall"), dict)]


def _merge(into: dict, more: dict) -> None:
    """A function call's arguments that came in pieces: strings joined, dicts merged, the rest replaced."""
    for k, v in more.items():
        if isinstance(v, str) and isinstance(into.get(k), str):
            into[k] += v
        elif isinstance(v, dict) and isinstance(into.get(k), dict):
            _merge(into[k], v)
        else:
            into[k] = v


class CallJoiner:
    """Buffer and merge split streamed functionCall chunks (with empty name continuation) into complete calls."""

    def __init__(self):
        self.held = None  # (parsed event, line end)
        self.merged = 0

    def feed(self, text: bytes, nl: bytes) -> list[bytes]:
        """Events to send now for this one (each "data: ..." + blank line)."""
        obj = None
        s = text.strip()
        if s.startswith(b"data:"):
            try:
                obj = json.loads(s[5:])
            except ValueError:
                obj = None
        if not isinstance(obj, dict):
            return [*self.flush(), text]
        parts = _call_parts(obj)
        if self.held is not None and parts and all(p["functionCall"].get("name", "") == "" for p in parts):
            target = _call_parts(self.held[0])[-1]["functionCall"]
            for p in parts:
                _merge(target.setdefault("args", {}), p["functionCall"].get("args") or {})
                for k, v in p.items():  # a thought signature or id that came with a later piece
                    if k != "functionCall":
                        _call_parts(self.held[0])[-1].setdefault(k, v)
            for c_new, c_old in zip(obj.get("candidates") or [], self.held[0].get("candidates") or []):
                if c_new.get("finishReason"):
                    c_old["finishReason"] = c_new["finishReason"]
            if "usageMetadata" in obj:
                self.held[0]["usageMetadata"] = obj["usageMetadata"]
            self.merged += 1
            return []
        out = self.flush()
        if parts:
            self.held = (obj, nl)
            return out
        return [*out, text]

    def flush(self) -> list[bytes]:
        if self.held is None:
            return []
        obj, nl = self.held
        self.held = None
        return [b"data: " + json.dumps(obj, ensure_ascii=False).encode() + nl + nl]


class StreamError(Exception):
    """An error object the upstream put into a stream that had begun with 200."""


def stream_error(line: bytes) -> str | None:
    """The upstream's error message when this SSE line carries an error object instead of a response chunk."""
    s = line.strip()
    if not s.startswith(b"data:"):
        return None
    try:
        obj = json.loads(s[5:])
    except ValueError:
        return None
    if isinstance(obj, dict) and isinstance(obj.get("error"), dict) and "candidates" not in obj:
        return str(obj["error"].get("message") or obj["error"])[:300]
    return None


class Relay(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # chunked bodies: a stream cut upstream reaches agy as cut, not as finished

    def forward(self):
        self.wlock = threading.Lock()
        self.last_write = time.time()
        try:
            self.relay()
        finally:
            self.keepalive_stop()

    def relay(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        dropped = []
        if body:
            body, dropped = strip_tools(body, self.path)
        self.size = [n, len(body or b"")]
        if body and (b"Resource offloaded to file://" in body or (Image is not None and b'"image/png"' in body)
                     or ((STRIP_IDS or NEST_IMAGES) and b'"functionResponse"' in body)
                     or b'"text": ""' in body or b'"text":""' in body):
            try:
                obj = json.loads(body)
                self.inlined = inline_offloaded(obj)
                self.jpeg = jpeg_images(obj) if Image is not None else 0
                stripped = strip_response_ids(obj) if STRIP_IDS else 0
                self.nested = nest_images(obj.get("contents")) if NEST_IMAGES and isinstance(obj, dict) else 0
                emptied = drop_empty_parts(obj.get("contents")) if isinstance(obj, dict) else 0
                if self.inlined or self.jpeg or stripped or self.nested or emptied:
                    body = json.dumps(obj, ensure_ascii=False).encode()
                    self.size[1] = len(body)
            except ValueError:
                pass
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP | KEY_HEADERS}
        headers["x-goog-api-key"] = KEY
        if ONLY_MODEL and "/models/" in self.path and self.path.split("/models/")[1].split(":")[0] != ONLY_MODEL:
            t0 = time.time()
            self.log(self.path, 404, dropped, t0, "blocked: not the run's model")
            msg = json.dumps({"error": {"code": 404, "status": "NOT_FOUND", "message": "model not served in this run"}}).encode()
            self.close_connection = True
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(msg)
            return
        url = urllib.parse.urlsplit(self.path)
        query = urllib.parse.urlencode([(k, v) for k, v in urllib.parse.parse_qsl(url.query) if k != "key"])
        path = urllib.parse.urlunsplit(("", "", url.path, query, ""))
        req = urllib.request.Request(UPSTREAM + path, data=body, headers=headers, method=self.command)
        t0 = time.time()
        retries = 0
        early = EARLY_HEADERS and "alt=sse" in path
        if early:
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.flush()
            self.last_write = time.time()
            self.keepalive()
        while True:
            try:
                resp = urllib.request.urlopen(req, timeout=900)
            except urllib.error.HTTPError as e:
                resp = e
            except Exception as e:  # noqa: BLE001
                wait = min(30, 2 ** (retries + 1))
                if early and "flash-lite" not in path and time.time() - t0 + wait < CONN_BUDGET_S:
                    retries += 1
                    self.conn_retries = getattr(self, "conn_retries", 0) + 1
                    time.sleep(wait)
                    continue
                self.log(self.path, 502, dropped, t0, repr(e), retries)
                self.close_connection = True
                if early:
                    self.error_event(502, repr(e)[:200])
                else:
                    self.send_error(502, repr(e)[:200])
                return
            status = resp.status if hasattr(resp, "status") else resp.code
            answer = None
            if status in RETRY and "flash-lite" not in path and ":countTokens" not in path:
                answer = resp.read()
                wait = min(30, 2 ** (retries + 1))
                in_budget = retries < POLICY["max"] and time.time() - t0 + wait < POLICY["budget_s"]
                retry_400 = status != 400 or b"Upstream request failed" in answer or b"thought signature" in answer
                retry_404 = (status != 404 or b"not supported by any configured account" in answer
                             or (ONLY_MODEL is not None and "enerateContent" in path))
                if in_budget and retry_400 and retry_404:
                    retries += 1
                    time.sleep(wait)
                    continue
                resp = _Replay(resp, answer)
            break
        if status >= 400 and "flash-lite" not in path:  # what the channel refused, for diagnosis: the request (no key: that is a header) and the answer
            answer = resp.read() if answer is None else answer
            with open(LOG.replace(".jsonl", f"_refused_{int(t0 * 1000)}.json"), "w") as f:
                json.dump({"path": path, "status": status, "answer": answer.decode(errors="replace")[:4000],
                           "request": json.loads(body) if body else None}, f)
            resp = _Replay(resp, answer)
        self.close_connection = True  # one request per connection, as before
        if early and status != 200:  # the headers went out as 200: the refusal goes into the stream, cut off
            self.error_event(status, (answer or b"").decode(errors="replace")[:1000])
            self.log(self.path, status, dropped, t0, "refused after early headers", retries)
            return
        if not early:
            self.send_response(status)
            for k, v in resp.headers.items():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
        blocked, error = [], None
        self.pings = 0
        self.merged = 0
        self.sent = 0
        try:
            if isinstance(resp, _Replay):
                self.chunk(rewrite(resp.read(), blocked))
            else:
                while True:
                    try:
                        sse = "alt=sse" in path or "event-stream" in (resp.headers.get("Content-Type") or "")
                        buf = b""
                        event: list[bytes] = []
                        nl = b"\n"
                        joiner = CallJoiner()
                        while True:
                            data = resp.read1(65536)
                            if not data:
                                break
                            buf += data
                            if sse:
                                *lines, buf = buf.split(b"\n")
                                out = []
                                for raw in lines:
                                    line = raw[:-1] if raw.endswith(b"\r") else raw
                                    nl = b"\r\n" if raw.endswith(b"\r") else b"\n"
                                    # Drop SSE keep-alive comments and re-frame complete events
                                    if line.startswith(b":"):
                                        self.pings += 1
                                        continue
                                    if line:
                                        event.append(line)
                                        continue
                                    if not event:
                                        continue
                                    text = nl.join(event) + nl + nl
                                    event = []
                                    err = stream_error(text)
                                    if err is not None:  # what came before goes out; the error does not, and no closing chunk
                                        self.chunk(b"".join(out))
                                        raise StreamError(err)
                                    out += [rewrite(t, blocked) for t in joiner.feed(text, nl)]
                                self.chunk(b"".join(out))
                        if sse:
                            tail = [ln[:-1] if ln.endswith(b"\r") else ln for ln in buf.split(b"\n")]
                            event += [ln for ln in tail if ln and not ln.startswith(b":")]
                            last = nl.join(event) + nl + nl if event else b""
                            err = stream_error(last)
                            if err is not None:
                                raise StreamError(err)
                            buf = b"".join(rewrite(t, blocked) for t in (joiner.feed(last, nl) if last else []) + joiner.flush())
                            self.merged = joiner.merged
                        self.chunk(rewrite(buf, blocked))
                        break
                    except StreamError:
                        wait = min(30, 2 ** (retries + 1))
                        if self.sent or retries >= POLICY["max"] or time.time() - t0 + wait >= POLICY["budget_s"]:
                            raise
                        retries += 1
                        self.stream_retried = getattr(self, "stream_retried", 0) + 1
                        time.sleep(wait)
                        resp = urllib.request.urlopen(req, timeout=900)  # an HTTP error now: a broken stream, below
            self.keepalive_stop()  # no newline may follow the closing chunk
            self.wfile.write(b"0\r\n\r\n")  # the closing chunk: only a whole answer gets one
            self.wfile.flush()
        except StreamError as e:
            error = "broken stream: upstream error in stream: " + str(e)
        except Exception as e:  # noqa: BLE001 — upstream cut (IncompleteRead) or agy gone (BrokenPipe)
            error = "broken stream: " + repr(e)[:200]
        self.log(self.path, status, dropped, t0, error, retries, blocked)

    def note_usage(self, data: bytes):
        """Record usageMetadata token counts and modelVersion from streamed response chunks."""
        for m in USAGE.finditer(data):
            self.thoughts = int(m.group(1))
        for m in TOKENS.finditer(data):
            self.usage = {**getattr(self, "usage", {}), m.group(1).decode(): int(m.group(2))}
        for m in VERSION.finditer(data):
            self.version = m.group(1).decode(errors="replace")

    def error_event(self, status: int, message: str):
        """Emit an error JSON chunk on an early-headers stream without sending the closing chunk."""
        code = 503 if status == 404 else status
        try:
            self.chunk(json.dumps({"error": {"code": code, "status": "UNAVAILABLE", "message": message}}).encode())
        except OSError:
            pass

    def keepalive(self):
        """Send periodic newline keep-alive chunks while waiting for slow upstream responses."""
        self.ka_stop = threading.Event()

        def run():
            while not self.ka_stop.wait(5):
                if time.time() - self.last_write >= KEEPALIVE_S:
                    try:
                        with self.wlock:
                            self.wfile.write(b"1\r\n\n\r\n")
                            self.wfile.flush()
                            self.last_write = time.time()
                            self.keepalives = getattr(self, "keepalives", 0) + 1
                    except OSError:
                        return

        self.ka_thread = threading.Thread(target=run, daemon=True)
        self.ka_thread.start()

    def keepalive_stop(self):
        if getattr(self, "ka_stop", None) is not None:
            self.ka_stop.set()
            self.ka_thread.join(timeout=10)

    def chunk(self, data: bytes):
        if data:
            self.note_usage(data)
            self.sent = getattr(self, "sent", 0) + len(data)
            with self.wlock:
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                self.last_write = time.time()
            self.wfile.flush()

    def log(self, path, status, dropped, t0, error=None, retries=0, blocked=()):
        with open(LOG, "a") as f:
            f.write(json.dumps({"t": round(t0, 3), "s": round(time.time() - t0, 2), "path": path.split("?")[0],
                                "status": status, "dropped": dropped, **({"error": error} if error else {}),
                                **({"retries": retries} if retries else {}),
                                **({"blocked": list(blocked)} if blocked else {}),
                                **({"pings_dropped": self.pings} if getattr(self, "pings", 0) else {}),
                                **({"calls_merged": self.merged} if getattr(self, "merged", 0) else {}),
                                **({"bytes": self.size} if getattr(self, "size", None) else {}),
                                **({"stream_errors_retried": self.stream_retried} if getattr(self, "stream_retried", 0) else {}),
                                **({"keepalives": self.keepalives} if getattr(self, "keepalives", 0) else {}),
                                **({"conn_retries": self.conn_retries} if getattr(self, "conn_retries", 0) else {}),
                                **({"images_inlined": self.inlined} if getattr(self, "inlined", 0) else {}),
                                **({"images_nested": self.nested} if getattr(self, "nested", 0) else {}),
                                **({"thoughts": self.thoughts} if getattr(self, "thoughts", None) is not None else {}),
                                **({"usage": self.usage} if getattr(self, "usage", None) else {}),
                                **({"model_version": self.version} if getattr(self, "version", None) else {}),
                                **({"png_to_jpeg": self.jpeg} if getattr(self, "jpeg", 0) else {})}) + "\n")

    do_GET = do_POST = forward

    def log_message(self, *args):
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Relay).serve_forever()
