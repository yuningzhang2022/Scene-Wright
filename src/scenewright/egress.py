"""The agent container's only way out: an HTTP CONNECT proxy that opens tunnels to the run's model channel and
refuses everything else. It runs in its own container (docker/compose.yaml, service egress), the one container of a
run on sw-egress; the agent's container is on the run's internal network only, with HTTPS_PROXY pointing here.

    SW_EGRESS_ALLOW="api.example.com=104.21.1.1,172.67.1.1;other.host=..." python -m scenewright.egress [--port 3128]

Each entry is a host the agent may reach on port 443 and the addresses runner.pinned_hosts resolved it to when the run
began; a tunnel goes to one of those addresses, never to what DNS says now. An address may be "ip:port", a fixed forward, or
"http://ip:port", an upstream HTTP proxy chained through (a channel's `tunnel` in models.toml: for an endpoint that refuses
this machine's own address, an SSH forward or a local proxy can stand in). Plain-HTTP requests, other hosts and other
ports get 403. One line per request on stdout, "[egress] {json}" (runner.egress_record reads them from compose.log).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time

PORT = 3128
HEAD_TIMEOUT_S = 30
CONNECT_TIMEOUT_S = 30


def parse_allow(text: str) -> dict[str, list[str]]:
    out = {}
    for entry in filter(None, (e.strip() for e in text.split(";"))):
        host, _, ips = entry.partition("=")
        out[host.strip().lower()] = [ip.strip() for ip in ips.split(",") if ip.strip()]
    return out


def log(**fields) -> None:
    print("[egress] " + json.dumps(fields), flush=True)


async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, count: dict, key: str) -> None:
    try:
        while data := await reader.read(1 << 16):
            count[key] += len(data)
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        writer.close()


async def refuse(writer: asyncio.StreamWriter, status: bytes) -> None:
    writer.write(b"HTTP/1.1 " + status + b"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
    try:
        await writer.drain()
    finally:
        writer.close()


async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, allow: dict[str, list[str]]) -> None:
    t0 = time.time()
    try:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), HEAD_TIMEOUT_S)
    except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
        writer.close()
        return
    method, target = (head.split(b"\r\n", 1)[0].decode("latin-1").split() + ["", ""])[:2]
    host, _, port = target.rpartition(":")
    host = host.strip("[]").lower()
    if method != "CONNECT" or port != "443" or host not in allow:
        log(t=round(t0, 3), method=method[:16], target=target[:200], allowed=False)
        await refuse(writer, b"403 Forbidden")
        return
    ip = random.choice(allow[host])
    via = ip.startswith("http://")  # "http://ip:port": an upstream HTTP proxy to chain through (CONNECT again)
    raw = ip.removeprefix("http://") if via else ip
    addr, _, fwd_port = raw.rpartition(":") if raw.count(":") == 1 else (raw, "", "443")
    try:
        up_r, up_w = await asyncio.wait_for(asyncio.open_connection(addr, int(fwd_port or 443)), CONNECT_TIMEOUT_S)
        if via:
            up_w.write(f"CONNECT {host}:443 HTTP/1.1\r\nHost: {host}:443\r\n\r\n".encode())
            await up_w.drain()
            reply = await asyncio.wait_for(up_r.readuntil(b"\r\n\r\n"), CONNECT_TIMEOUT_S)
            if b" 200" not in reply.split(b"\r\n", 1)[0]:
                raise OSError(f"upstream proxy answered {reply.split(b'\r\n', 1)[0][:80]!r}")
    except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError) as exc:
        log(t=round(t0, 3), method=method, target=target, allowed=True, ip=ip, error=repr(exc)[:200])
        await refuse(writer, b"502 Bad Gateway")
        return
    writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
    await writer.drain()
    count = {"up": 0, "down": 0}
    await asyncio.gather(pipe(reader, up_w, count, "up"), pipe(up_r, writer, count, "down"))
    log(t=round(t0, 3), method=method, target=target, allowed=True, ip=ip, s=round(time.time() - t0, 1), **count)


async def serve(port: int, allow: dict[str, list[str]]) -> None:
    server = await asyncio.start_server(lambda r, w: handle(r, w, allow), "0.0.0.0", port)
    log(listening=port, allow=allow)
    async with server:
        await server.serve_forever()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="scenewright.egress", description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args(argv)
    allow = parse_allow(os.environ.get("SW_EGRESS_ALLOW", ""))
    if not allow:
        raise SystemExit("SW_EGRESS_ALLOW is empty: nothing to let through")
    asyncio.run(serve(args.port, allow))


if __name__ == "__main__":
    main()
