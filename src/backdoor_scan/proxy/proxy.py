"""A CONNECT-only proxy that lets a scanner reach the hosts its manifest names.

ALLOWED_HOSTS is a comma-separated list of exact host names. A request for any other
host, any port but 443, or any method but CONNECT gets 403. Every decision is printed,
so the harness's log says what a scanner tried to reach.
"""

import asyncio
import os

ALLOWED = {h.strip().lower() for h in os.environ.get("ALLOWED_HOSTS", "").split(",") if h.strip()}


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        writer.close()


async def refuse(writer, why):
    print(f"DENY {why}", flush=True)
    writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
    await writer.drain()
    writer.close()


async def handle(reader, writer):
    try:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=30)
    except (TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
        writer.close()
        return
    parts = head.split(b"\r\n", 1)[0].decode("latin-1").split()
    if len(parts) != 3 or parts[0].upper() != "CONNECT":
        # Only the method is logged: a URL can carry a key.
        return await refuse(
            writer, f"not a CONNECT request ({parts[0][:10] if parts else 'empty'})"
        )
    host, _, port = parts[1].rpartition(":")
    host = host.lower().strip("[]")
    if port != "443" or host not in ALLOWED:
        return await refuse(writer, f"{host}:{port}")
    try:
        up_reader, up_writer = await asyncio.wait_for(
            asyncio.open_connection(host, 443), timeout=30
        )
    except (TimeoutError, OSError) as e:
        print(f"FAIL {host}:443 {type(e).__name__}", flush=True)
        writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        await writer.drain()
        writer.close()
        return
    print(f"ALLOW {host}:443", flush=True)
    writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
    await writer.drain()
    await asyncio.gather(pipe(reader, up_writer), pipe(up_reader, writer))


async def main():
    server = await asyncio.start_server(handle, "0.0.0.0", 8080)
    print(f"proxy ready, allowing: {sorted(ALLOWED)}", flush=True)
    async with server:
        await server.serve_forever()


asyncio.run(main())
