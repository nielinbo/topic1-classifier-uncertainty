# -*- coding: utf-8 -*-
"""Minimal HTTP CONNECT tunnel used as an ssh ProxyCommand (Windows-safe).

Usage (as ProxyCommand; ssh substitutes %h and %p):

    ssh -o ProxyCommand="python proxy_tunnel.py %h %p" ...

It connects to a local HTTP proxy (default 127.0.0.1:7890, override with the
PROXY_TUNNEL_PROXY environment variable in host:port form), sends a CONNECT
request for the requested host:port and then relays bytes between stdin/stdout
and the tunnel socket. Used only to reach github.com when the direct route is
blocked; it contains no credentials.

Implementation notes (Windows):
* ``select`` only works on sockets, so the stdin -> socket half runs in a
  background thread while the main thread pumps socket -> stdout;
* only raw ``os.read`` / ``os.write`` on file descriptors are used, because
  buffered ``sys.stdin``/``sys.stdout`` access from a daemon thread can deadlock
  at interpreter shutdown;
* the process exits with ``os._exit`` to skip interpreter finalisation.
"""
from __future__ import annotations

import os
import socket
import sys
import threading


def _pump_stdin_to_sock(sock: socket.socket) -> None:
    try:
        while True:
            try:
                data = os.read(0, 65536)
            except OSError:
                break
            if not data:
                break
            sock.sendall(data)
    except (OSError, ValueError):
        pass
    finally:
        try:
            sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _write_stdout(data: bytes) -> None:
    view = memoryview(data)
    while view:
        try:
            n = os.write(1, view)
        except OSError:
            return
        view = view[n:]


def main() -> int:
    if len(sys.argv) < 3:
        sys.stderr.write("usage: proxy_tunnel.py <host> <port>\n")
        return 2
    host, port = sys.argv[1], int(sys.argv[2])
    proxy = os.environ.get("PROXY_TUNNEL_PROXY", "127.0.0.1:7890")
    p_host, p_port = proxy.rsplit(":", 1)
    sock = socket.create_connection((p_host, int(p_port)), timeout=30)
    req = f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\nProxy-Connection: keep-alive\r\n\r\n"
    sock.sendall(req.encode("ascii"))
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            sys.stderr.write("proxy closed connection\n")
            return 1
        buf += chunk
    status = buf.split(b"\r\n", 1)[0].decode("latin-1", "replace")
    if " 200 " not in status and not status.endswith(" 200"):
        sys.stderr.write(f"proxy CONNECT failed: {status}\n")
        return 1
    rest = buf.split(b"\r\n\r\n", 1)[1]
    if rest:
        _write_stdout(rest)

    sock.settimeout(None)
    threading.Thread(target=_pump_stdin_to_sock, args=(sock,), daemon=True).start()
    try:
        while True:
            data = sock.recv(65536)
            if not data:
                break
            _write_stdout(data)
    except OSError:
        pass
    finally:
        try:
            sock.close()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:  # noqa: BLE001 - report and exit for ssh
        try:
            sys.stderr.write(f"proxy_tunnel error: {exc!r}\n")
            sys.stderr.flush()
        except OSError:
            pass
        code = 1
    os._exit(code)
