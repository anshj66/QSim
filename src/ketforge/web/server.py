"""A small local web server from the standard library.

It listens on 127.0.0.1 only, so other computers cannot reach it. Requests from pages of
other sites are refused: they fail the Host check or cannot send JSON without permission.
"""

from __future__ import annotations

import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..errors import KetforgeError
from . import api

PAGE = Path(__file__).with_name("static") / "index.html"
MAX_BODY = 1_000_000


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this option would let two programs share one port without an error.
    allow_reuse_address = os.name != "nt"


class _Handler(BaseHTTPRequestHandler):
    server_version = "ketforge"
    lock = threading.Lock()  # one simulation at a time

    def log_message(self, *args):  # keep the terminal quiet
        pass

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: dict) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def _is_local(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self._is_local():
            self._json(403, {"error": "this server answers local requests only"})
        elif self.path.split("?")[0] in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._is_local() or self.headers.get_content_type() != "application/json":
            self._json(403, {"error": "this server answers its own page only"})
            return
        if self.path != "/api/run":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            self._json(413, {"error": "the request is too large"})
            return
        try:
            request = json.loads(self.rfile.read(length))
            with self.lock:
                answer = api.run(request)
        except (KetforgeError, ValueError, TypeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - the page shows it instead of hanging
            self._json(500, {"error": f"unexpected {type(exc).__name__}: {exc}"})
        else:
            self._json(200, answer)


def create_server(port: int = 8000, attempts: int = 20) -> ThreadingHTTPServer:
    """Bind the first free port from ``port`` on. Port 0 lets the system choose."""
    last: OSError | None = None
    for candidate in range(port, port + (attempts if port else 1)):
        try:
            return _Server(("127.0.0.1", candidate), _Handler)
        except OSError as exc:
            last = exc
    raise OSError(f"no free port from {port} to {port + attempts - 1}") from last


def serve(port: int = 8000, open_browser: bool = True) -> None:
    """Run the site until Ctrl+C."""
    server = create_server(port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"ketforge is running at {url}\nKeep this window open. Press Ctrl+C to stop.", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.server_close()
