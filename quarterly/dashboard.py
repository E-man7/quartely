"""Browser dashboard for the live quarterly bot: countdown to the next entry window, open positions,
today's trades and a live alert feed with browser notifications.

    python -m quarterly dashboard            # http://127.0.0.1:8060

It only reads the files the live bot writes (notifications.status_file and events_file), so it can be
started or stopped at any time without touching trading. Standard library only, bound to 127.0.0.1.

    GET /             the page (polls /api/status every 2 s)
    GET /api/status   {"status": <status file or {}>, "events": [...], "server_time": ...}
"""
from __future__ import annotations

import json
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from monitoring.logger import get_logger
from quarterly.config import NotificationsConfig
from quarterly.notify import _path

log = get_logger(__name__)

PAGE = Path(__file__).with_name("web") / "dashboard.html"
EVENTS_SHOWN = 150


def read_events(path: Path, limit: int = EVENTS_SHOWN) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines()[-limit:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def snapshot(nc: NotificationsConfig) -> Dict[str, Any]:
    status: Dict[str, Any] = {}
    sf = _path(nc.status_file)
    try:
        if sf.exists():
            status = json.loads(sf.read_text())
    except ValueError:
        status = {}          # mid-write (should not happen: the bot replaces it atomically)
    status.pop("events", None)
    return {"status": status, "events": read_events(_path(nc.events_file)),
            "server_time": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def make_handler(nc: NotificationsConfig):
    class Handler(BaseHTTPRequestHandler):
        server_version = "QuarterlyDashboard/1.0"

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/status":
                self._send(HTTPStatus.OK, json.dumps(snapshot(nc), default=str).encode(), "application/json")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def log_message(self, fmt: str, *args) -> None:
            log.debug("http " + fmt % args)

    return Handler


def serve(nc: NotificationsConfig, port: Optional[int] = None, open_browser: bool = True) -> None:
    host, port = nc.dashboard_host, port or nc.dashboard_port
    httpd = ThreadingHTTPServer((host, port), make_handler(nc))
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}"
    print(f"Quarterly dashboard on {url}  (Ctrl+C to stop). Run the bot separately: python -m quarterly live")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
