"""Local HTTP server for the Nsight-style interactive msight Web UI."""

from __future__ import annotations

import json
import mimetypes
import os
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .analyzer import analyze_trace, build_ui_payload, diff_traces
from .trace import load_trace

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


def _load_windowed(trace_path: str, start_ms: float | None, end_ms: float | None):
    if start_ms is None and end_ms is None:
        return load_trace(trace_path)
    probe = load_trace(trace_path)
    t0 = probe.t0_ns
    s_ns = t0 + int(start_ms * 1e6) if start_ms is not None else None
    e_ns = t0 + int(end_ms * 1e6) if end_ms is not None else None
    return load_trace(trace_path, start_ns=s_ns, end_ns=e_ns)


def serve_ui(
    trace_a_path: str,
    trace_b_path: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    start_ms: float | None = None,
    end_ms: float | None = None,
) -> None:
    bundle_a = _load_windowed(trace_a_path, start_ms, end_ms)
    analysis_a = analyze_trace(bundle_a)
    payload_a = build_ui_payload(bundle_a, analysis_a)

    payload_b: dict[str, Any] | None = None
    diff_data: dict[str, Any] | None = None
    if trace_b_path:
        bundle_b = _load_windowed(trace_b_path, start_ms, end_ms)
        analysis_b = analyze_trace(bundle_b)
        payload_b = build_ui_payload(bundle_b, analysis_b)
        diff_data = diff_traces(analysis_a, analysis_b)

    data_blob = json.dumps(
        {
            "trace_a": payload_a,
            "trace_b": payload_b,
            "diff": diff_data,
        }
    ).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # Keep terminal clean

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/data":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data_blob)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data_blob)
                return

            if path == "/" or path == "":
                rel = "index.html"
            else:
                rel = path.lstrip("/")

            full = os.path.normpath(os.path.join(WEB_DIR, rel))
            if not full.startswith(WEB_DIR) or not os.path.isfile(full):
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return

            ctype, _ = mimetypes.guess_type(full)
            with open(full, "rb") as f:
                body = f.read()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer((host, port), Handler)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"[msight] Web UI running at {url}  (Ctrl+C to stop)")
    if trace_b_path:
        print(f"[msight] Comparing: A={bundle_a.name}  vs  B={payload_b['analysis']['overview']['name']}")
    else:
        print(f"[msight] Loaded trace: {bundle_a.name}")

    if open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[msight] Shutting down UI server.")
    finally:
        server.server_close()
