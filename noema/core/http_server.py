import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from .access import AccessLog
from .api import TenantAPI


def make_handler(api: TenantAPI, access_log: Optional[AccessLog] = None, max_body_bytes: int = 1_048_576):
    class Handler(BaseHTTPRequestHandler):
        def _start(self):
            self._started = time.monotonic()
            self._tenant = None
            self._request_id = self.headers.get("X-Request-ID") or str(uuid.uuid4())

        def _token(self):
            header = self.headers.get("Authorization", "")
            if header.startswith("Bearer "):
                return header[len("Bearer "):].strip()
            return None

        def _resolve_tenant(self):
            token = self._token()
            if token and api.auth is not None:
                self._tenant = api.auth.verify(token)
            return token

        def _send(self, status: int, body: dict) -> None:
            payload = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Request-ID", self._request_id)
            tenant = getattr(self, "_tenant", None)
            limiter = getattr(api.service, "limiter", None)
            if tenant and limiter is not None:
                remaining = limiter.remaining(tenant)
                self.send_header("X-RateLimit-Remaining", str(int(remaining)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Request-ID")
            self.end_headers()
            self.wfile.write(payload)

            if access_log is not None:
                elapsed_ms = (time.monotonic() - self._started) * 1000.0
                access_log.record(
                    self.command,
                    self.path,
                    status,
                    elapsed_ms,
                    self._tenant,
                    self._request_id,
                )

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length == 0:
                return {}
            if length > max_body_bytes:
                raise ValueError("request body too large")
            raw = self.rfile.read(length)
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {}

        def do_GET(self):
            self._start()
            token = self._resolve_tenant()
            status, body = api.handle("GET", self.path, token=token)
            self._send(status, body)

        def do_POST(self):
            self._start()
            token = self._resolve_tenant()
            try:
                payload = self._body()
            except ValueError:
                self._send(413, {"error": "request body too large"})
                return
            status, body = api.handle("POST", self.path, payload, token=token)
            self._send(status, body)

        def do_DELETE(self):
            self._start()
            token = self._resolve_tenant()
            status, body = api.handle("DELETE", self.path, token=token)
            self._send(status, body)

        def do_OPTIONS(self):
            self._start()
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Request-ID")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format, *args):
            return

    return Handler


def make_server(
    api: TenantAPI,
    host: str = "127.0.0.1",
    port: int = 8000,
    access_log: Optional[AccessLog] = None,
    max_body_bytes: int = 1_048_576,
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(
        (host, port),
        make_handler(api, access_log, max_body_bytes),
    )
